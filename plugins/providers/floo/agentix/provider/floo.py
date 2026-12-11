"""Floo provider backend.

Floo (https://getfloo.com) runs isolated code-execution sandboxes
through its API; the `floo-sandbox` Python SDK is the client. This
backend creates a sandbox from `SandboxConfig.image`, uploads the
portable bundle tar, extracts its `nix/` tree at `/nix`, execs
`/nix/runtime/bootstrap.sh`, and returns the sandbox's encrypted-port
tunnel URL as the runtime URL.

`SandboxConfig.bundle` is the path to the portable bundle tar produced
by `agentix build` (what `deploy_bundle` returns after validating it).
The task image needs `sh` and `tar` for the extraction step.

Config comes from env, so plugin loaders can instantiate this with
`cls()`: `FLOO_API_KEY` (the SDK's variable; `FLOO_KEY` is accepted as
an alias), optional `FLOO_ORG_ID` for a person's key, optional
`FLOO_APP_NAME` (default `agentix`), and optional
`FLOO_SANDBOX_TIMEOUT` in seconds (default 3600).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path

import floo_sandbox
import httpx

from agentix.provider.base import (
    DeployedBundle,
    Sandbox,
    SandboxConfig,
    SandboxId,
    SandboxInfo,
    SandboxProvider,
    SandboxResource,
)
from agentix.runtime import BIND_PORT_ENV, BUNDLE_RUNTIME_ENTRYPOINT

logger = logging.getLogger("agentix.provider.floo")

_RUNTIME_PORT = 8000
_BUNDLE_REMOTE_PATH = "/tmp/agentix-bundle.tar"
# Extract the bundle's nix/ tree at /nix, then hand over to the runtime
# bootstrap. The exec'd process is what keeps the sandbox machine
# attached, which is also what makes the encrypted-port tunnel reach
# the runtime server.
_BOOT_COMMAND = (
    f"tar -xf {_BUNDLE_REMOTE_PATH} -C / && exec {BUNDLE_RUNTIME_ENTRYPOINT}"
)


def _memory_mib(resource: SandboxResource | None) -> int | None:
    """`SandboxResource.memory` (docker syntax) as MiB for the Floo SDK."""
    if resource is None or resource.memory is None:
        return None
    memory = resource.memory
    if isinstance(memory, int):
        return max(1, memory // (1024 * 1024))  # docker reads a bare int as bytes
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([bkmg])?", memory.strip().lower())
    if match is None:
        raise ValueError(f"unrecognized memory request: {memory!r}")
    value, unit = float(match.group(1)), match.group(2) or "b"
    mib = value * {"b": 1 / (1024 * 1024), "k": 1 / 1024, "m": 1, "g": 1024}[unit]
    return max(1, int(mib))


class FlooProvider(SandboxProvider):
    """Sandbox CRUD via Floo sandboxes."""

    def __init__(self) -> None:
        # The SDK reads FLOO_API_KEY; accept FLOO_KEY as an alias.
        if not os.environ.get("FLOO_API_KEY") and os.environ.get("FLOO_KEY"):
            os.environ["FLOO_API_KEY"] = os.environ["FLOO_KEY"]
        if not os.environ.get("FLOO_API_KEY"):
            raise RuntimeError(
                "FlooProvider needs a Floo API key: set FLOO_API_KEY (or FLOO_KEY)"
            )
        self._app_name = os.environ.get("FLOO_APP_NAME", "agentix")
        self._timeout = int(os.environ.get("FLOO_SANDBOX_TIMEOUT", "3600"))
        self._urls: dict[SandboxId, str] = {}

    async def deploy_bundle(
        self,
        bundle: Path,
        *,
        name: str | None = None,  # noqa: ARG002
        platform: str | None = None,
    ) -> DeployedBundle:
        """Validate the portable tar; the ref is its local path.

        There is no Floo-side template registry to upload to: `create`
        uploads the tar into each sandbox. The returned ref is
        therefore only usable from a host that can read the tar.
        """
        bundle_tar = bundle.expanduser().resolve()
        if not bundle_tar.is_file():
            raise FileNotFoundError(f"bundle tar not found: {bundle}")
        return DeployedBundle(
            bundle=str(bundle_tar),
            platform=platform,
            metadata={"name": name or bundle_tar.name},
            hints={"inspect contents": f"tar -tf {bundle_tar} | head"},
        )

    async def create(self, config: SandboxConfig) -> Sandbox:
        if config.platform not in (None, "linux/amd64"):
            raise NotImplementedError(
                f"FlooProvider does not support platform {config.platform!r} yet"
            )
        if config.resource is not None and config.resource.gpu is not None:
            raise NotImplementedError("FlooProvider does not support GPU sandboxes yet")
        bundle_tar = Path(config.bundle).expanduser()
        if not bundle_tar.is_file():
            raise FileNotFoundError(
                f"bundle tar not found: {config.bundle} "
                "(run `agentix deploy floo <tar>` or pass the tar path as bundle)"
            )
        env = {BIND_PORT_ENV: str(_RUNTIME_PORT), **(config.env or {})}
        sandbox = await self._start(config, bundle_tar, env)
        sandbox_id = SandboxId(sandbox.object_id)
        try:
            tunnels = await sandbox.tunnels.aio()
            runtime_url = tunnels[_RUNTIME_PORT].url
            await self._wait_healthy(runtime_url)
        except BaseException:
            await self.delete(sandbox_id)
            raise
        self._urls[sandbox_id] = runtime_url
        logger.info("Created Floo sandbox %s at %s", sandbox_id, runtime_url)
        return Sandbox(sandbox_id=sandbox_id, runtime_url=runtime_url, status="running")

    async def _start(
        self, config: SandboxConfig, bundle_tar: Path, env: dict[str, str]
    ) -> floo_sandbox.Sandbox:
        app = await floo_sandbox.App.lookup.aio(self._app_name, create_if_missing=True)
        sandbox = await floo_sandbox.Sandbox.create.aio(
            app=app,
            image=floo_sandbox.Image.from_registry(config.image),
            env=env,
            encrypted_ports=[_RUNTIME_PORT],
            timeout=self._timeout,
            cpu=config.resource.cpu if config.resource else None,
            memory=_memory_mib(config.resource),
        )
        try:
            await sandbox.filesystem.copy_from_local.aio(bundle_tar, _BUNDLE_REMOTE_PATH)
            # Not awaited to completion: this process is the runtime
            # server (after extraction) and runs for the sandbox's life.
            await sandbox.exec.aio("sh", "-c", _BOOT_COMMAND)
        except BaseException:
            await sandbox.terminate.aio()
            raise
        return sandbox

    async def _wait_healthy(self, runtime_url: str) -> None:
        # Covers bundle extraction plus runtime startup.
        async with httpx.AsyncClient(base_url=runtime_url, timeout=10) as client:
            for _ in range(600):
                try:
                    response = await client.get("/health")
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        raise TimeoutError(f"Runtime server not alive at {runtime_url}")

    async def get(self, sandbox_id: SandboxId) -> SandboxInfo:
        sandbox = await floo_sandbox.Sandbox.from_id.aio(sandbox_id)
        exit_code = await sandbox.poll.aio()
        runtime_url = self._urls.get(sandbox_id)
        if runtime_url is None:
            tunnels = await sandbox.tunnels.aio()
            runtime_url = tunnels[_RUNTIME_PORT].url
        return SandboxInfo(
            sandbox_id=sandbox_id,
            runtime_url=runtime_url,
            status="running" if exit_code is None else f"exited ({exit_code})",
        )

    async def delete(self, sandbox_id: SandboxId) -> None:
        self._urls.pop(sandbox_id, None)
        try:
            sandbox = await floo_sandbox.Sandbox.from_id.aio(sandbox_id)
            await sandbox.terminate.aio()
        except Exception:  # noqa: BLE001 - delete must not leak or mask cleanup
            logger.warning("Floo sandbox %s terminate failed", sandbox_id, exc_info=True)
