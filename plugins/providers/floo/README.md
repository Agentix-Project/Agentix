# agentix-provider-floo

[Floo](https://getfloo.com) provider backend for
[Agentix](https://github.com/Agentix-Project/Agentix). Floo runs
isolated code-execution sandboxes through its API; this backend
creates one from the task image, uploads the portable bundle tar,
extracts its `nix/` tree at `/nix`, execs
`/nix/runtime/bootstrap.sh`, and returns the sandbox's
encrypted-port tunnel URL as the runtime URL.

## Install

```bash
pip install agentix-provider-floo
```

Set `FLOO_API_KEY` in the environment (`FLOO_KEY` is accepted as an
alias). For a person's key, also set `FLOO_ORG_ID` to the org the
sandboxes belong to. Optional: `FLOO_APP_NAME` (default `agentix`)
and `FLOO_SANDBOX_TIMEOUT` in seconds (default `3600`).

## Use

```bash
agentix deploy floo dist/my-agent.bundle.tar
```

`deploy` validates the tar and returns its local path as the bundle
ref: there is no Floo-side template registry, so `create` uploads the
tar into each sandbox. The task image needs `sh` and `tar` for the
extraction step. GPU sandboxes and non-`linux/amd64` platforms are
not supported yet.

```python
from agentix import RuntimeClient, SandboxConfig
from agentix.provider.floo import FlooProvider

async with FlooProvider().session(
    SandboxConfig(image="python:3.13-slim", bundle="dist/my-agent.bundle.tar")
) as sandbox:
    async with RuntimeClient(sandbox.runtime_url) as c:
        ...
```

## License

MIT — see the repository root [LICENSE](../../../LICENSE).
