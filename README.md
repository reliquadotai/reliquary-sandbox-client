# reliquary-sandbox-client

The public half of Reliquary's signed-episode sandboxes: everything a miner or a validator installs.
The gateway service that runs the episodes is not part of this repository.

| Package | Role |
| --- | --- |
| `reliquary_sandbox` | SDK client, `attest` (signed records and their verification), `observation` (what the model sees), `episode_client`, `tool_routing`, `episode_task` |
| `reliquary_sandbox_service.episodes` | `env_package_of`, `bridged_env_package_of` (the env identities validators allow-list), `state_archive` (the restore format) |
| `reliquary_sandbox_verifiers` | the verifiers bridge: loads an env, its prompts, image lock and options digest |
| `harness/` (`reliquary-harness`) | agentic harness specs and the render/parse/loop code miners, validators and gateways share |

The distribution is still named `reliquary-sandbox`, and module and package names are the ones it used: an install
from before the split upgrades in place, and imports do not change. The gateway is the distribution
`reliquary-sandbox-gateway`, which installs its modules into the same packages.
Grading paths in `reliquary_sandbox_verifiers` (`bridge` prepare/grade, `scoring_process`) run on a gateway
and import the service there; a client-only install never reaches them.

```bash
pip install "reliquary-sandbox[verifiers] @ git+https://github.com/reliquadotai/reliquary-sandbox-client.git@<commit>"
pip install "reliquary-harness[qwen] @ git+https://github.com/reliquadotai/reliquary-sandbox-client.git@<commit>#subdirectory=harness"
```

See `docs/episodes-client.md` for the wire rules and `docs/compatibility.md` for the compatibility policy.
