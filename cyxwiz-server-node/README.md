# CyxWiz Server Node

The Server Node is the worker-side CyxWiz application. This directory builds these executables:

- `cyxwiz-server-daemon`, the node itself, without a window;
- `cyxwiz-server-gui`, its window, and `--tui` for a terminal;
- `cyxwiz-node-job`, which the node starts for each training job;
- `cyxwiz-node`, its commands for a terminal and for scripts ([every command](../docs/server-and-cloud/server-node/commands.md)).

## Responsibilities

- report local hardware and runtime capability;
- host job, deployment, file, and node services;
- execute supported local worker jobs through shared backend contracts;
- expose metrics, status, and task lifecycle;
- connect to an external orchestrator through `cyxwiz-protocol`.

The external orchestration service is maintained in the separate [CyxCloud repository](https://github.com/CYXWIZ-Lab/cyxcloud). It is not built from this checkout. End-to-end distributed training remains pre-release and must not be represented as a verified production service.

## Configuration

Safe templates live in `resources/config/` and the root `config/` directory. Keep secrets and machine-local overrides outside Git. Placeholder JWT values are not suitable for deployed systems.

ArrayFire is required for the Server Node build: it comes with `cyxwiz-backend`, which computes on ArrayFire only (its CPU backend is the CPU option).

## Build

From the repository root:

```powershell
.\build.bat --server-node
```

Or build the targets directly:

```powershell
cmake --preset windows-debug -DCYXWIZ_BUILD_ENGINE=OFF -DCYXWIZ_BUILD_SERVER_NODE=ON
cmake --build --preset windows-debug --target cyxwiz-server-daemon cyxwiz-server-gui cyxwiz-node cyxwiz-node-job
```

See [the root README](../README.md), [installation guide](../INSTALL.md), and [security policy](../SECURITY.md).
