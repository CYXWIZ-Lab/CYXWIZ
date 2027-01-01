---
title: Build and install a server node
description: Build the server node's daemon, window and commands from source on Windows, Linux or macOS, and prepare the machine to take jobs.
type: how-to
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-06
related:
  - run-a-server-node.md
  - ../../concepts/provider-checks.md
  - sign-in.md
  - ../ports.md
  - ../../install/gpu-packs.md
---

Use this to get the three server node programs, `cyxwiz-server-daemon`,
`cyxwiz-server-gui` and `cyxwiz-node`, onto a machine you want to lend. The release packages
contain the Engine only; a server node is built from the source tree.

## Before you start

- A clone of the repository with its build requirements: a C++20 compiler,
  CMake, vcpkg and ArrayFire. See [INSTALL.md](../../../INSTALL.md) for the
  requirements on each operating system.
- Some minutes to check the machine's devices after the build: a node refuses
  training jobs on a compute route that has not passed verification. When the
  Engine is installed on the same machine and has verified the devices
  (**Preferences > Devices > Verify all**), the node reads the same results
  file. See [GPU packs](../../install/gpu-packs.md).

## Build

1. In a terminal at the repository root, run the wrapper with
   `--server-node`. It configures the build and builds only the node's three
   programs and [the files that belong to them](index.md#three-programs):

   ```powershell
   .\build.bat --server-node -j 8
   ```

   ```bash
   ./build.sh --server-node -j 8
   ```

2. The programs land in the build tree: `build/windows-release/bin/Release/`
   on Windows, `build/linux-release/bin/` or `build/macos-release/bin/` on
   Linux and macOS. When you copy them elsewhere, take `cyxwiz-node-job` along: the
   daemon looks for it in its own folder, and without it every job fails.
3. Optional: build and run the node's tests. On Windows:

   ```powershell
   cmake --build build/windows-release --config Release --target test_job_execution_service test_cloud_dataset_fetcher test_sign_in_presentation
   .\build\windows-release\bin\Release\test_job_execution_service.exe
   ```

## Prepare the machine

1. **Choose a data folder.** A remote job writes the dataset files it
   receives, its model and its resume checkpoints to the folder
   `cyxwiz-node` in `CYXWIZ_NODE_DATA_DIR`. When that is not set, the folder
   is in `%TEMP%` on Windows, `~/Library/Caches` on macOS and `~/.cache` on
   Linux. Set the variable to a drive with room for your largest datasets.
   The node cleans `cyxwiz-node` when it starts, unless another node on this
   computer uses it, and leaves what lies beside it alone. The checkpoints of
   unfinished jobs and the logs of all jobs stay for seven days.
2. **Open the P2P port** (50052) in the firewall for the machines whose
   Engines will train on this node. Keep every other node port closed to
   other machines; [Ports](../ports.md) says why for each one.
3. Optional, macOS: sign the programs with the entitlements file to read
   temperatures and power. See [Temperature and power on macOS](macos-sensors.md).

## Check it

From the folder that holds the programs:

```powershell
.\cyxwiz-server-daemon.exe --verify-devices
.\cyxwiz-server-daemon.exe --doctor
```

`--verify-devices` checks which of the machine's devices train correctly
and saves the result, the same evidence as the Engine's
**Preferences > Devices > Verify all**, without a window. It takes a few
minutes and needs `cyxwiz-route-probe` in the same folder as the daemon. Run
it once on a new machine and again after every graphics driver update: jobs
on a device whose driver changed since it was verified are refused until
then.

`--doctor` prints **OK**, **WARN** or **FAIL** per check and exits 0 when
the node can take training jobs:

| Check | FAIL or WARN means |
| --- | --- |
| **Verified routes** | No device route passed verification here, or a verified device has changed since (a new driver, another card): run `--verify-devices`. FAIL when no verified route is still current, WARN when some are. |
| **Training benchmark** | No measurement yet; the node reports a compute score of 0. Run `--benchmark`. |
| **Compute preference** | The preferred device saved on this machine is not a currently verified route. |
| **Job data folder** | FAIL: the folder is not writable, or its disk has only what the node keeps free (a tenth, or 10 GB of a large one): it takes no job then. WARN: there is room for less than 10 GB of data. |
| **Central server** | The central server address does not answer. Nobody new can reserve this node until it does. |

Then run `--benchmark` once. It measures training throughput on every
verified route and saves the result; the node reports it when it
registers, so nodes are ranked by measured speed.

While the node runs, `cyxwiz-node check-devices` does both, and the new results
count at once; see [Server node commands](commands.md).

## GPU provider checks

When the Engine's or the installer's **Verify** has checked the GPU providers
of a device (see [Verify checks the GPU providers](../../concepts/provider-checks.md)),
`--doctor` prints one `Provider check` line per check:

```text
  OK    Provider check: arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified
  WARN  Provider check: arrayfire_cuda:0 attention_normalization: cyxwiz.nvidia-cublas-cell failed - provider_failed_verification at parity: largest difference 0.31
```

Each line names the route, the operation family, the provider and the result
(verified, failed, timed out, crashed, absent, not checked), and for any
result but verified the reason code, the check step and what it found. A
provider line is never a FAIL: the node still takes jobs, and ArrayFire runs
what a provider left out would have. A route with no provider results prints
no provider line.

A check counts for this node only when it was made with the provider module
the node loads (same file, version and SHA-256). A check made with another
module, for example by an Engine installed elsewhere on the machine, is a
WARN that says so and what differs, even when its result was verified:

```text
  WARN  Provider check: arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified with another provider module than this node loads (the module's SHA-256 differs from the one checked); not verified for this node's module
```

A check on a route whose evidence is no longer current (a new driver, a
changed GPU pack) is a WARN that names the reason.

The daemon applies the same results when it starts, after it has loaded the
route evidence and found its devices, and logs one line at Info ("Provider
checks applied: ..."): a provider whose check failed, timed out or crashed
on a device, for the provider module the daemon loads, is left out on that
device for every operation. Results checked against another module (after a
GPU pack or node update) change nothing, and a provider with no results is
used. The `--benchmark` route measurement applies them the same way, so it
measures the path jobs take.

## What the node reports at registration

Per verified route: the backend and device, the device's identity, driver
and runtime, whether every route operation passed, the training benchmark,
and each provider check of the route (operation family, provider, the
entry's status, the provider module's version and SHA-256, the result, and
the reason when not verified). The environment fingerprint, also attached to
every job result, covers the build, the OS, each route's identity, driver,
runtime and verdict, and each provider check's module (file, version, ABI,
SHA-256) and result. It changes when a provider module is updated or a check
gives another result; the time a check took, its measured difference and its
wording do not change it, and a route with no provider results adds nothing
to it. The central server does not choose nodes by provider checks.

## Next

- [Run a server node](run-a-server-node.md)
