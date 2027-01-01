---
title: Tests and checks
description: The kinds of tests in the repository, where they live, how to run all of them, and the source and docs checks that guard a change.
type: explanation
area: internals
audience: contributor
status: stable
since: 1.0.7
owner: internals
last_reviewed: 2027-01-01
related:
  - test-index.md
  - parity-oracle.md
  - build-from-source.md
  - coding-standards.md
  - add-a-node.md
---

A change is tested when the smallest test that proves its contract passes,
on the devices it claims. This page lists what exists and how to run it. The
numerical side, the comparison with PyTorch and scikit-learn, has its own
page: [The parity oracle](parity-oracle.md).

## What kinds of tests there are

| Kind | Where | What it proves |
| --- | --- | --- |
| Backend unit tests | `tests/unit/`, one Catch2 executable `cyxwiz-tests` | Tensors, layers, losses, devices, the C API, the `.cyxmodel` format |
| Device smoke probes | `tests/smoke/` (`cyxwiz-route-probe`, `cyxwiz-device-inventory`) | A route activates and runs the operations it claims |
| Engine contract tests | `cyxwiz-engine/tests/test_*.cpp`, one executable each | Graph compile, pipeline runs, batchers, training lifecycle, persistence, tasks, presentation models |
| Computation truth and oracle | `cyxwiz-engine/tests/computation_truth/`, `tests/oracle/` | Results match PyTorch, scikit-learn or SciPy fixtures ([details](parity-oracle.md)) |
| Node contract gates | `test_node_contract_gates` (`tests/node_contract_inventory.cpp`) | Every registered node has pins, parameters, an implementation status and a workflow it is tested in |
| Example graphs | `test_example_graphs_compile` | Every committed example graph compiles |
| Python tests | `cyxwiz-backend/python/tests/`, `cyxwiz-engine/python_tools/tests/` | `pycyxwiz` modules and nodes; the Engine's Python tools |
| Plugin checks | `cyxwiz-plugin-check`, `plugins/*/tests/` | A plugin folder opens and declares the permissions it uses; plugin behaviour |
| Text runtime module tests | `cyxwiz-text-runtime/tests/`, one executable `cyxwiz-text-runtime-tests`, run once for each module file (ctest `cyxwiz-text-runtime-<level>` and `-<level>-one-by-one`) | The module's C interface, damaged plans, its memory, and its scores against fixed cases the Engine's tests write. Builds and runs without the Engine; see the folder's `README.md` |
| Server node tests | `cyxwiz-server-node/tests/` | Job execution service, dataset fetchers, security, sign-in presentation, IPC reconnect |
| Release packaging | `redist/tests/` (Python `unittest`) | Package layout, GPU pack contracts, installer bundles, runtime closure |
| Benchmarks | `tests/benchmarks/`, `cyxwiz-bench-*`, `cyxwiz-training-profile` | Speed; not pass or fail |

Screens are tested through their presentation models: a plain C++ model
(`core/*_presentation.{h,cpp}`) holds the text, state and rules of a panel,
and a `test_*_presentation` executable checks it without ImGui. See
[Add a panel](add-a-panel.md).

Every test, grouped by feature area with one line on what it checks, is in
the [Test index](test-index.md). Look there for the tests that cover a
feature before you change it.

## Run the tests

Build with `-DCYXWIZ_BUILD_TESTS=ON` (the default), then from the build
tree:

```powershell
ctest --test-dir build -C Debug --output-on-failure
```

On Linux and macOS drop `-C Debug`. Labels select a group, for example
`ctest -L oracle` for the oracle tests or `ctest -L gpu` for the tests that
can run on a GPU. The tests run on the CPU unless you set the device switch
(see [Devices](#devices)).

**ctest does not run every test.** Each Engine test is its own executable,
and only part of them are registered with `add_test`; the
[Test index](test-index.md) marks which ones ctest skips. After a change to
shared code, run every built `test_*` executable directly as well:

```powershell
Get-ChildItem build\bin\Debug\test_*.exe | ForEach-Object {
  & $_.FullName
  if ($LASTEXITCODE -ne 0) { "FAILED: $($_.Name)" }
}
```

```bash
for t in build/linux-debug/bin/test_*; do "$t" || echo "FAILED: $t"; done
```

A few executables take arguments that ctest passes (for example
`test_transformer_dropout` takes a device and an output file); run those
through ctest.

### Server node tests

The server node and its tests build with the Engine when
`CYXWIZ_BUILD_SERVER_NODE` and `CYXWIZ_BUILD_TESTS` are on (both are the
default). ctest runs them under these names:

| ctest name | Program | What it checks |
| --- | --- | --- |
| `P2PServiceTests` | `test_job_execution_service` | The node's job service: remote jobs, their progress stream, and a reservation that ends on the node's own deadline when the Engine disconnects |
| `test_node_settings` | `test_node_settings` | Every setting of a node's file is read, saved and used; one that the node does not know is named in the log. |
| `SecurityTests` | `test_security` | API keys, rate limits, audit logging and TLS settings |
| `test_cloud_dataset_fetcher` | same | Fetching a dataset file from CyxCloud through a fake gateway: only a whole, verified file is accepted |
| `test_sign_in_presentation` | same | The sign-in screen's words and states |
| `test_lent_devices` | same | What the owner lends decides which path a job trains on and how much memory it may need |
| `test_grpc_listen` | same | A second daemon cannot listen on a gRPC port another daemon owns |
| `test_secret_file` | same | The P2P secret comes from a file; a missing, empty or other-readable file is refused |
| `test_daemon_client_reconnect` | same | The GUI finds its daemon again after the daemon restarts, or when the daemon starts after the GUI |
| `test_node_job_route` | same | A job trains on the device the process chose, on every thread |
| `ONNXLoaderTests` | `test_onnx_loader` | ONNX models load and their inputs and outputs are read; registered only when ONNX support is found |

```powershell
ctest --test-dir build -C Debug --output-on-failure -R "P2PServiceTests|SecurityTests|ONNXLoaderTests|test_cloud_dataset_fetcher|test_sign_in_presentation|test_lent_devices|test_node_settings|test_grpc_listen|test_secret_file|test_daemon_client_reconnect|test_node_job_route"
```

`test_cyxwiz_loader_extension` (a model package that uses extension nodes
the manifest does not list is refused) is built but not registered; run it
directly from `buildin`. To try the job service by hand, start
`standalone_p2p_server` in one terminal and run
`mock_engine_client localhost:50052 my_job` in another.

### Other suites

```bash
python -m unittest redist.tests.test_package_release   # release packaging, one module at a time
python scripts/checks/check_random_sources.py .    # also ctest random_sources_check
```

### The Engine's own commands

Two ctest entries run the built Engine itself, so they need the target
`cyxwiz-engine`. It opens no window for them and needs no graphics card:

| ctest name | What it checks |
| --- | --- |
| `export_package_command` | `cyxwiz-engine --export-package` on the example graph with two tables: exit code 0, what it prints and the package's files. On a graph it cannot export: exit code 1, the reason on the error stream and no folder left |
| `export_package_command_python` | The package that command wrote scores the example's new rows as the Engine does. Registered when CMake is given `-DCYXWIZ_PACKAGE_PYTHON=<python with duckdb, pyarrow and numpy>` |

## Devices

A test proves only the devices it ran on. One switch picks the ArrayFire
back end for every test, C++ and Python alike:

| `CYXWIZ_TEST_ARRAYFIRE_BACKEND` | The tests run on |
| --- | --- |
| unset, empty or `cpu` | The ArrayFire CPU back end. Every GPU stack is hidden |
| `cuda` | CUDA device `CYXWIZ_CUDA_TEST_DEVICE` (default 0). OpenCL and oneAPI are hidden |
| `opencl` | OpenCL device `CYXWIZ_OPENCL_TEST_DEVICE` (default 0). oneAPI is hidden; CUDA stays visible, because NVIDIA's OpenCL lists the CUDA driver's devices |
| `oneapi` | oneAPI device `CYXWIZ_ONEAPI_TEST_DEVICE` (default 0). CUDA and OpenCL are hidden |
| `default` | Whatever ArrayFire picks; nothing is hidden or selected |

The index is local to the selected ArrayFire backend. An unset or empty
index selects zero. Malformed, negative or overflowing values fail the
test. A valid index with no matching device produces a skip (exit 77).
The CPU and `default` settings ignore GPU indices.

The CPU is the default so that a machine with a GPU never computes on it by
accident, and so that a test run without a GPU (CI) behaves the same.

How it works:

- CMake adds `cyxwiz-engine/tests/support/test_device_switch.cpp` to every
  test, benchmark and tool executable that links ArrayFire
  (`cyxwiz_test_device_switch_for_tests()` in
  `cmake/CyxWizTestDeviceSwitch.cmake`). A new test gets it without asking.
- Before `main()` it hides the GPU stacks the switch does not name from the
  process and the programs it starts (`CUDA_VISIBLE_DEVICES`,
  `AF_OPENCL_DEVICE_TYPE`, `ONEAPI_DEVICE_SELECTOR`), so ArrayFire does not
  load those back ends at all: a thread that never selects a device still
  computes on the switch's device, and a test that asks for a hidden back
  end gets an error instead of a GPU.
- It then activates the device, records it as the process device (worker
  threads follow it) and prints one line on stderr:

  ```text
  test device: cpu Intel (float64)
  ```

  The precision in brackets is the device's (`DeviceInfo::supports_fp64`):
  float32 on a GPU without float64, such as Intel Iris Xe. `default` prints
  it too.

  Check that line before you trust a result. Oracle tests also print their
  `device:` line ([The parity oracle](parity-oracle.md)).
- The Python tests do the same through
  `cyxwiz-backend/python/tests/pycyxwiz_test_env.py` before they import
  `pycyxwiz`.
- Under ctest, every test also gets the same hiding variables in its
  environment (`ENVIRONMENT_MODIFICATION`, from the switch in the test's own
  `ENVIRONMENT` or the one ctest runs with). So a program that ships and has
  no switch of its own, such as `cyxwiz-plugin-check` started by a test
  script, also stays off the hidden GPUs. It prints no `test device:` line.

A test reads the switch through `test_device_switch.h`
(`ProcessTestDevice()`, `TestDeviceAllows(type)`), never from the
environment. A test that needs a back end or provider the switch does not
allow ends as skipped:

```cpp
cyxwiz::test::SkipUnlessTestDeviceAllows(cyxwiz::DeviceType::CUDA, "the NVIDIA provider's kernels");
```

It prints `skipped: <reason>` and exits with 77, which ctest reports as a
skip. A switch device that is not on the machine skips the test the same
way, and the line says why: the build has no such back end, ArrayFire cannot
load the back end on this machine (for `cuda`: no NVIDIA GPU or driver), or
the device number is not there. An unavailable GPU route is a skip, never a
pass on another device. A Catch2 case for a back end the switch hides (an
`[oneapi]` case under `cpu`) skips with "the test device switch hides
oneAPI", not "not installed".

**One GPU test at a time.** Several GPU tests at once can bring down the
display driver. When the switch names a GPU, or is `default`, each test
takes a machine-wide GPU lock before it starts, and waits for it
(`test device: waiting for the GPU test that runs now to finish`). ctest
also gives those tests `RESOURCE_LOCK gpu`, so `ctest -j` runs them one
after another while CPU runs stay parallel. Tests that can run on a GPU
(their command or one of its arguments is a program that links ArrayFire)
carry the label `gpu`:

```powershell
$env:CYXWIZ_TEST_ARRAYFIRE_BACKEND = "cuda"
ctest --test-dir build -C Release -L gpu --output-on-failure
```

When you report results for device-sensitive work, give the requested back
end, the resolved back end, the physical device and any fallback reason.

## Source checks

| Check | Runs as | Catches |
| --- | --- | --- |
| `scripts/checks/check_random_sources.py` | ctest `random_sources_check` | `std::shuffle`, `std::*_distribution` and non-Philox ArrayFire engines, which differ between compilers or devices |
| `scripts/checks/check_test_device_switch.py` | ctest `test_device_switch_check` | A folder with tests that does not add the test device switch, a test that runs another program directly, a test that reads `CYXWIZ_TEST_ARRAYFIRE_BACKEND` or sets the GPU-hiding variables itself, and a C++ switch, Python switch and ctest rules that hide different stacks |
| `scripts/checks/check_text_runtime_boundary.py` | ctest `text_runtime_boundary_check` | The text runtime interface including anything but standard headers; an Engine or backend source including a ggml or llama.cpp header |
| `scripts/checks/check_icon_headers.py` | ctest `icon_headers_check` | An icon macro that does not draw the glyph its comment names |
| `scripts/checks/check_no_fftw.py` | ctest `no_fftw_link_check` | `cyxwiz-backend` or the Engine loading FFTW (GPL) or importing an FFTW function; the Fourier transforms run on ArrayFire. Skipped without `dumpbin`, `objdump`/`nm` or `otool`/`nm` |
| `scripts/checks/check_oracle_coverage.py`, `check_oracle_fixtures.py` | ctest `oracle_coverage`, `oracle_fixture_manifest` | A public component with no oracle row; a fixture changed by hand |
| `scripts/compiler_warnings/report.py` | CI | New compiler warnings against `baseline.json` |
| `scripts/check_private_details.py` | by hand before a push | Private details (addresses, machine names) from a local pattern list |

## Docs checks

| Check | Runs as | Catches |
| --- | --- | --- |
| `scripts/docs/check_docs.py` | by hand and in review | Missing or invalid front matter in the docs tree, broken internal links, ticket numbers, local paths and addresses in published pages |
| `scripts/docs/docs_drift.py` | by hand | Commits since each area's docs were last checked (`docs/sync.yaml`) |
| `scripts/docs/generate_extension_reference.py --check` | ctest `extension_docs_reference` | The generated Python and SDK reference out of date with the code |
| `scripts/docs/check_extension_docs.py` | ctest `extension_docs_samples` | Plugin and Python-node guide samples that no longer match their source |
| `scripts/docs/generate_test_index.py --check` | ctest `test_index_docs` | The [Test index](test-index.md) out of date with the tests and the CMake files; run the script without `--check` to rewrite it |

## Continuous integration

The workflows are in `.github/workflows/`:

- `oracle-cpu.yml`, on every pull request and every push to the integration
  branch: builds the oracle targets and runs `ctest -L oracle` on ArrayFire
  CPU, on Windows and Linux, from the committed fixtures (no GPU, no
  PyTorch).
- `cpu-base-native.yml`, `cpu-base-posix.yml`: build and check the CPU base
  packages.
- `compiler-warnings.yml`: the warning report. It compiles every target,
  test programs included, on Windows, Linux and macOS, which takes three to
  four hours. A push to the integration branch lets a running report finish
  and the newest push waits for it; a pull request cancels its older run.
- `installer-*.yml`, `release.yml`: installer candidates and releases (see
  [Release process](release-process.md)).

On macOS the workflows set `VCPKG_FORCE_DOWNLOADED_BINARIES=1`, so vcpkg
builds the dependencies with its own pinned CMake rather than the runner's
Homebrew CMake: boost-locale (needed by Arrow's Parquet support through
Thrift) does not configure under CMake 4.5.

GPU routes and live PyTorch runs are not in CI. They run on maintainers'
machines with `scripts/oracle/nightly_oracle.py`
([The parity oracle](parity-oracle.md#nightly-runs-on-gpu-machines)).

## Writing a test

- Test the contract at the layer that owns it: backend math in the backend,
  graph compile and persistence in the Engine, message changes at the
  protocol boundary.
- Prefer a committed fixture to a live reference, and committed example
  data to generated data.
- A new public layer, loss, optimizer, scheduler or batcher needs a row in
  `oracle_coverage.json` ([The parity oracle](parity-oracle.md)).
- A new node needs a workflow it is tested in, or the node contract gates
  fail ([Add a node](add-a-node.md)).
- Register the executable with `add_test` so ctest runs it.
- Start the source with a comment that says what the test checks. The
  [Test index](test-index.md) shows its first sentence; regenerate the
  index with `python scripts/docs/generate_test_index.py`.

## Related

- [Test index](test-index.md)
- [The parity oracle](parity-oracle.md)
- [Build from source](build-from-source.md)
- [Coding standards](coding-standards.md)
