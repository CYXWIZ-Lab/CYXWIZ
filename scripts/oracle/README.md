# Oracle nightly (lab machines)

`nightly_oracle.py` runs the oracle tests on one machine's devices, in a
clone of its own, and writes a dated report. It is the nightly half of the
oracle harness (TOFIX228 1.7, owner decision P2): a local scheduled script on
each lab machine, not a GitHub self-hosted runner (a public repository's
runner would run code from any pull request on the owner's machines). The
per-push half is `.github/workflows/oracle-cpu.yml` (ArrayFire CPU).

What one run does:

1. Fetches `origin/<branch>` (default `Nodes_Implementation`) into the clone
   given by `--clone` and checks it out (pushed code only; never point
   `--clone` at a working tree in use: it is reset and cleaned).
2. Configures with `CYXWIZ_ORACLE_DEVICES` set to `--devices`.
3. Builds only the target `cyxwiz-oracle-tests`.
4. Runs `ctest -L oracle` on every registered device.
5. With `--live`: re-runs every fixture generator with the PyTorch /
   scikit-learn / scipy installed here and lists the committed fixtures that
   no longer reproduce, with the largest numeric difference.

The live step needs the generators' packages: `py -3.12 -m pip install -r
scripts/oracle/requirements-live.txt`. Fixtures whose generator needs data that
is not committed (the penguins CSV, the ImageNet weights) carry `live_skip` in
`fixture_manifest.json` and are listed, not run.

6. The compute path step (see below): `ctest -L compute_path` with
   `CYXWIZ_EXPECT_PATH=registry`, a copy of this machine's route evidence, and
   `compute-record.json`.

Report: `<reports>/<date>_<time>_<machine>/report.md`, `oracle-junit.xml` and
`logs/` (configure, build, ctest, LastTest.log, live generators). Exit code 0
only when every step passed.

## Compute path step

Every run leaves a machine-readable record of which declared compute paths
(the provider entries of the registry of record) this machine met, so the lab
can compare machines and devices.

- **Tests.** After the oracle tests, the script lists `ctest -N -L
  compute_path`. When the build registers such tests (they need the NVIDIA
  provider in the build: pass `-DCYXWIZ_ENABLE_CUDA=ON` and
  `-DCYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER=ON` with `--cmake-arg` on a CUDA
  machine) it builds the target they run (`--compute-path-target`, default
  `cyxwiz-tests`) and runs them with `CYXWIZ_EXPECT_PATH=registry`, JUnit in
  `compute-path-junit.xml`, log in `logs/compute_path.log`. A failure there
  fails the run like any other step. When nothing is registered, or with
  `--skip-compute-path`, the tests are "not run" with the reason; the evidence
  and the record are still written.
- **Route evidence.** The file Verify (Preferences > Devices) saves, copied as
  `route-qualification.json` when it exists. Its place follows the Engine's
  machine-local state folder: `%LOCALAPPDATA%\CyxWiz\compute\` on Windows,
  `~/Library/Application Support/CyxWiz/compute/` on macOS,
  `$XDG_STATE_HOME/cyxwiz/compute/` (or `~/.local/state/cyxwiz/compute/`) on
  Linux. The nightly does not run Verify: the record is what the last Verify
  on this machine found.
- **Other reports, by option only.** `--training-benchmark <file>` copies a
  training benchmark results file (the Engine keeps its own as
  `training-benchmark.json` beside the route evidence); `--gate-report <file>`
  (repeat) copies a gate's report (for example the output file of
  `cyxwiz-rl-stability-gate`, whose `compute_record` says which path the run
  took) into `gate-reports/`. Nothing is searched for; a file given and not
  found is listed in the report.
- **`compute-record.json`**: `schema`, `machine`, `date`, `commit`, `os`;
  `evidence` (`present`, `absent` or `unreadable`, with `evidence_detail`);
  `provider_checks` (`recorded` or `none recorded`: evidence from an Engine
  that did not check providers has none); per route `backend`, `device_id`,
  `device_name`, `fingerprint`, `driver`, `certified` and its
  `compute_paths`: `family`, `provider_id`, `status`, `result` (`verified`,
  `failed`, `timed_out`, `crashed`, `absent`, `not_checked`; a result this
  script does not know is `not_checked`), `reason`, `stage`, `detail`,
  `largest_difference`, `check_ms`, `module` (file, version, ABI, SHA-256);
  `ctest_compute_path` (`passed`, `failed` or `not run`, with the reason and
  the counts); `copied` (the files copied, and those not found).

### Machine x device matrix

```
python scripts/oracle/nightly_oracle.py --merge <reports>
```

reads the newest `compute-record.json` of each machine under `<reports>`
(one dated folder per run, as the nightly writes them; collect the machines'
folders into one place first) and prints a plain-text table: one row per
machine, one column per (backend, operation family), each cell `verified`,
`failed`, `timed out`, `crashed`, `absent`, `not checked` or `no record`
(nothing recorded for that column on that machine). Where a machine has
several devices of a backend that disagree, the cell names each
(`#0 verified, #1 failed`). The last columns give the evidence state,
whether provider checks were recorded, and the `ctest -L compute_path`
outcome. It is a report, not a gate: the exit code is 0.

The unit test of the record and the merge (fixtures in `testdata/`) runs with
`ctest -L oracle` as `oracle_nightly_compute_record`, or from the repository
root: `python -m unittest scripts.oracle.test_nightly_oracle`.

### Keep the reports folder private

The records hold device fingerprints, driver versions, host names and the
module files' hashes of the lab machines. The reports folder is private lab
data: do not publish it, attach it to an issue or commit it.

## One machine

| Machine | Devices | Notes |
|---------|---------|-------|
| Dev PC | `cpu;cuda;opencl` | GTX 1050 Ti (CUDA, OpenCL), Intel UHD (OpenCL 1) |
| Dell | `cpu;oneapi` | Intel Iris Xe: float32 only, oneAPI |
| Mac Intel / Linux hosts | `cpu` (+ `opencl` where present) | |

Example (Dev PC):

```
py -3.12 scripts/oracle/nightly_oracle.py --clone D:/oracle-nightly/CyxWiz ^
  --reports D:/oracle-nightly/reports --devices "cpu;cuda;opencl" --live ^
  --cmake-arg=-DCMAKE_TOOLCHAIN_FILE=D:/Dev/CyxWiz_Engine/vcpkg/scripts/buildsystems/vcpkg.cmake ^
  --cmake-arg=-DVCPKG_INSTALLED_DIR=D:/Dev/CyxWiz_Engine/vcpkg_installed ^
  --cmake-arg=-DVCPKG_MANIFEST_INSTALL=OFF
```

Reusing an existing `vcpkg_installed` folder avoids building the dependencies
again; the first run of a new clone still compiles the Engine's oracle targets.

## Scheduling (not set up by the script)

Windows, Task Scheduler, every night at 02:00 (put the command above in
`D:\oracle-nightly\run.cmd` first):

```
schtasks /Create /TN "CyxWiz oracle nightly" /SC DAILY /ST 02:00 /TR "D:\oracle-nightly\run.cmd"
```

Linux / macOS, cron (`crontab -e`):

```
0 2 * * * cd $HOME/oracle-nightly && python3 CyxWiz/scripts/oracle/nightly_oracle.py --clone $HOME/oracle-nightly/CyxWiz --reports $HOME/oracle-nightly/reports --devices cpu >> nightly.log 2>&1
```

The GPU entries take a lock per device (ctest `RESOURCE_LOCK`), and a training
run holds its GPU's lease (`GpuRunLease`), so the nightly waits for, rather
than collides with, another training run on the same GPU.
