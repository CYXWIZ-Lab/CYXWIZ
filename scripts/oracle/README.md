# Oracle nightly (lab machines)

`nightly_oracle.py` runs the oracle tests on one machine's devices, in a
clone of its own, and writes a dated report. It is the nightly half of the
oracle harness: a local scheduled script on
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

Report: `<reports>/<date>_<time>_<machine>/report.md`, `oracle-junit.xml` and
`logs/` (configure, build, ctest, LastTest.log, live generators). Exit code 0
only when every step passed.

## One machine

Pass the devices the machine has, for example `cpu;cuda;opencl` on an NVIDIA
PC, `cpu;oneapi` on an Intel GPU (Iris Xe runs float32 only), `cpu` elsewhere.

Example (Windows, with an existing vcpkg tree at `<vcpkg>`):

```
py -3.12 scripts/oracle/nightly_oracle.py --clone <work>/CyxWiz ^
  --reports <work>/reports --devices "cpu;cuda;opencl" --live ^
  --cmake-arg=-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake ^
  --cmake-arg=-DVCPKG_INSTALLED_DIR=<vcpkg_installed> ^
  --cmake-arg=-DVCPKG_MANIFEST_INSTALL=OFF
```

Reusing an existing `vcpkg_installed` folder avoids building the dependencies
again; the first run of a new clone still compiles the Engine's oracle targets.

## Scheduling (not set up by the script)

Windows, Task Scheduler, every night at 02:00 (put the command above in
`<work>\run.cmd` first):

```
schtasks /Create /TN "CyxWiz oracle nightly" /SC DAILY /ST 02:00 /TR "<work>\run.cmd"
```

Linux / macOS, cron (`crontab -e`):

```
0 2 * * * cd $HOME/oracle-nightly && python3 CyxWiz/scripts/oracle/nightly_oracle.py --clone $HOME/oracle-nightly/CyxWiz --reports $HOME/oracle-nightly/reports --devices cpu >> nightly.log 2>&1
```

The GPU entries take a lock per device (ctest `RESOURCE_LOCK`), and a training
run holds its GPU's lease (`GpuRunLease`), so the nightly waits for, rather
than collides with, another training run on the same GPU.
