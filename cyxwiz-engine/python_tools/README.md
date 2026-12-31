# python_tools

Python code the Engine runs for its Script Editor's language intelligence,
its Variable Explorer, its debugger and its plots
(TOFIX133 P3, decision D2): completion, hover, signature help, go to
definition (Jedi) and problems (pyflakes). The owner chose (2026-10-02) to
ship these with the Engine, so they work offline in every project without
touching the project's environment.

- `cyxwiz_intel.py`: the Engine's service. It imports the packages below
  from this folder without leaving the folder on `sys.path`.
- `wheels/`: the packages as published on PyPI. The build unpacks them next
  to the Engine executable (`<exe dir>/python_tools/`), and release packages
  ship that folder (`redist/scripts/package_release.py`).
- `cyxwiz_vars.py`: the Variable Explorer and Data Viewer reader (TOFIX133
  P5): lists a namespace's variables, expands values, gives the Data Viewer
  bounded columns, copies, saves CSV, deletes. Standard library only; it
  never imports numpy or pandas itself.
- `cyxwiz_debug.py`: the Script Editor debugger runtime (TOFIX133 P6):
  breakpoints with conditions and hit counts, step over/into/out, pause,
  stop on uncaught errors, the paused frames' values, Watch and the Console
  in a paused frame. It pauses on the run's own thread with the GIL free.
- `cyxwiz_capture.py` + `cyxwiz_mpl_backend.py` (TOFIX134 P5.2): installed
  once when Python starts; matplotlib's backend becomes the bundled one, so
  plt.show() figures reach the Engine from scripts, notebooks and the
  Console. A finder imports the bundled modules by name without putting this
  folder on `sys.path` (a user's module of the same name still wins).
- `cyxwiz.py` (TOFIX134 P5): the matplotlib-like plot API (`import cyxwiz`;
  scatter, hist, bar, ... one function per plot kind), opening Engine Plot
  windows through the sinks `cyxwiz_capture` holds. Standard library only;
  uses numpy when the data is numpy / pandas.
- `table_package/`: what `cyxwiz-engine --export-package` copies into a
  package that scores new rows without the Engine (`src/core/table_package.h`):
  `predict.py` (the command), `prepare.py` (reads the rows, runs the steps)
  and `README.in.md`, whose `{{names}}` the export fills. They run in the
  user's own Python with duckdb, pyarrow and numpy, never in the Engine's.
  `cyxwiz-engine/tests/table_package/check_table_package.py` tests them.
- `tests/test_cyxwiz_intel.py`, `tests/test_cyxwiz_vars.py`,
  `tests/test_cyxwiz_debug.py`, `tests/test_cyxwiz_capture.py`,
  `tests/test_cyxwiz_plot.py`: run by ctest against the unpacked folder.

| Package | Version | Licence | SHA-256 of the wheel |
| --- | --- | --- | --- |
| jedi | 0.20.0 | MIT | 7bdd9c2634f56713299976f4cbd59cb3fa92165cc5e05ea811fb253480728b67 |
| parso | 0.8.7 | MIT | a8926eb2a1b915486941fdbd31e86a4baf88fe8c210f25f2f35ecec5b574ca1c |
| pyflakes | 4.0.1 | MIT | 1559b701962c803eadeb9c215dbac279585367b73ac12e1f0c42868785e6caad |

The licence texts are inside each wheel (`*.dist-info/`) and ship with the
unpacked packages. Jedi needs parso >= 0.8.6, < 0.9.0.

To update: `python -m pip download --no-deps -d wheels jedi parso pyflakes`,
replace the old wheels, update this table, and run the ctest
`python_tools_intel`.
