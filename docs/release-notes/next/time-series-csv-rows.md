kind: fixed
area: engine
page: user-guide/data-studio/time-series.md

The Engine's direct C++ time-series CSV loader now counts only rows
used to build windows. It skips rows with partially numeric fields such
as `12kg` in the target or selected features and reports an empty file
as a missing header.
