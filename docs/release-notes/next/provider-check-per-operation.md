kind: changed
area: training
page: concepts/provider-checks.md

A GPU provider that fails one of Verify's checks is now left out on that device only for the operations that failed (the ones whose check gave wrong numbers), and still runs the operations whose checks passed; a check that timed out or crashed, or a failed device probe, still leaves it out for every operation. Before, one failed check switched the provider off for everything on that device. Preferences > Devices, the Compile sentence and the run's Expected path say which operations are left out.
