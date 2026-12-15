kind: fixed
area: training
page: concepts/expected-compute-path.md

**A run that moves to the CPU says why and what to do.** When the device you picked could not be used and the run recovered on the CPU, the dashboard's compute path line listed every part with internal stage names and codes. It is now one sentence: which device was picked, where the run ran, why (for example, the device is not verified on this PC), and what to do (Preferences > Devices). The log keeps each part with its codes.
