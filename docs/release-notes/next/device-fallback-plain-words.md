kind: fixed
area: training
page: concepts/expected-compute-path.md

**A run that moves to the CPU says why and what to do.** When the device you picked could not be used and the run recovered on the CPU, the dashboard's compute path line listed every part with internal stage names and codes. It now says in plain words which device was picked, where the run ran, why (the device is not verified on this PC, its verification no longer holds, the model cannot run on it, it is not on this PC, or it did not start), and what to do. The log keeps each part with its codes.
