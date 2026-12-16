kind: fixed
area: training
page: concepts/gpu-providers.md

**Linux: the Engine no longer aborts on its first device query when ArrayFire 3.10 with its oneAPI backend is installed** ("free(): invalid pointer"). Signal-processing and time-series features that use the FFT no longer crash on Linux with ArrayFire's CPU backend. ArrayFire brings its own copy of the spdlog logging library, and its CPU backend its own FFT library, and the Engine's copies were taking their place. The Engine now keeps its spdlog private and has no FFT library of its own, and the backend's messages still reach the Engine's log and the Console panel. One change on Linux: a plugin that logs through spdlog itself, instead of the plugin context's `LogInfo`, now writes only to the terminal, not to the Engine's log. The Simulation (MuJoCo) add-on and the example plugins log through their plugin context, so their messages reach the Engine's log on every platform.
