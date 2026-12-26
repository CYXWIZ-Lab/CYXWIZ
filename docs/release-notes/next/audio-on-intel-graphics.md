kind: fixed
area: training
page: user-guide/training/audio.md

Audio training on Intel graphics:

- **Normalize** with **Per bin, fitted on Train** no longer stops with "Double precision not supported for this device" on a GPU without double precision, such as Intel Iris Xe.
- With oneAPI, room echo, pitch and spectrogram features could sometimes come out wrong without an error, or stop with "UR_RESULT_ERROR_OUT_OF_RESOURCES". That cause is fixed, but longer training runs on oneAPI can still go wrong: see the known issues, and train on OpenCL.
