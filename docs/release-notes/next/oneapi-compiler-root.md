kind: fixed
area: internals
page: internals/architecture/compute-path-standard.md

Building from source with the oneAPI provider (`CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER`, the `gpu-dev` preset): when `CYXWIZ_ONEAPI_COMPILER_ROOT` is empty the configure now reads `CMPLR_ROOT`, then `ONEAPI_ROOT`, from the environment at every configure, not only the first, so a build folder configured before the oneAPI environment was set finds the DPC++ compiler afterwards. When no compiler is found, the warning and the provider table say how to set the root.
