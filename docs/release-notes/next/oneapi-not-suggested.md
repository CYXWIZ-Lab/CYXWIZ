kind: fixed
area: install
page: install/supported-gpus.md

The Engine and the Installer no longer suggest oneAPI for training. **Use fastest route**, the Installer's best measured configuration and the route offered when OpenCL fails could name it on Intel graphics, where longer training runs on oneAPI can give wrong results or stop. They now name OpenCL or the CPU and say why oneAPI is left out. You can still choose oneAPI yourself.
