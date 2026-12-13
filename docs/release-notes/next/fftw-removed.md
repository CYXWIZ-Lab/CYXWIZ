kind: removed
area: general
page: legal/third-party-notices.md

**CyxWiz no longer uses FFTW.** Audio was its only user; its Fourier transforms now run on ArrayFire, as everywhere else in the Engine. The Engine, the Server Node and the plugin SDK neither link nor need FFTW, and building from source does not install it. ArrayFire is a separate library and may use FFTW itself: the one from Homebrew does, so the macOS packages, which carry that ArrayFire, still contain FFTW with its licence.
