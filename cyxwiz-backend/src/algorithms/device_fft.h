#pragma once

// FFTs of any length on every ArrayFire backend (ORA-13 / ORA-14).
//
// ArrayFire's OpenCL backend runs clFFT, which plans only lengths whose prime
// factors are small: a prime length such as 257 throws "Invalid input
// argument" (202), and some mixed lengths give wrong values. On OpenCL a
// length with a prime factor above 7 goes through Bluestein's algorithm (the
// chirp-z transform), which computes the same DFT with power-of-two FFTs on
// the same device. Every other backend, and every other length, calls
// ArrayFire's FFT directly.
//
// Semantics are ArrayFire's: along dimension 0 (each column of a matrix is
// one signal), the forward transform unnormalised, the inverse scaled by the
// given factor. The real transform, DeviceRfft, is public (cyxwiz/audio_dsp.h);
// DeviceIrfft undoes it.

#include <arrayfire.h>

namespace cyxwiz {

af::array DeviceFft(const af::array& signal);
af::array DeviceIfftNorm(const af::array& spectrum, double scale);
// torch.fft.irfft along dimension 0: real signals of `length` samples from
// their bins 0 .. length / 2, scaled by 1 / length. The imaginary parts of bin
// 0 and, for an even length, of the last bin are not read. Each column on its
// own, as DeviceRfft.
af::array DeviceIrfft(const af::array& bins, dim_t length);
af::array DeviceFft2(const af::array& image);
af::array DeviceIfft2Norm(const af::array& spectrum, double scale);

// Whether ArrayFire's own FFT plans this length on the active backend.
bool NativeFftLength(dim_t length);

} // namespace cyxwiz
