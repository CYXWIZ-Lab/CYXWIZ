// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Audio features on the ArrayFire device, batched over clips: the short-time
// Fourier transform, power or magnitude spectrograms, the mel filterbank, log
// and decibel scaling, MFCCs, delta features, Kaldi's filterbank features, PCEN,
// chroma, energy and spectral values per frame, band-limited resampling, the
// training augmentations (gain, noise at an SNR, masks, room echo), voice
// activity and silence trimming, a mel spectrogram back into sound, and the pitch
// of speech. torchaudio is the oracle (of all but the pitch, see MeasurePitch):
// every default and option follows torchaudio.functional / torchaudio.transforms
// 2.10, or librosa 1.1 or a rule written out in float64 where the function says
// so, and the test_oracle_audio_* tests check them against fixtures on CPU, CUDA
// and OpenCL. Everything computes in float32 on the device the calling thread is
// on (ArrayFire's backend and device are per thread); no features and no sound
// come back to the host. A function that cannot run throws std::invalid_argument
// naming the setting (the spec or the clip length), or ArrayFire's af::exception
// from the device.
//
// Layout (column-major ArrayFire dimensions): waveforms are (samples, clips),
// one clip per column, every clip the same length. Features are
// (bins, frames, clips): bins fastest, which is the row-major [clips, frames,
// bins] layout of a Tensor (time-major, as text is [B, T, E]). torchaudio's
// (..., bins, frames) is the transpose of each clip.

#include "api_export.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz {

// Bins 0 .. n/2 of the discrete Fourier transform of real signals along
// dimension 0 (each column one signal), unnormalised: torch.fft.rfft /
// numpy.fft.rfft. Complex float32 for a float32 signal. Every length on every
// backend, and a column's result never depends on the others: ArrayFire's own
// real FFT where it keeps the columns apart, otherwise the first n/2 + 1 bins of
// the full transform.
CYXWIZ_API af::array DeviceRfft(const af::array& signals);

namespace audio {

// The version of these computations. A store of prepared features keys on it:
// a change that alters any result raises it.
inline constexpr int kDspVersion = 1;

// Periodic windows of win_length samples (torch.hann_window(periodic=True),
// torch.hamming_window(periodic=True), torch.ones), centred in n_fft as
// torch.stft pads them: (n_fft - win_length) / 2 zeros on the left.
enum class WindowType { Hann, Hamming, Rectangular };

// How center=true pads each end of a clip by n_fft / 2 samples
// (torch.nn.functional.pad): Reflect mirrors without repeating the edge sample
// (needs a clip longer than n_fft / 2), Constant pads zeros, Replicate repeats
// the edge sample.
enum class PadMode { Reflect, Constant, Replicate };

// torchaudio's mel scales: Htk = 2595 log10(1 + f / 700); Slaney = linear
// below 1 kHz, logarithmic above (librosa's default).
enum class MelScale { Htk, Slaney };

// None leaves the triangles with peak 1; Slaney divides each by its width in
// Hz (equal area).
enum class MelNorm { None, Slaney };

// What a feature's values are: Linear as computed; Log = ln(max(x, floor));
// Decibel = AmplitudeToDB: m log10(max(x, floor)) with m = 10 for power 2 and
// 20 for power 1, then, when top_db > 0, every value at least
// (the clip's largest - top_db).
enum class FeatureScale { Linear, Log, Decibel };

// One spec for every feature. The defaults are torchaudio's
// (transforms.Spectrogram / MelSpectrogram / MFCC): n_fft 400, hop
// win_length / 2, periodic Hann, center with reflect padding, power 2, 128
// mels on the HTK scale without normalisation, f_min 0, f_max the Nyquist
// frequency, linear values; MFCC takes 40 coefficients of the dB mel energies
// with top_db 80.
struct CYXWIZ_API AudioFeatureSpec {
    int sample_rate = 16000;          // Hz
    int n_fft = 400;                  // FFT size; bins = n_fft / 2 + 1
    int win_length = 0;               // window samples, 1 .. n_fft (0 = n_fft)
    int hop_length = 0;               // samples between frames (0 = win_length / 2)
    WindowType window = WindowType::Hann;
    bool center = true;               // pad n_fft / 2 each end: frames = 1 + samples / hop
    PadMode pad_mode = PadMode::Reflect;
    float power = 2.0f;               // |X|^power: 2 power, 1 magnitude
    int n_mels = 128;
    float f_min = 0.0f;               // Hz
    float f_max = 0.0f;               // Hz (0 = sample_rate / 2, integer division as torchaudio)
    MelScale mel_scale = MelScale::Htk;
    MelNorm mel_norm = MelNorm::None;
    FeatureScale scale = FeatureScale::Linear;
    float floor = 1e-10f;             // Log and Decibel clamp (AmplitudeToDB's amin)
    float top_db = 80.0f;             // Decibel: dynamic range kept per clip (<= 0: no limit)
    int n_mfcc = 40;
    int dsp_version = kDspVersion;    // a spec from another version is refused

    int WinLength() const;            // win_length, or n_fft when 0
    int HopLength() const;            // hop_length, or WinLength() / 2 when 0
    int Bins() const;                 // n_fft / 2 + 1
    float FMax() const;               // f_max, or sample_rate / 2 when 0
};

// Empty when the spec can be computed (clip length aside), otherwise why not.
CYXWIZ_API std::string ValidateSpec(const AudioFeatureSpec& spec);

// Frames of a clip of `samples` samples: 1 + (samples + 2 (n_fft / 2) - n_fft)
// / hop with center, 1 + (samples - n_fft) / hop without; 0 when the clip is
// too short (shorter than n_fft without center; not longer than n_fft / 2 with
// reflect padding, as torch refuses).
CYXWIZ_API int64_t FrameCount(const AudioFeatureSpec& spec, int64_t samples);

// The analysis window (n_fft), win_length samples centred in zeros.
CYXWIZ_API af::array FftWindow(const AudioFeatureSpec& spec);

// torch.stft(return_complex=True, normalized=False, onesided=True):
// (samples, clips) -> complex (bins, frames, clips).
CYXWIZ_API af::array Stft(const af::array& waveforms, const AudioFeatureSpec& spec);

// torchaudio.functional.spectrogram (|STFT|^power), then the spec's scale:
// (bins, frames, clips).
CYXWIZ_API af::array Spectrogram(const af::array& waveforms, const AudioFeatureSpec& spec);

// torchaudio.functional.melscale_fbanks(bins, f_min, f_max, n_mels,
// sample_rate, norm, mel_scale): (bins, n_mels), one triangle per column. Made
// once per spec and device, then reused. A filter can be all zero when n_mels
// is high for n_fft, as in torchaudio (512 / 128 mels at 16 kHz has one).
CYXWIZ_API af::array MelFilterbank(const AudioFeatureSpec& spec);

// The mel bands whose filter is all zero: no frequency of the FFT lies inside
// them, so they are 0 in every frame (torchaudio warns about them). Worked out
// on the host; 0 for a spec ValidateSpec refuses.
CYXWIZ_API int EmptyMelBands(const AudioFeatureSpec& spec);

// A spectrogram (bins, frames, clips) projected on the mel filterbank:
// (n_mels, frames, clips), torchaudio.transforms.MelScale. No scaling.
CYXWIZ_API af::array MelScaleSpectrogram(const af::array& spectrogram, const AudioFeatureSpec& spec);

// torchaudio.transforms.MelSpectrogram, then the spec's scale:
// (n_mels, frames, clips).
CYXWIZ_API af::array MelSpectrogram(const af::array& waveforms, const AudioFeatureSpec& spec);

// The spec's scale applied to features (rows, frames, clips): Linear returns
// them, Log and Decibel as FeatureScale says. top_db is per clip (each clip's
// own largest value), which is torchaudio's AmplitudeToDB on one clip or on a
// 4-D (batch, channel, freq, time) input; on a 3-D batch torchaudio takes one
// largest value over every clip.
CYXWIZ_API af::array ScaleFeatures(const af::array& features, const AudioFeatureSpec& spec);

// torchaudio.functional.create_dct(n_mfcc, n_mels, "ortho"): the type-2 DCT,
// (n_mels, n_mfcc). Made once per size and device.
CYXWIZ_API af::array DctMatrix(int n_mfcc, int n_mels);

// The DCT of scaled mel energies (n_mels, frames, clips) -> (n_mfcc, frames,
// clips).
CYXWIZ_API af::array MfccFromMel(const af::array& scaled_mel, int n_mfcc);

// torchaudio.transforms.MFCC(n_mfcc, dct_type 2, norm "ortho"): the mel
// spectrogram, then dB (log_mels false: AmplitudeToDB("power", top_db), whatever
// the power, as torchaudio) or ln(max(x, floor)) (scale Log; torchaudio's
// log_mels adds 1e-6 instead), then the DCT: (n_mfcc, frames, clips). The
// scale must be Log or Decibel, and n_mfcc at most n_mels.
CYXWIZ_API af::array Mfcc(const af::array& waveforms, const AudioFeatureSpec& spec);

// torchaudio.functional.compute_deltas(features, win_length, mode="replicate")
// along the frames of features (bins, frames, clips), each bin on its own:
//   d_t = sum_{k=1..N} k (c_{t+k} - c_{t-k}) / (2 sum_{k=1..N} k^2),
// N = (win_length - 1) / 2 (integer division, so an even win_length computes as
// win_length - 1, as torchaudio), the first and last frame repeated past the
// ends. win_length below 3 throws, as torchaudio refuses it. The delta-delta is
// ComputeDeltas of the deltas. Float32 on the device: N passes, each reading two
// shifted copies of the features (one pass per k, evaluated as it goes), so its
// time grows with the window and its memory beside the input and output stays
// at two copies.
CYXWIZ_API af::array ComputeDeltas(const af::array& features, int win_length = 5);

// ComputeDeltas on each clip's own first lengths[c] frames, as if the clip were
// alone: the last frame repeated past is the clip's own last frame, never the
// batch's padding, and the frames after lengths[c] are 0 in the result. Values
// after a clip's length are never read (NaN or infinity there changes nothing).
// `lengths` is an integer or float vector, one value per clip, taken as 0 to
// frames (0: the clip's deltas are all 0).
CYXWIZ_API af::array ComputeDeltas(const af::array& features, const af::array& lengths, int win_length = 5);

// ---- More features ----

// The window of a KaldiFbank frame, symmetric (its last value equals its
// first): Povey = Hann^0.85, Kaldi's own default.
enum class KaldiWindow { Povey, Hann, Hamming, Rectangular };

// KaldiFbank's settings; the defaults are Kaldi's and
// torchaudio.compliance.kaldi.fbank's, but for the dither, which is 0 here: the
// same clip always gives the same features.
struct CYXWIZ_API KaldiFbankSpec {
    int sample_rate = 16000;            // Hz
    double frame_length_ms = 25.0;      // cut to whole samples
    double frame_shift_ms = 10.0;       // cut to whole samples
    KaldiWindow window = KaldiWindow::Povey;
    float preemphasis = 0.97f;          // 0 .. 1, within each frame; 0: none
    bool remove_dc_offset = true;       // take each frame's mean off it
    bool round_to_power_of_two = true;  // zeros after the frame up to a power of two
    // True: only frames that lie in the clip. False: a frame for every shift,
    // the clip mirrored at its ends (the edge sample repeated).
    bool snip_edges = true;
    int n_mels = 23;                    // 4 or more
    float f_min = 20.0f;                // Hz
    float f_max = 0.0f;                 // Hz; 0 or less: this much from half the sample rate (-400: 400 Hz below it)
    bool use_power = true;              // |X|^2; false: |X|
    bool use_log = true;                // ln(max(x, 1.1920929e-07))

    int FrameLength() const;            // samples
    int FrameShift() const;             // samples
    int FftSize() const;                // the FFT's length
    float FMax() const;                 // f_max in Hz
};

// Empty when these features can be computed, otherwise why not.
CYXWIZ_API std::string ValidateKaldiFbank(const KaldiFbankSpec& spec);

// Frames of a clip of `samples` samples, 0 when it is too short for one: with
// snip_edges 1 + (samples - FrameLength()) / FrameShift(), without (samples +
// FrameShift() / 2) / FrameShift().
CYXWIZ_API int64_t KaldiFrameCount(const KaldiFbankSpec& spec, int64_t samples);

// torchaudio.compliance.kaldi.fbank(dither=0, use_energy=False) of each clip:
// waveforms (samples, clips) -> (n_mels, frames, clips). Each frame loses its
// mean, is pre-emphasised and windowed; triangles on the scale 1127 ln(1 + f /
// 700) sum its spectrum, which leaves out the bin at half the sample rate.
// Kaldi reads samples as 16-bit numbers: for features that match a model
// trained with Kaldi, give waveforms in -1 .. 1 times 32768. Not here: dither,
// the energy column, VTLN, subtract_mean, the Blackman window. A clip shorter
// than a frame, which torchaudio refuses, goes on mirroring back and forth
// without snip_edges and is refused with it.
CYXWIZ_API af::array KaldiFbank(const af::array& waveforms, const KaldiFbankSpec& spec);

// KaldiFbank on each clip's own first lengths[c] samples, as if the clip were
// alone: it is mirrored at its own end, nothing after it is read, and the
// frames after KaldiFrameCount(lengths[c]) are 0. `lengths` is an integer or
// float vector, one value per clip, taken as 0 to samples.
CYXWIZ_API af::array KaldiFbank(const af::array& waveforms, const af::array& lengths, const KaldiFbankSpec& spec);

// torchaudio.functional.preemphasis: y_i = x_i - coefficient x_{i - 1}, the
// first sample unchanged, on each clip of waveforms (samples, clips). It lifts
// the high frequencies, which speech has little of.
CYXWIZ_API af::array Preemphasis(const af::array& waveforms, float coefficient = 0.97f);

// Preemphasis with every sample after a clip's own first lengths[c] set to 0:
// without the lengths, the first sample of a batch's padding would become
// -coefficient x the clip's last one.
CYXWIZ_API af::array Preemphasis(const af::array& waveforms, const af::array& lengths, float coefficient = 0.97f);

// Pcen's settings, librosa's defaults.
struct CYXWIZ_API PcenSpec {
    float gain = 0.98f;          // 0 or more: 1 takes the loudness out, 0 leaves it
    float bias = 2.0f;           // 0 or more
    float power = 0.5f;          // above 0: the root that squeezes what is left
    float time_constant = 0.4f;  // seconds the loudness is averaged over
    float epsilon = 1e-6f;       // what counts as silence, in the features' own unit
};

// Empty when Pcen takes these settings, otherwise why not.
CYXWIZ_API std::string ValidatePcen(const PcenSpec& pcen);

// Per-channel energy normalization (Wang et al., arXiv 1607.05666; librosa.pcen):
// (E / (epsilon + M)^gain + bias)^power - bias^power for features (rows,
// frames, clips) of 0 or more, as a linear Spectrogram or MelSpectrogram, in
// place of their logarithm. M is E averaged over the frames so far, M_t =
// (1 - s) M_{t-1} + s E_t; s comes from time_constant, the spec's sample rate
// and its hop as in librosa. M starts at the clip's first frame; librosa starts
// it as if every earlier value had been 1, which sinks the first frames of a
// quiet clip (its `zi` set to the first frame gives this function's values).
// A frame depends on no later one: a batch's padding never reaches a clip's own
// frames. epsilon is an energy: with samples in -1 .. 1 a quiet recording can
// lie near it (librosa's guide scales samples to 2^31).
CYXWIZ_API af::array Pcen(const af::array& features, const AudioFeatureSpec& spec, const PcenSpec& pcen = {});

// librosa.filters.chroma(sr, n_fft, n_chroma, tuning) with its other defaults:
// (bins, n_chroma), how much each FFT bin counts for each pitch class, C first
// (for 12 classes, or a multiple). `tuning` is how far the music is from A =
// 440 Hz, in classes. Made on the host in float64 once per setting and device.
CYXWIZ_API af::array ChromaFilterbank(const AudioFeatureSpec& spec, int n_chroma = 12, float tuning = 0.0f);

// librosa.feature.chroma_stft(S, tuning) of a linear spectrogram (bins,
// frames, clips), of power 2 as librosa: (n_chroma, frames, clips), each frame
// divided by its largest value; a silent frame is 0. librosa guesses the tuning
// from the audio when none is given; here it is 0.
CYXWIZ_API af::array ChromaSpectrogram(const af::array& spectrogram, const AudioFeatureSpec& spec, int n_chroma = 12,
                                       float tuning = 0.0f);

// ---- One value per frame ----

// Each gives (1, frames, clips). The frames are those of Spectrogram with the
// same spec, so these values can stand beside its bins. A waveform is framed as
// Stft frames it (n_fft samples, center, pad_mode) but not windowed. librosa's
// defaults pad otherwise: `rms` as PadMode::Constant, `zero_crossing_rate` as
// PadMode::Replicate.

// librosa.feature.rms: the root of the mean square of each frame's n_fft
// samples.
CYXWIZ_API af::array RmsEnergy(const af::array& waveforms, const AudioFeatureSpec& spec);

// librosa.feature.zero_crossing_rate: how many of a frame's samples have
// another sign than the one before, over n_fft. The first sample never counts;
// a sample within 1e-10 of 0 counts as positive.
CYXWIZ_API af::array ZeroCrossingRate(const af::array& waveforms, const AudioFeatureSpec& spec);

// librosa.feature.spectral_centroid(S): the mean frequency in Hz, each bin
// weighted by its value in a linear spectrogram (bins, frames, clips) of 0 or
// more. librosa's own default is a magnitude spectrogram (power 1). A silent
// frame gives 0.
CYXWIZ_API af::array SpectralCentroid(const af::array& spectrogram, const AudioFeatureSpec& spec);

// librosa.feature.spectral_bandwidth(S, p=2): how far the frequencies spread
// around the centroid, the root of their weighted mean square distance, in Hz.
CYXWIZ_API af::array SpectralBandwidth(const af::array& spectrogram, const AudioFeatureSpec& spec);

// librosa.feature.spectral_rolloff(S, roll_percent=share): the frequency of the
// first bin up to which the frame holds at least `share` (above 0, below 1) of
// its sum, in Hz. A silent frame gives 0.
CYXWIZ_API af::array SpectralRolloff(const af::array& spectrogram, const AudioFeatureSpec& spec, float share = 0.85f);

// ---- Resampling ----

// Samples after Resample: ceil(new * samples / orig) with the rates divided by
// their greatest common divisor (torchaudio's target length); samples itself
// for equal rates; 0 for a rate below 1.
CYXWIZ_API int64_t ResampledLength(int64_t samples, int orig_rate, int new_rate);

// Empty when Resample takes this rate pair, otherwise why not: a rate below
// 1 Hz, or rates whose filter would pass 2^24 values (they share only a small
// divisor, as 44100 and 16001).
CYXWIZ_API std::string ValidateResample(int orig_rate, int new_rate);

// The first input samples that decide the first `out_samples` of Resample's
// output: read (decode) only these, and Resample gives the same first
// out_samples as from the whole clip. out_samples itself for equal rates.
CYXWIZ_API int64_t ResampleInputLength(int64_t out_samples, int orig_rate, int new_rate);

// Where to start decoding for the output samples from `first` of a whole
// recording's Resample: from input sample `input_first`, a block boundary of
// the rates divided by their greatest common divisor, far enough before
// `first` for the filter's reach. Resample of the inputs from there gives the
// whole recording's output samples first, first + 1, ... after its first
// `skip`, and ResampleInputLength(skip + n) inputs decide the next n of them,
// so a long recording costs only its window. {first, 0} for equal rates.
struct ResampleWindow {
    int64_t input_first = 0;
    int64_t skip = 0;
};

// The ResampleWindow of the output samples from `first` (0 or less: from the
// start), for a recording at orig_rate resampled to new_rate.
CYXWIZ_API ResampleWindow ResampleWindowOf(int64_t first, int orig_rate, int new_rate);

// torchaudio.functional.resample with its defaults: band-limited, a
// Hann-windowed sinc (sinc_interp_hann) with 6 zero crossings and the cut-off at
// 0.99 of the lower Nyquist frequency, evaluated at integer positions (the rates
// divided by their greatest common divisor): (samples, clips) ->
// (ResampledLength(samples, orig_rate, new_rate), clips). Equal rates return
// the waveforms. A long clip or a large batch is resampled in blocks that
// overlap by the filter's width, so the device memory it needs beside its input
// and output stays at about 64 to 128 MB whatever its length. Rate pairs ValidateResample
// refuses throw.
CYXWIZ_API af::array Resample(const af::array& waveforms, int orig_rate, int new_rate);

// ---- Training augmentation ----

// torchaudio.functional's gain, add_noise and mask_along_axis, with every
// random draw given by the caller. The draws are counter-based: a value depends
// on a key and an index alone, never on the batch it is computed in or on how
// many values came before, so a run that resumes or replays an epoch draws the
// same values. The host and the device compute the same uniforms bit for bit; a
// normal value is made from two of them on the device (Box-Muller), the same on
// every backend up to float32 rounding of log, sqrt and cos.

// SplitMix64's finaliser: a well-mixed 64-bit number from z, the same on every
// platform and compiler.
CYXWIZ_API uint64_t CounterHash(uint64_t z);

// The uniform number `index` of the stream `key`, in (0, 1): with h =
// CounterHash(key ^ CounterHash(index)), (2 (h >> 41) + 1) / 2^24, one of 2^23
// equally spaced values, each exact in float32; never 0 or 1.
CYXWIZ_API float CounterUniform(uint64_t key, uint64_t index);

// CounterUniform on the device: keys and indices are u64 arrays of one shape
// (or keys one value); the float32 result is the host's bit for bit, on every
// backend (u64 wrap-around products, shifts and constants in ArrayFire).
CYXWIZ_API af::array CounterUniforms(const af::array& keys, const af::array& indices);

// Standard normal noise, (samples, clips) float32 on the device: value i of
// clip c is sqrt(-2 ln(1 - u)) cos(2 pi v) with u = CounterUniform(keys[c],
// 2 i) and v = CounterUniform(keys[c], 2 i + 1). `keys` is a u64 vector, one
// key per clip. A clip's first n values are the same whatever `samples` is.
// Made in runs of about 2^20 values, so its working memory beside the noise
// (4 bytes a value) stays near 40 MB whatever the batch.
CYXWIZ_API af::array CounterNormal(int64_t samples, const af::array& keys);

// torchaudio.functional.gain on each clip: waveforms (samples, clips) times
// 10^(gain_db / 20), gain_db one float32 value per clip. A clip with 0 dB is
// returned unchanged (bit for bit). Nothing is clipped.
CYXWIZ_API af::array Gain(const af::array& waveforms, const af::array& gain_db);

// torchaudio.functional.add_noise(waveform, noise, snr, lengths) on each clip
// of waveforms (samples, clips): the noise (same shape) is scaled so that the
// clip's first lengths[c] samples have the signal-to-noise ratio snr_db[c] (in
// dB, energies over those samples), and added to them. Unlike torchaudio,
// samples after a clip's length are left as they are (a batch's padding stays
// 0). A silent clip (energy 0) and a clip with an infinite SNR are returned
// unchanged, as torchaudio's scale of 0 gives; so is a clip whose noise is all
// 0 there (torchaudio divides by 0). `snr_db` is float32 and `lengths` an
// integer or float vector, one value per clip. The energies are summed in
// runs of about 2^20 values, so its working memory beside the waveforms, the
// noise and the result stays near 40 MB whatever the batch.
CYXWIZ_API af::array AddNoise(const af::array& waveforms, const af::array& noise, const af::array& snr_db,
                              const af::array& lengths);

// The mask torchaudio.functional.mask_along_axis(_iid) draws from its two
// uniform numbers: width = u_width * mask_param, low = u_start * (size -
// width) (float32, as torch.rand), first = trunc(low), end = trunc(low) +
// trunc(width). Positions first .. end - 1 are masked (none when end <= first).
struct MaskSpan {
    int64_t first = 0;
    int64_t end = 0;
};
// The span of one mask along an axis of `size` positions, from mask_param and
// the two uniform numbers, as torchaudio draws it. Pass min(mask_param, size)
// for a mask that is never wider than the axis.
CYXWIZ_API MaskSpan MaskSpanOf(float u_width, float u_start, int mask_param, int64_t size);

// Features (bins, frames, clips) with positions first .. end - 1 along `axis`
// (0: bins, as torchaudio's frequency masks; 1: frames, as its time masks) set
// to `value` in each clip: `firsts` and `ends` are integer (masks, clips)
// arrays, mask m of clip c from firsts(m, c) to ends(m, c). A mask with end <=
// first masks nothing; masks may overlap. Other values are unchanged.
CYXWIZ_API af::array MaskAlongAxis(const af::array& features, const af::array& firsts, const af::array& ends, int axis,
                                   float value = 0.0f);

// ---- Rooms and recorded noise, for training ----

// torchaudio.functional.fftconvolve(mode="full") along the samples: each clip
// of waveforms (samples, clips) convolved with its kernel, kernels (taps,
// clips) or (taps, 1) for one kernel for all: (samples + taps - 1, clips). At
// most 2^20 taps. The transforms follow the kernel's length, not the clip's,
// and go over the clips in blocks, so the working memory beside input and
// output is about one more copy of the clips.
CYXWIZ_API af::array Convolve(const af::array& waveforms, const af::array& kernels);

// A room's echo on each clip of waveforms (samples, clips): `responses` are
// room impulse responses, (taps, clips) or (taps, 1) for one room for all, at
// the waveforms' sample rate, shorter ones ending in zeros. The direct sound is
// a response's largest value by size: the response is divided by it and starts
// at it, and what lies before it is dropped. The result is the clip plus the
// clip convolved with the rest of the response, so the direct sound is the clip
// itself, sample for sample: the clean clip stays the exact target for a
// network that removes the echo. The loudness is not set back to what it was. A
// response with nothing after its direct sound, or all zeros, leaves the clip
// as it is, bit for bit.
//
// Only a clip's first lengths[c] samples sound and get an echo; the samples
// after them are left as they are, and an echo that rings on past them is cut.
// `lengths` is an integer or float vector, one value per clip.
CYXWIZ_API af::array AddRoomEcho(const af::array& waveforms, const af::array& responses, const af::array& lengths);

// The least MadeRoom::direct_to_echo_db: an echo 100 dB above the voice.
inline constexpr float kMinDirectToEchoDb = -100.0f;

// A made room, for MakeRoomResponses.
struct CYXWIZ_API MadeRoom {
    float rt60_seconds = 0.4f;       // the time in which the echo falls by 60 dB; above 0
    float direct_to_echo_db = 6.0f;  // the direct sound's energy over the whole echo's; kMinDirectToEchoDb or more, infinity: no echo
    uint64_t key = 0;                // the noise the echo is made of (CounterNormal)
};

// Room impulse responses made from noise that dies away, (taps, rooms): value 0
// is the direct sound, 1; value i is g n_i 10^(-3 i / (sample_rate
// rt60_seconds)) with n_i = CounterNormal's value i for the room's key, and g
// such that the values from 1 on have the energy 10^(-direct_to_echo_db / 10)
// exactly. rt60_seconds x sample_rate taps hold all of the echo that counts.
// The same key gives the same room on every device, up to float32 rounding. All
// frequencies die away at the same rate; in a real room the high ones die
// faster. At most 2^20 taps.
CYXWIZ_API af::array MakeRoomResponses(int64_t taps, int sample_rate, const std::vector<MadeRoom>& rooms);

// A piece of a recording, for RecordingPieces.
struct CYXWIZ_API RecordingPiece {
    int64_t first = 0;   // where the recording starts in the samples given
    int64_t length = 0;  // the recording's samples, 1 or more
    int64_t start = 0;   // where the piece starts in the recording, 0 .. length - 1
};

// Pieces of recordings, for AddNoise: `recordings` is one vector with any number
// of recordings one after another (at most 2^30 samples), and column c of the
// result (samples, pieces) is `samples` samples of its recording from the
// piece's start. A piece that reaches its recording's end goes on at the
// recording's beginning, as often as needed; the seam is not smoothed.
CYXWIZ_API af::array RecordingPieces(const af::array& recordings, const std::vector<RecordingPiece>& pieces,
                                     int64_t samples);

// ---- Voice activity ----

// What VoiceActivity takes for sound.
struct CYXWIZ_API VoiceActivitySpec {
    // How far a frame must stand above the background: the mean over the bands
    // of r - 1 - ln r, r = the band's power over its background (at least 1).
    // Steady noise stays under about 0.35; 0.4 is 3.4 dB more in every band, or
    // 6 dB more in a quarter of them.
    float threshold = 0.4f;
    // 1 .. 120: the background counts as at most this far below the clip's
    // loudest frame, so a faint hiss after digital silence is no sound.
    float range_db = 60.0f;
    // An activity shorter than this is dropped. A click is as long as the
    // window that sees it plus 40 ms: only a longer setting drops it.
    float shortest_ms = 60.0f;
    // Frames this close to an active one are active too, on both sides: soft
    // beginnings and ends stay, and short pauses are bridged.
    float hold_ms = 100.0f;
};

// Empty when voice activity can be decided on these frames with these settings,
// otherwise why not.
CYXWIZ_API std::string ValidateVoiceActivity(const VoiceActivitySpec& activity, const AudioFeatureSpec& spec);

// Which frames of each clip hold sound that stands out from the clip's own
// background, 1 or 0: (1, frames, clips), the frames being those of
// Spectrogram(waveforms, spec). Of `spec` the sample rate, n_fft, the window,
// the hop and center are used; at a clip's ends it is mirrored whatever pad_mode
// says. Each clip is judged on its first lengths[c] samples as if it were
// alone: nothing after them is read, and the frames after its own are 0.
// `lengths` is an integer or float vector, one value per clip, taken as 0 to
// samples.
//
// The power in 40 mel bands from 80 Hz to 8 kHz (or half the sample rate), each
// averaged over the 20 ms on both sides; the background is each band's mean over
// the quietest tenth of the clip's frames; a frame is active when it stands far
// enough above it (VoiceActivitySpec). Neither the clip's level nor the colour
// of a steady noise matters. It does not tell speech from other sounds; a
// sound that goes on through the whole clip is background; noise that swings by
// 8 dB or more passes as sound.
//
// No library computes this: the reference is the same rule written out frame by
// frame in float64.
CYXWIZ_API af::array VoiceActivity(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& spec,
                                   const VoiceActivitySpec& activity = {});

// What TrimSilence takes away: Ends the silence before the first and after the
// last active frame, All every inactive stretch.
enum class SilenceTrim { Ends, All };

// Each clip without its silence, moved to the front: waveforms (samples, clips)
// and their own `lengths` in, (samples, clips) out with zeros after what is
// left, and `kept` (s32, one value per clip) the samples left. `activity` (1,
// frames, clips) marks the frames of `spec` above 0, as VoiceActivity gives it;
// a sample belongs to the frame whose centre is nearest. The samples kept are
// not changed, and no cross-fade is put where two stretches meet. A clip with
// no active frame has 0 samples left.
CYXWIZ_API af::array TrimSilence(const af::array& waveforms, const af::array& lengths, const af::array& activity,
                                 const AudioFeatureSpec& spec, SilenceTrim trim, af::array& kept);

// ---- Level ----

// The level EvenLevel brings a recording to. dB are of full scale: a sine from
// -1 to 1 has a level of -3 dB and a peak of 0.
struct CYXWIZ_API LevelSpec {
    // -60 .. 0: the level, the root mean square of the recording's samples.
    float target_db = -23.0f;
    // target_db .. 0: no sample goes above this. A recording with loud peaks
    // stays below target_db for it.
    float peak_db = -1.0f;
    // 0 .. 120: no recording is raised by more, so an empty one does not become
    // a loud hiss.
    float most_gain_db = 40.0f;
};

// Empty when recordings can be brought to this level, otherwise why not.
CYXWIZ_API std::string ValidateLevel(const LevelSpec& level);

// Each clip (samples, clips) times one gain of its own, the smallest of the
// three LevelSpec allows: the sound is louder or softer and otherwise the same.
// Level and peak are measured over the clip's first lengths[c] samples (an
// integer or float vector, one value per clip, taken as 0 to samples); nothing
// after them is read, and they are 0 in the result. Digital silence stays as it
// is. `gains`, when given, gets the gain of each clip (f32, a factor).
//
// The gain is torch's sqrt(mean(x^2)) and max(|x|) put together;
// torchaudio.functional.gain applies it.
CYXWIZ_API af::array EvenLevel(const af::array& waveforms, const af::array& lengths, const LevelSpec& level = {},
                               af::array* gains = nullptr);

// ---- A mel spectrogram back into sound ----

// The steps back, each on its own and in a row (MelToAudio). `spec` is the one
// the features were made with. The clips of a batch have one length and never
// touch each other.

// torch.istft(normalized=False, onesided=True) of complex spectra (bins,
// frames, clips) -> (samples, clips): the inverse FFT of each frame, windowed
// and added up hop_length apart, over the sum of the squared windows. `length`
// is the samples returned; 0 is every sample the frames hold of the clip:
// hop (frames - 1) with center (one more for an odd n_fft), n_fft + hop
// (frames - 1) without. Past the last frame's end the samples are 0. Refused,
// as torch does: a hop above win_length, and settings whose squared windows add
// up to about 0 (below 1e-11) at a sample returned, as a Hann window without
// center, whose first value is 0.
CYXWIZ_API af::array InverseStft(const af::array& spectra, const AudioFeatureSpec& spec, int64_t length = 0);

// ScaleFeatures undone: Linear returns the features, Log exp(x), Decibel
// 10^(x / m) with m = 10 for power 2 and 20 for power 1 (another power is
// refused). What the floor and top_db cut off does not come back: a value they
// raised returns as the raised one.
CYXWIZ_API af::array UnscaleFeatures(const af::array& features, const AudioFeatureSpec& spec);

// The spectrogram (bins, frames, clips), 0 or more, behind a linear mel
// spectrogram (n_mels, frames, clips). With refine_steps 0 it is
// torchaudio.transforms.InverseMelScale: the least-squares solution of least
// norm, its negative values set to 0 (all-zero and dependent bands allowed,
// torchaudio's driver "gelsd"). Setting them to 0 leaves the mel spectrogram
// 6 to 10 % off on speech; each refinement step brings the solution's own mel
// spectrogram closer (Lee and Seung's multiplicative update for the squared
// error, which never makes it larger), 50 steps to about 1 %. A mel value below
// 0, which no spectrogram has, counts as 0 there. A value that is not finite,
// and more than 2048 mels, are refused. The inverse of the filterbank is made
// once per spec and device, then reused.
CYXWIZ_API af::array InverseMelScale(const af::array& mel, const AudioFeatureSpec& spec, int refine_steps = 50);

// Called before each Griffin-Lim step (step 0 .. steps - 1) once the device has
// finished the step before it, for a progress line and a Stop button. False
// stops there: the result is an empty array.
using GriffinLimCallback = std::function<bool(int step, int steps)>;

// torchaudio.functional.griffinlim(rand_init=False): the sound (samples, clips)
// whose spectrogram is close to `magnitudes` (bins, frames, clips), |STFT|^power
// of the spec, 0 or more. The phase starts at 0, so the same input gives the
// same sound; each step takes the phase of the last sound's STFT, sped up by
// `momentum` (0 .. below 1; 0 is the plain Griffin-Lim). `length` as in
// InverseStft; a length whose STFT has another number of frames is refused.
// Each step is one inverse and one forward STFT; the memory it needs grows with
// n_fft x frames x clips, not with the steps. `on_step` changes no value.
CYXWIZ_API af::array GriffinLim(const af::array& magnitudes, const AudioFeatureSpec& spec, int steps = 32,
                                float momentum = 0.99f, int64_t length = 0,
                                const GriffinLimCallback& on_step = {});

// MelToAudio's settings: InverseMelScale's and GriffinLim's.
struct MelToAudioOptions {
    int refine_steps = 50;
    int griffin_lim_steps = 32;
    float momentum = 0.99f;
    GriffinLimCallback on_step = {};
};

// Features as MelSpectrogram gives them for `spec` (its scale included) back
// into sound (samples, clips): UnscaleFeatures, InverseMelScale, GriffinLim.
// The features as the DSP core made them: undo any later normalization first.
CYXWIZ_API af::array MelToAudio(const af::array& features, const AudioFeatureSpec& spec,
                                const MelToAudioOptions& options = {}, int64_t length = 0);

// ---- The STFT and its inverse inside a network ----

// What a layer or a loss that works on spectra needs: each clip of a padded
// batch on its own samples, and the way back for gradients. `lengths` holds the
// samples of each clip that are its own (0 .. samples); each clip comes out as it
// would alone, whatever the batch is padded to, and what the batch holds after a
// clip's own samples or frames is never read. For clips of one length give it
// for each of them. The functions work in blocks of frames, so a long clip never
// has all its frames in memory at once.
//
// The gradient of a complex value z is dL/dRe z + i dL/dIm z, as torch's.

// Whether InverseStft can bring sound of any length back with these settings:
// "" or why not, in InverseStft's own words. InverseStft looks at one length, so
// it may take a clip whose end misses the place where the windows add up to 0.
CYXWIZ_API std::string ValidateInverseStft(const AudioFeatureSpec& spec);

// Stft of each clip's own samples: (samples, clips) -> (bins, frames, clips), 0
// after the clip's own FrameCount frames. With center a clip is padded at its
// own end.
CYXWIZ_API af::array Stft(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& spec);

// The gradient of the sound (samples, clips) from the gradient of its spectrum
// (bins, frames, clips), Stft's: its adjoint, <Stft(x), G> = <x, StftAdjoint(G)>
// with <A, B> the sum of Re A Re B + Im A Im B. 0 after a clip's own samples.
CYXWIZ_API af::array StftAdjoint(const af::array& gradient, const af::array& lengths, const AudioFeatureSpec& spec,
                                 int64_t samples);

// InverseStft of each clip's own frames back to its own samples: (bins, frames,
// clips) -> (samples, clips), 0 after them; torch.istft(length = the clip's own
// samples) of each clip alone. `samples` is the batch's length and `frames` its
// FrameCount. Refused as ValidateInverseStft says.
CYXWIZ_API af::array InverseStft(const af::array& spectra, const af::array& lengths, const AudioFeatureSpec& spec,
                                 int64_t samples);

// The gradient of the spectrum (bins, frames, clips) from the gradient of the
// sound (samples, clips), InverseStft's: its adjoint, <InverseStft(X), g> =
// <X, InverseStftAdjoint(g)>. The imaginary parts of bin 0 and, for an even
// n_fft, of the last bin get 0: no sound depends on them.
CYXWIZ_API af::array InverseStftAdjoint(const af::array& gradient, const af::array& lengths,
                                        const AudioFeatureSpec& spec);

// ---- The pitch of speech ----

// The version of MeasurePitch. A store of measured pitch keys on it: a change
// that alters any result raises it.
inline constexpr int kPitchVersion = 1;

// What counts as a pitch. A lower f_min needs a longer piece of the recording
// per value (three periods of f_min: 46 ms at 65 Hz); a wider range invites
// values an octave off.
struct CYXWIZ_API PitchSpec {
    float f_min = 65.0f;              // Hz, the lowest pitch looked for
    float f_max = 600.0f;             // Hz, the highest; at most sample_rate / 4
    // 0 .. 1: how far from repeating exactly (0) a frame may be to count as
    // voiced. Higher finds more pitch, in breath and noise too. Noise itself is
    // near 0.7. A frame a little past it stays voiced between voiced ones, and
    // one a little under it unvoiced between unvoiced ones.
    float threshold = 0.3f;
    int pitch_version = kPitchVersion;  // settings from another version are refused
};

// Empty when pitch can be measured with these settings, otherwise why not.
CYXWIZ_API std::string ValidatePitch(const PitchSpec& pitch, int sample_rate);

// The pitch in Hz of waveforms (samples, clips) at each frame of the mel
// spectrogram `mel` describes, 0 where there is none (silence, noise, an
// unvoiced sound): (1, frames, clips), frames = FrameCount(mel, samples). Of
// `mel` only sample_rate, n_fft, the hop, center and pad_mode are read, to place
// the frames: value j is measured around the sample frame j is centred on
// (j hop with center, j hop + n_fft / 2 without), to within a quarter of the
// range's longest period. Past a clip's ends the samples are 0, whatever
// pad_mode says.
//
// Each frame's possible periods are the minima of YIN's cumulative mean
// normalized difference (de Cheveigne and Kawahara, 2002) over two periods of
// f_min, refined by parabolas. One path of least cost over the whole clip then
// takes one of the frame's four best, or unvoiced: a poor minimum, a long period,
// a jump of the pitch and a change of voicing cost, an unvoiced frame costs the
// threshold. So a frame's value depends on its neighbours, and a single frame
// that looks an octave off does not break a line. An octave up is followed when
// the higher sound lasts 0.3 s; a shorter one joined to it without a pause may
// be given its half.
// A frame more than 50 dB under its clip's loudest frame has no pitch, and
// neither has a frame with a value that is not finite. A result may pass f_min
// or f_max by up to one sample of the period. A sound whose pitch lies above
// f_max can be given a half or a third of it. The frames are measured in blocks;
// what is kept for the path is a few values per frame.
CYXWIZ_API af::array MeasurePitch(const af::array& waveforms, const AudioFeatureSpec& mel, const PitchSpec& pitch = {});

// MeasurePitch on each clip's own first lengths[c] samples, as if the clip were
// alone: samples after them are never read (NaN there changes nothing), and the
// frames after FrameCount(mel, lengths[c]) are 0. `lengths` is an integer or
// float vector, one value per clip, taken as 0 to samples.
CYXWIZ_API af::array MeasurePitch(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& mel,
                                  const PitchSpec& pitch = {});

}  // namespace audio
}  // namespace cyxwiz
