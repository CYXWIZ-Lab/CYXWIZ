#pragma once

// What the audio DSP core's sources share (audio_dsp.cpp and the audio_*.cpp beside it).

#include "cyxwiz/audio_dsp.h"

#include <arrayfire.h>

#include <functional>
#include <string>

namespace cyxwiz::audio::detail {

// Throws std::invalid_argument: "audio DSP: " and the reason.
void Refuse(const std::string& why);

void RequireValid(const AudioFeatureSpec& spec);

// A table (window, filterbank, DCT matrix, inverse filterbank) made once per
// `parameters` and device, then shared.
af::array Cached(const std::string& parameters, const std::function<af::array()>& make);

// The settings the mel filterbank of a spec depends on, as a Cached key.
std::string MelParameters(const AudioFeatureSpec& spec);

// float32 (samples, clips); a vector is one clip.
af::array AsClips(const af::array& waveforms);

// One value per clip as a row (1, clips) of `type`.
af::array PerClip(const af::array& values, dim_t clips, const char* what, af::dtype type = f32);

// Samples of each clip per run, so that a run over all clips holds about 2^20
// values: what is computed run by run needs that much working memory, whatever
// the batch.
dim_t RunSamples(dim_t samples, dim_t clips);

// Refuses an array whose elements an s32 index cannot count.
void RequireIndexable(dim_t values, const char* what);

// An integer row held in low .. high (af::max(row, int) would be a reduction,
// not a bound).
af::array WithinRow(const af::array& row, int64_t low, int64_t high);

// FrameCount of clips of `samples` samples; refuses clips too short for one
// frame.
dim_t FramesOf(const AudioFeatureSpec& spec, dim_t samples);

// The samples the spec's frames are cut from: the clips with n_fft / 2 more at
// each end with center (pad_mode), themselves without. `frames` = FramesOf.
af::array PaddedClips(const af::array& clips, const AudioFeatureSpec& spec, dim_t& frames);

// Framed values computed at once (16 MB): what bounds the working memory of a
// long clip or a large batch.
inline constexpr dim_t kBlockValues = dim_t{1} << 22;

// `measure` on the `frames` frames of `size` samples, `hop` apart, of signals
// (samples, clips): it gets (size, n, clips) and gives (rows, n, clips); the
// result is (rows, frames, clips). In blocks of frames of at most
// kBlockValues, so a long clip never has all its frames in memory at once.
af::array InFrameBlocks(const af::array& signals, dim_t frames, dim_t size, dim_t hop,
                        const std::function<af::array(const af::array&)>& measure);

// `run` on the clips 0 .. clips - 1 in groups, each given as the seq of its
// clips: as many as hold kBlockValues together when one holds `values`, one at
// least. What a batch needs beside its input and output then stays bounded.
void InClipBlocks(dim_t clips, dim_t values, const std::function<void(const af::seq&)>& run);

// Frames (size, frames, clips) added up `hop` samples apart: (size + hop
// (frames - 1), clips).
af::array OverlapAdd(const af::array& framed, dim_t hop);

// What InverseStft divides by, the squared windows added up, counts as 0 below
// this (torch.istft's bound).
inline constexpr float kSmallestEnvelope = 1e-11f;

// `rows` samples of each clip from its sample -before on, the clip mirrored at
// its own two ends, sample 0 and own[c] - 1 (own: (1, clips) s32): what a batch
// holds after a clip's own samples is never read. `edge_twice` repeats the edge
// sample, [1 0 | 0 1 2 | 2 1], as Kaldi; without it [2 1 | 0 1 2 | 1 0], as
// torch's "reflect". A clip shorter than the padding goes on mirroring back and
// forth. A clip of no samples gives zeros.
af::array MirrorOwn(const af::array& clips, const af::array& own, dim_t before, dim_t rows, bool edge_twice);

// The clips with every sample after their own (1, clips) s32 set to 0.
af::array KeepOwn(const af::array& clips, const af::array& own);

// FrameCount of each clip's own samples: (1, clips) s32 from (1, clips) s32.
af::array OwnFrames(const af::array& own, const AudioFeatureSpec& spec);

// Whether a frame is one of its clip's own: b8 (rows, frames, clips), for the
// frames from `first` on.
af::array OwnFrameMask(const af::array& own_frames, dim_t rows, dim_t frames, dim_t first = 0);

// (samples, clips) -> (n_fft, frames, clips), a frame every `hop` samples.
// Where the hop divides n_fft, a frame is n_fft / hop whole blocks of the
// signal, put one under another: plain copies, which ArrayFire's CPU backend
// makes about 15 times faster than its unwrap (a GPU takes the same time).
af::array FrameClips(const af::array& signals, dim_t frames, dim_t n_fft, dim_t hop);

}  // namespace cyxwiz::audio::detail
