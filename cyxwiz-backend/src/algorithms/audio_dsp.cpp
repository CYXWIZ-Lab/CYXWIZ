#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_matmul.h"
#include "audio_dsp_internal.h"
#include "device_random.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace cyxwiz::audio {

namespace detail {

void Refuse(const std::string& why) { throw std::invalid_argument("audio DSP: " + why); }

void RequireValid(const AudioFeatureSpec& spec) {
    const std::string error = ValidateSpec(spec);
    if (!error.empty()) Refuse(error);
}

// The map is never destroyed: at process exit ArrayFire may be gone before a
// static destructor would free its arrays.
af::array Cached(const std::string& parameters, const std::function<af::array()>& make) {
    static std::mutex* const mutex = new std::mutex;
    static auto* const tables = new std::map<std::string, af::array>;
    const std::string key = parameters + "|backend " + std::to_string(static_cast<int>(af::getActiveBackend())) +
                            " device " + std::to_string(af::getDevice());
    {
        const std::lock_guard<std::mutex> lock(*mutex);
        const auto found = tables->find(key);
        if (found != tables->end()) return found->second;
    }
    af::array made = make();
    made.eval();
    const std::lock_guard<std::mutex> lock(*mutex);
    if (tables->size() >= 64) tables->clear();  // a bound; specs rarely change within a run
    return tables->emplace(key, made).first->second;
}

std::string MelParameters(const AudioFeatureSpec& spec) {
    return std::to_string(spec.Bins()) + " " + std::to_string(spec.n_mels) + " " + std::to_string(spec.sample_rate) +
           " " + std::to_string(spec.f_min) + " " + std::to_string(spec.FMax()) + " " +
           std::to_string(static_cast<int>(spec.mel_scale)) + " " + std::to_string(static_cast<int>(spec.mel_norm));
}

af::array AsClips(const af::array& waveforms) {
    if (waveforms.isempty()) Refuse("the waveform batch is empty");
    if (!waveforms.isfloating() || waveforms.iscomplex()) Refuse("waveforms must be real floating-point samples");
    if (waveforms.numdims() > 2) Refuse("waveforms must be (samples, clips): one clip per column");
    return waveforms.type() == f32 ? waveforms : waveforms.as(f32);
}

af::array PerClip(const af::array& values, dim_t clips, const char* what, af::dtype type) {
    if (values.elements() != clips || (!values.isvector() && !values.isscalar()))
        Refuse(std::string(what) + " must hold one value per clip (" + std::to_string(clips) + "), not " +
               std::to_string(values.elements()));
    return af::moddims(values.as(type), 1, clips);
}

dim_t RunSamples(dim_t samples, dim_t clips) {
    constexpr dim_t kRunValues = dim_t{1} << 20;
    return std::max<dim_t>(1, std::min<dim_t>(samples, kRunValues / std::max<dim_t>(1, clips)));
}

af::array FrameClips(const af::array& signals, dim_t frames, dim_t n_fft, dim_t hop) {
    const dim_t count = signals.dims(1), blocks = n_fft / hop;
    if (n_fft % hop != 0 || blocks > 8)
        return af::unwrap(af::moddims(signals, signals.dims(0), 1, count), n_fft, 1, hop, 1, 0, 0, true);
    const dim_t used = frames + blocks - 1;
    const af::array cut =
        af::moddims(signals(af::seq(0, static_cast<double>(used * hop - 1)), af::span), hop, used, count);
    const auto from = [&](dim_t block) {
        return cut(af::span, af::seq(static_cast<double>(block), static_cast<double>(block + frames - 1)), af::span);
    };
    af::array framed = from(0);
    for (dim_t k = 1; k < blocks; ++k) framed = af::join(0, framed, from(k));
    return framed;
}

}  // namespace detail

using detail::AsClips;
using detail::Cached;
using detail::FrameClips;
using detail::PerClip;
using detail::Refuse;
using detail::RequireValid;
using detail::RunSamples;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxFft = 1 << 20;
constexpr int kMaxMels = 1 << 16;

// torch.linspace(start, end, steps) in float32, computed as its CPU kernel
// does: the first half from start, the second half back from end.
af::array Linspace(double start, double end, int steps) {
    if (steps == 1) return af::constant(static_cast<float>(start), 1, f32);
    const float s = static_cast<float>(start);
    const float e = static_cast<float>(end);
    const float step = (e - s) / static_cast<float>(steps - 1);
    const af::array index = af::range(af::dim4(steps), 0, f32);
    const af::array from_start = s + step * index;
    const af::array from_end = e - step * (static_cast<float>(steps - 1) - index);
    return af::select(index < static_cast<float>(steps / 2), from_start, from_end);
}

double HzToMel(double hz, MelScale scale) {
    if (scale == MelScale::Htk) return 2595.0 * std::log10(1.0 + hz / 700.0);
    const double f_sp = 200.0 / 3.0;
    double mels = hz / f_sp;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (hz >= min_log_hz) mels = min_log_mel + std::log(hz / min_log_hz) / logstep;
    return mels;
}

double MelToHz(double mels, MelScale scale) {
    if (scale == MelScale::Htk) return 700.0 * (std::pow(10.0, mels / 2595.0) - 1.0);
    const double f_sp = 200.0 / 3.0;
    const double min_log_mel = 1000.0 / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return mels >= min_log_mel ? 1000.0 * std::exp(logstep * (mels - min_log_mel)) : f_sp * mels;
}

af::array MelToHz(const af::array& mels, MelScale scale) {
    if (scale == MelScale::Htk) return 700.0f * (af::pow(10.0f, mels / 2595.0f) - 1.0f);
    const float f_sp = static_cast<float>(200.0 / 3.0);
    const float min_log_hz = 1000.0f;
    const float min_log_mel = static_cast<float>(1000.0 / (200.0 / 3.0));
    const float logstep = static_cast<float>(std::log(6.4) / 27.0);
    const af::array linear = f_sp * mels;
    return af::select(mels >= min_log_mel, min_log_hz * af::exp(logstep * (mels - min_log_mel)), linear);
}

// m log10(max(x, floor)), then (top_db > 0) at least each clip's largest
// value minus top_db.
af::array Decibels(const af::array& features, float multiplier, float floor, float top_db) {
    af::array db = multiplier * af::log10(af::max(features, static_cast<double>(floor)));
    if (top_db > 0.0f) {
        const af::array largest = af::max(af::max(db, 0), 1);  // (1, 1, clips)
        db = af::max(db, af::tile(largest - top_db, static_cast<unsigned>(db.dims(0)),
                                  static_cast<unsigned>(db.dims(1))));
    }
    return db;
}

af::array Power(const af::array& stft, float power) {
    if (power == 2.0f) {
        const af::array re = af::real(stft);
        const af::array im = af::imag(stft);
        return re * re + im * im;
    }
    const af::array magnitude = af::abs(stft);
    return power == 1.0f ? magnitude : af::pow(magnitude, power);
}

// (samples, clips) with `pad` samples more at each end.
af::array PadEnds(const af::array& clips, dim_t pad, PadMode mode) {
    const dim_t samples = clips.dims(0);
    const auto rows = [&](dim_t first, dim_t last) {
        return clips(af::seq(static_cast<double>(first), static_cast<double>(last)), af::span);
    };
    switch (mode) {
        case PadMode::Reflect:
            return af::join(0, af::flip(rows(1, pad), 0), clips, af::flip(rows(samples - 1 - pad, samples - 2), 0));
        case PadMode::Replicate: {
            const auto times = static_cast<unsigned>(pad);
            return af::join(0, af::tile(rows(0, 0), times), clips, af::tile(rows(samples - 1, samples - 1), times));
        }
        case PadMode::Constant: break;
    }
    const af::array zeros = af::constant(0.0f, pad, clips.dims(1), f32);
    return af::join(0, zeros, clips, zeros);
}

bool EnumInRange(int value, int last) { return value >= 0 && value <= last; }

}  // namespace

namespace detail {

void RequireIndexable(dim_t values, const char* what) {
    if (values > std::numeric_limits<int>::max())
        Refuse(std::string(what) + " of " + std::to_string(values) + " values is too large; at most " +
               std::to_string(std::numeric_limits<int>::max()) + " are taken at once: use fewer clips");
}

af::array WithinRow(const af::array& row, int64_t low, int64_t high) {
    const auto bound = [&](int64_t v) { return af::constant(static_cast<int>(v), row.dims(), s32); };
    return af::min(af::max(row.as(s32), bound(low)), bound(high));
}

dim_t FramesOf(const AudioFeatureSpec& spec, dim_t samples) {
    const auto frames = static_cast<dim_t>(FrameCount(spec, samples));
    if (frames < 1) {
        Refuse("a clip of " + std::to_string(samples) + " samples is too short for n_fft " + std::to_string(spec.n_fft) +
               (spec.center && spec.pad_mode == PadMode::Reflect
                    ? " with reflect padding (it needs more than n_fft / 2 samples)"
                    : (spec.center ? "" : " without center (it needs n_fft samples)")));
    }
    return frames;
}

af::array PaddedClips(const af::array& clips, const AudioFeatureSpec& spec, dim_t& frames) {
    frames = FramesOf(spec, clips.dims(0));
    return spec.center ? PadEnds(clips, spec.n_fft / 2, spec.pad_mode) : clips;
}

af::array InFrameBlocks(const af::array& signals, dim_t frames, dim_t size, dim_t hop,
                        const std::function<af::array(const af::array&)>& measure) {
    const dim_t clips = signals.dims(1);
    const dim_t at_once = std::max<dim_t>(1, kBlockValues / (size * clips));
    af::array out;
    for (dim_t first = 0; first < frames; first += at_once) {
        const dim_t n = std::min(at_once, frames - first);
        // Only the samples these frames hold: framing takes every frame that fits.
        const dim_t from = first * hop, read = (n - 1) * hop + size;
        const af::seq rows(static_cast<double>(from), static_cast<double>(from + read - 1));
        const af::array part = read == signals.dims(0) ? signals : af::array(signals(rows, af::span));
        const af::array block = measure(FrameClips(part, n, size, hop));
        if (n == frames) return block;
        block.eval();
        if (out.isempty()) out = af::array(block.dims(0), frames, clips, block.type());
        out(af::span, af::seq(static_cast<double>(first), static_cast<double>(first + n - 1)), af::span) = block;
    }
    return out;
}

void InClipBlocks(dim_t clips, dim_t values, const std::function<void(const af::seq&)>& run) {
    const dim_t at_once = std::max<dim_t>(1, kBlockValues / std::max<dim_t>(1, values));
    for (dim_t first = 0; first < clips; first += at_once)
        run(af::seq(static_cast<double>(first), static_cast<double>(std::min(first + at_once, clips) - 1)));
}

af::array MirrorOwn(const af::array& clips, const af::array& own, dim_t before, dim_t rows, bool edge_twice) {
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    RequireIndexable(clips.elements(), "a waveform batch");
    // A clip forwards and backwards, and the rows asked for, are counted in s32.
    if (2 * samples + std::max(rows, std::max<dim_t>(0, before)) > std::numeric_limits<int>::max())
        Refuse("a clip of " + std::to_string(samples) + " samples is too long to be mirrored at its ends");
    const af::array flat = af::flat(clips);
    const af::array held = WithinRow(own, 1, samples);  // a clip of none: zeros, below
    const int ahead = static_cast<int>(std::max<dim_t>(0, before));
    const dim_t run = RunSamples(rows, count);
    af::array out;
    for (dim_t first = 0; first < rows; first += run) {
        const dim_t n = std::min<dim_t>(run, rows - first);
        const af::dim4 shape(n, count);
        const auto across = [n](const af::array& row) { return af::tile(row, static_cast<unsigned>(n)); };
        const af::array length = across(held);
        // The clip forwards, then backwards, over and over. A position before
        // the clip moves up by whole periods first, so no remainder is negative.
        const af::array period = edge_twice ? 2 * length : af::max(2 * (length - 1), af::constant(1, shape, s32));
        af::array at = af::range(shape, 0, s32) + static_cast<int>(first - before);
        at = (at + period * ((period + (ahead - 1)) / period)) % period;
        at = af::select(at < length, at, (edge_twice ? 2 * length - 1 : 2 * (length - 1)) - at);
        const af::array column = af::range(shape, 1, s32) * static_cast<int>(samples);
        const af::array taken = af::moddims(af::lookup(flat, af::flat(at + column)), shape);
        const af::array block = af::select(across(own) > 0, taken, 0.0);
        if (run >= rows) return block;
        block.eval();
        if (out.isempty()) out = af::array(rows, count, f32);
        out(af::seq(static_cast<double>(first), static_cast<double>(first + n - 1)), af::span) = block;
    }
    return out;
}

af::array KeepOwn(const af::array& clips, const af::array& own) {
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    const dim_t run = RunSamples(samples, count);
    af::array out;
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t n = std::min<dim_t>(run, samples - first);
        const af::seq rows(static_cast<double>(first), static_cast<double>(first + n - 1));
        const af::array kept =
            af::range(af::dim4(n, count), 0, s32) + static_cast<int>(first) < af::tile(own, static_cast<unsigned>(n));
        const af::array part = clips(rows, af::span);
        const af::array block = af::select(kept, part, 0.0);
        if (run >= samples) return block;
        block.eval();
        if (out.isempty()) out = af::array(samples, count, f32);
        out(rows, af::span) = block;
    }
    return out;
}

af::array OwnFrames(const af::array& own, const AudioFeatureSpec& spec) {
    const int pad = spec.center ? spec.n_fft / 2 : 0;
    const int least = spec.center && spec.pad_mode == PadMode::Reflect ? pad + 1 : std::max(1, spec.n_fft - 2 * pad);
    return af::select(own >= least, 1 + (own + (2 * pad - spec.n_fft)) / spec.HopLength(),
                      af::constant(0, own.dims(), s32));
}

af::array OwnFrameMask(const af::array& own_frames, dim_t rows, dim_t frames, dim_t first) {
    const dim_t clips = own_frames.elements();
    return af::range(af::dim4(rows, frames, clips), 1, s32) + static_cast<int>(first) <
           af::tile(af::moddims(own_frames, 1, 1, clips), static_cast<unsigned>(rows), static_cast<unsigned>(frames));
}

}  // namespace detail

int AudioFeatureSpec::WinLength() const { return win_length > 0 ? win_length : n_fft; }
int AudioFeatureSpec::HopLength() const { return hop_length > 0 ? hop_length : WinLength() / 2; }
int AudioFeatureSpec::Bins() const { return n_fft / 2 + 1; }
float AudioFeatureSpec::FMax() const { return f_max > 0.0f ? f_max : static_cast<float>(sample_rate / 2); }

std::string ValidateSpec(const AudioFeatureSpec& spec) {
    if (spec.dsp_version != kDspVersion)
        return "the spec was made for audio DSP version " + std::to_string(spec.dsp_version) +
               "; this build computes version " + std::to_string(kDspVersion);
    if (spec.sample_rate < 1) return "sample_rate must be at least 1 Hz (" + std::to_string(spec.sample_rate) + ")";
    if (spec.n_fft < 2 || spec.n_fft > kMaxFft)
        return "n_fft must be 2 .. " + std::to_string(kMaxFft) + " (" + std::to_string(spec.n_fft) + ")";
    if (spec.win_length < 0 || spec.win_length > spec.n_fft)
        return "win_length (" + std::to_string(spec.win_length) + ") must not be larger than n_fft (" +
               std::to_string(spec.n_fft) + ")";
    if (spec.hop_length < 0 || spec.HopLength() < 1)
        return "hop_length must be at least 1 sample (" + std::to_string(spec.hop_length) +
               "; 0 means win_length / 2, which is 0 here)";
    if (!EnumInRange(static_cast<int>(spec.window), static_cast<int>(WindowType::Rectangular)))
        return "unknown window type " + std::to_string(static_cast<int>(spec.window));
    if (!EnumInRange(static_cast<int>(spec.pad_mode), static_cast<int>(PadMode::Replicate)))
        return "unknown pad mode " + std::to_string(static_cast<int>(spec.pad_mode));
    if (!(std::isfinite(spec.power) && spec.power > 0.0f))
        return "power must be a positive number (" + std::to_string(spec.power) + ")";
    if (spec.n_mels < 1 || spec.n_mels > kMaxMels)
        return "n_mels must be 1 .. " + std::to_string(kMaxMels) + " (" + std::to_string(spec.n_mels) + ")";
    if (!(std::isfinite(spec.f_min) && spec.f_min >= 0.0f))
        return "f_min must be 0 Hz or more (" + std::to_string(spec.f_min) + ")";
    if (!(std::isfinite(spec.f_max) && spec.f_max >= 0.0f))
        return "f_max must be 0 Hz (the Nyquist frequency) or more (" + std::to_string(spec.f_max) + ")";
    if (!(spec.FMax() > spec.f_min))
        return "f_max (" + std::to_string(spec.FMax()) + " Hz) must be above f_min (" + std::to_string(spec.f_min) +
               " Hz)";
    if (!EnumInRange(static_cast<int>(spec.mel_scale), static_cast<int>(MelScale::Slaney)))
        return "unknown mel scale " + std::to_string(static_cast<int>(spec.mel_scale));
    if (!EnumInRange(static_cast<int>(spec.mel_norm), static_cast<int>(MelNorm::Slaney)))
        return "unknown mel norm " + std::to_string(static_cast<int>(spec.mel_norm));
    if (!EnumInRange(static_cast<int>(spec.scale), static_cast<int>(FeatureScale::Decibel)))
        return "unknown feature scale " + std::to_string(static_cast<int>(spec.scale));
    if (!(std::isfinite(spec.floor) && spec.floor > 0.0f))
        return "floor must be a positive number (" + std::to_string(spec.floor) + ")";
    if (!std::isfinite(spec.top_db)) return "top_db must be a number";
    if (spec.n_mfcc < 1) return "n_mfcc must be at least 1 (" + std::to_string(spec.n_mfcc) + ")";
    return {};
}

int64_t FrameCount(const AudioFeatureSpec& spec, int64_t samples) {
    if (samples < 1 || !ValidateSpec(spec).empty()) return 0;
    const int64_t pad = spec.center ? spec.n_fft / 2 : 0;
    if (spec.center && spec.pad_mode == PadMode::Reflect && samples <= pad) return 0;
    // Subtract the net window width before adding anything to a potentially
    // near-INT64_MAX recording length. An odd centered window still uses one.
    const int64_t width = spec.n_fft - 2 * pad;
    if (samples < width) return 0;
    const int64_t hops = (samples - width) / spec.HopLength();
    if (hops == std::numeric_limits<int64_t>::max()) Refuse("frame count exceeds the index range");
    return 1 + hops;
}

af::array FftWindow(const AudioFeatureSpec& spec) {
    RequireValid(spec);
    const int n_fft = spec.n_fft;
    const int length = spec.WinLength();
    const std::string key = "window " + std::to_string(static_cast<int>(spec.window)) + " " + std::to_string(length) +
                            " in " + std::to_string(n_fft);
    return Cached(key, [&]() {
        af::array window;
        if (spec.window == WindowType::Rectangular || length == 1) {
            window = af::constant(1.0f, length, f32);  // torch's length-1 Hann / Hamming is [1] too
        } else {
            const af::array n = af::range(af::dim4(length), 0, f32);
            const af::array c = af::cos(n * static_cast<float>(2.0 * kPi / length));
            window = spec.window == WindowType::Hann ? 0.5f - 0.5f * c : 0.54f - 0.46f * c;
        }
        if (length == n_fft) return window;
        af::array padded = af::constant(0.0f, n_fft, f32);
        const int left = (n_fft - length) / 2;
        padded(af::seq(left, left + length - 1)) = window;
        return padded;
    });
}

af::array Stft(const af::array& waveforms, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    const af::array clips = AsClips(waveforms);
    const dim_t count = clips.dims(1);
    dim_t frames = 0;
    const af::array padded = detail::PaddedClips(clips, spec, frames);
    const af::array framed = FrameClips(padded, frames, spec.n_fft, spec.HopLength());
    const af::array windowed =
        framed * af::tile(FftWindow(spec), 1, static_cast<unsigned>(framed.dims(1)), static_cast<unsigned>(count));
    return DeviceRfft(windowed);
}

af::array Spectrogram(const af::array& waveforms, const AudioFeatureSpec& spec) {
    return ScaleFeatures(Power(Stft(waveforms, spec), spec.power), spec);
}

af::array MelFilterbank(const AudioFeatureSpec& spec) {
    RequireValid(spec);
    const int n_freqs = spec.Bins();
    const int n_mels = spec.n_mels;
    return Cached("mel " + detail::MelParameters(spec), [&]() {
        // torchaudio.functional.melscale_fbanks, step for step in float32.
        const af::array all_freqs = Linspace(0.0, static_cast<double>(spec.sample_rate / 2), n_freqs);
        const af::array m_pts = Linspace(HzToMel(spec.f_min, spec.mel_scale), HzToMel(spec.FMax(), spec.mel_scale),
                                         n_mels + 2);
        const af::array f_pts = MelToHz(m_pts, spec.mel_scale);
        const af::array f_diff = f_pts(af::seq(1, n_mels + 1)) - f_pts(af::seq(0, n_mels));

        const unsigned rows = static_cast<unsigned>(n_freqs);
        const af::array freqs = af::tile(all_freqs, 1, static_cast<unsigned>(n_mels));
        const auto row = [&](const af::array& column) { return af::tile(af::transpose(column), rows, 1); };
        const af::array left = row(f_pts(af::seq(0, n_mels - 1)));
        const af::array right = row(f_pts(af::seq(2, n_mels + 1)));
        const af::array down = (freqs - left) / row(f_diff(af::seq(0, n_mels - 1)));
        const af::array up = (right - freqs) / row(f_diff(af::seq(1, n_mels)));
        af::array fb = af::max(af::min(down, up), 0.0);
        if (spec.mel_norm == MelNorm::Slaney) fb = fb * (2.0f / (right - left));
        return fb;
    });
}

int EmptyMelBands(const AudioFeatureSpec& spec) {
    if (!ValidateSpec(spec).empty()) return 0;
    const double low = HzToMel(spec.f_min, spec.mel_scale);
    const double step = (HzToMel(spec.FMax(), spec.mel_scale) - low) / (spec.n_mels + 1);
    const double bin_hz = static_cast<double>(spec.sample_rate / 2) / (spec.Bins() - 1);
    int empty = 0;
    for (int band = 0; band < spec.n_mels; ++band) {
        // The triangle's two ends; the filter is above 0 between them.
        const double left = MelToHz(low + band * step, spec.mel_scale);
        const double right = MelToHz(low + (band + 2) * step, spec.mel_scale);
        const double next = std::floor(left / bin_hz) + 1.0;  // the first bin above `left`
        if (next * bin_hz >= right || next > spec.Bins() - 1) ++empty;
    }
    return empty;
}

af::array MelScaleSpectrogram(const af::array& spectrogram, const AudioFeatureSpec& spec) {
    const af::array fb = MelFilterbank(spec);
    if (spectrogram.iscomplex() || !spectrogram.isfloating()) Refuse("the spectrogram must be real (power or magnitude)");
    if (spectrogram.dims(0) != fb.dims(0) || spectrogram.numdims() > 3)
        Refuse("the spectrogram has " + std::to_string(spectrogram.dims(0)) + " bins; n_fft " +
               std::to_string(spec.n_fft) + " gives " + std::to_string(fb.dims(0)));
    const dim_t frames = spectrogram.dims(1);
    const dim_t clips = spectrogram.dims(2);
    const af::array flat = af::moddims(spectrogram.as(f32), fb.dims(0), frames * clips);
    return af::moddims(DeviceMatMulTN(fb, flat), spec.n_mels, frames, clips);
}

af::array MelSpectrogram(const af::array& waveforms, const AudioFeatureSpec& spec) {
    return ScaleFeatures(MelScaleSpectrogram(Power(Stft(waveforms, spec), spec.power), spec), spec);
}

af::array ScaleFeatures(const af::array& features, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    switch (spec.scale) {
        case FeatureScale::Linear:
            return features;
        case FeatureScale::Log:
            return af::log(af::max(features, static_cast<double>(spec.floor)));
        case FeatureScale::Decibel:
            if (spec.power != 1.0f && spec.power != 2.0f)
                Refuse("decibels need power 2 (10 log10) or power 1 (20 log10), not " + std::to_string(spec.power));
            return Decibels(features, spec.power == 2.0f ? 10.0f : 20.0f, spec.floor, spec.top_db);
    }
    Refuse("unknown feature scale");
    return features;
}

af::array DctMatrix(int n_mfcc, int n_mels) {
    if (n_mels < 1 || n_mels > kMaxMels) Refuse("n_mels must be 1 .. " + std::to_string(kMaxMels));
    if (n_mfcc < 1 || n_mfcc > n_mels)
        Refuse("n_mfcc (" + std::to_string(n_mfcc) + ") must be 1 .. n_mels (" + std::to_string(n_mels) + ")");
    return Cached("dct " + std::to_string(n_mfcc) + " " + std::to_string(n_mels), [&]() {
        // create_dct: cos(pi / n_mels (n + 0.5) k), row 0 times 1 / sqrt(2),
        // everything times sqrt(2 / n_mels); transposed to (n_mels, n_mfcc).
        const af::array n = af::tile(af::range(af::dim4(n_mels), 0, f32), 1, static_cast<unsigned>(n_mfcc));
        const af::array k =
            af::tile(af::transpose(af::range(af::dim4(n_mfcc), 0, f32)), static_cast<unsigned>(n_mels), 1);
        af::array dct = af::cos(static_cast<float>(kPi / n_mels) * (n + 0.5f) * k);
        dct(af::span, 0) = dct(af::span, 0) * static_cast<float>(1.0 / std::sqrt(2.0));
        return dct * static_cast<float>(std::sqrt(2.0 / n_mels));
    });
}

af::array MfccFromMel(const af::array& scaled_mel, int n_mfcc) {
    if (scaled_mel.iscomplex() || !scaled_mel.isfloating() || scaled_mel.numdims() > 3)
        Refuse("the mel energies must be real (n_mels, frames, clips)");
    const int n_mels = static_cast<int>(scaled_mel.dims(0));
    const af::array dct = DctMatrix(n_mfcc, n_mels);
    const dim_t frames = scaled_mel.dims(1);
    const dim_t clips = scaled_mel.dims(2);
    const af::array flat = af::moddims(scaled_mel.as(f32), n_mels, frames * clips);
    return af::moddims(DeviceMatMulTN(dct, flat), n_mfcc, frames, clips);
}

af::array Mfcc(const af::array& waveforms, const AudioFeatureSpec& spec) {
    RequireValid(spec);
    if (spec.scale == FeatureScale::Linear) Refuse("MFCC takes the log or the dB of the mel energies (scale Log or Decibel)");
    if (spec.n_mfcc > spec.n_mels)
        Refuse("n_mfcc (" + std::to_string(spec.n_mfcc) + ") must not be more than n_mels (" +
               std::to_string(spec.n_mels) + ")");
    const af::array mel = MelScaleSpectrogram(Power(Stft(waveforms, spec), spec.power), spec);
    const af::array scaled = spec.scale == FeatureScale::Decibel ? Decibels(mel, 10.0f, spec.floor, spec.top_db)
                                                                 : af::log(af::max(mel, static_cast<double>(spec.floor)));
    return MfccFromMel(scaled, spec.n_mfcc);
}

// ---- Training augmentation ----

namespace {

constexpr uint64_t kHashAdd = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kHashMulA = 0xBF58476D1CE4E5B9ull;
constexpr uint64_t kHashMulB = 0x94D049BB133111EBull;

// CounterHash on u64 arrays. Every constant is an explicit u64 array, so no
// operand becomes a narrower type; u64 multiplication wraps on every backend.
af::array HashArray(af::array z) {
    const af::dim4 dims = z.dims();
    const auto c = [&dims](uint64_t v) { return af::constant(static_cast<unsigned long long>(v), dims, u64); };
    z = z + c(kHashAdd);
    z = (z ^ (z >> c(30))) * c(kHashMulA);
    z = (z ^ (z >> c(27))) * c(kHashMulB);
    return z ^ (z >> c(31));
}

// CounterUniform on u64 arrays: float32, bit for bit the host's.
af::array UniformArray(const af::array& keys, const af::array& indices) {
    const af::dim4 dims = keys.dims();
    const af::array h = HashArray(keys ^ HashArray(indices));
    const af::array odd = (h >> af::constant(41ull, dims, u64)) * af::constant(2ull, dims, u64) +
                          af::constant(1ull, dims, u64);  // below 2^24: exact in float32
    return odd.as(f32) * static_cast<float>(1.0 / 16777216.0);
}

// The noise and the energies are made in runs of samples (RunSamples): their
// temporaries (the hash's u64 arrays: 8 bytes a value; a reduction's evaluated
// input) stay that size whatever the batch.

// The energy of each clip's first lengths[c] samples (1, clips), summed run
// by run.
af::array OwnEnergy(const af::array& clips, const af::array& length_row) {
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    const dim_t run = RunSamples(samples, count);
    af::array energy = af::constant(0.0f, af::dim4(1, count), f32);
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t n = std::min<dim_t>(run, samples - first);
        const af::array part = clips(af::seq(static_cast<double>(first), static_cast<double>(first + n - 1)), af::span);
        const af::array position = af::range(af::dim4(n, count), 0, s32) + static_cast<int>(first);
        const af::array kept = (position < af::tile(length_row, static_cast<unsigned>(n))).as(f32);
        energy += af::sum(part * part * kept, 0);
        energy.eval();
    }
    return energy;
}

}  // namespace

uint64_t CounterHash(uint64_t z) {
    z += kHashAdd;
    z = (z ^ (z >> 30)) * kHashMulA;
    z = (z ^ (z >> 27)) * kHashMulB;
    return z ^ (z >> 31);
}

float CounterUniform(uint64_t key, uint64_t index) {
    const uint64_t h = CounterHash(key ^ CounterHash(index));
    return static_cast<float>(2 * (h >> 41) + 1) * static_cast<float>(1.0 / 16777216.0);
}

af::array CounterUniforms(const af::array& keys, const af::array& indices) {
    if (keys.type() != u64 || indices.type() != u64) Refuse("counter keys and indices must be u64");
    if (keys.elements() == 1) return UniformArray(af::tile(keys, indices.dims()), indices);
    if (keys.dims() != indices.dims()) Refuse("counter keys must be one value or the indices' shape");
    return UniformArray(keys, indices);
}

af::array CounterNormal(int64_t samples, const af::array& keys) {
    if (samples < 1) Refuse("noise needs at least one sample per clip");
    if (keys.isempty() || (!keys.isvector() && !keys.isscalar())) Refuse("noise needs one key per clip");
    if (keys.type() != u64) Refuse("the noise keys must be u64");
    const auto clips = static_cast<dim_t>(keys.elements());
    const af::array row = af::moddims(keys, 1, clips);
    // In runs (RunSamples): the noise itself (4 bytes a value) is the only
    // array of the batch's size.
    const dim_t run = RunSamples(static_cast<dim_t>(samples), clips);
    af::array noise;  // made when there is more than one run
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t count = std::min<dim_t>(run, static_cast<dim_t>(samples) - first);
        const af::dim4 shape(count, clips);
        const af::array key = af::tile(row, static_cast<unsigned>(count));
        const af::array twice = (af::range(shape, 0, u64) + af::constant(static_cast<unsigned long long>(first), shape, u64)) *
                                af::constant(2ull, shape, u64);
        af::array block =
            NormalFromUniforms(UniformArray(key, twice), UniformArray(key, twice + af::constant(1ull, shape, u64)));
        block.eval();
        if (run >= samples) return block;
        if (noise.isempty()) noise = af::array(static_cast<dim_t>(samples), clips, f32);
        noise(af::seq(static_cast<double>(first), static_cast<double>(first + count - 1)), af::span) = block;
    }
    return noise;
}

af::array Gain(const af::array& waveforms, const af::array& gain_db) {
    const af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0);
    const af::array db = PerClip(gain_db, clips.dims(1), "gain_db");
    const af::array factor = af::tile(af::pow(10.0f, db / 20.0f), static_cast<unsigned>(samples));
    return af::select(af::tile(db == 0.0f, static_cast<unsigned>(samples)), clips, clips * factor);
}

af::array AddNoise(const af::array& waveforms, const af::array& noise, const af::array& snr_db,
                   const af::array& lengths) {
    const af::array clips = AsClips(waveforms);
    const af::array added = AsClips(noise);
    if (added.dims() != clips.dims()) Refuse("the noise must have the waveforms' shape (samples, clips)");
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    const af::array snr = PerClip(snr_db, count, "snr_db");
    // Each clip's own samples: torchaudio's mask from `lengths`.
    const af::array length_row = PerClip(lengths, count, "lengths", s32);
    const af::array signal_energy = OwnEnergy(clips, length_row);
    const af::array noise_energy = OwnEnergy(added, length_row);
    // 10^((10 log10(Es / En) - snr) / 20) = sqrt(Es / En) 10^(-snr / 20).
    const af::array scale = af::sqrt(signal_energy / noise_energy) * af::pow(10.0f, -snr / 20.0f);
    const af::array applies = signal_energy > 0.0f && noise_energy > 0.0f && !af::isInf(snr) && scale > 0.0f;
    // Added run by run into the result (each value alone, so the same bits
    // as in one run): the positions, the mask and the sum are the run's size.
    const dim_t run = RunSamples(samples, count);
    af::array out;
    for (dim_t first = 0; first < samples; first += run) {
        const dim_t n = std::min<dim_t>(run, samples - first);
        const af::seq rows(static_cast<double>(first), static_cast<double>(first + n - 1));
        const auto across = [n](const af::array& row) { return af::tile(row, static_cast<unsigned>(n)); };
        const af::array part = clips(rows, af::span);
        const af::array own = af::range(af::dim4(n, count), 0, s32) + static_cast<int>(first) < across(length_row);
        af::array block = af::select(own && across(applies), part + across(scale) * added(rows, af::span), part);
        if (run >= samples) return block;
        if (out.isempty()) out = af::array(samples, count, f32);
        block.eval();
        out(rows, af::span) = block;
    }
    return out;
}

namespace {

// ComputeDeltas over each clip's first own[c] frames; `own` (1, clips) s32,
// already 0 .. frames.
af::array DeltasOver(const af::array& features, const af::array& own, int win_length) {
    if (win_length < 3)
        Refuse("the delta window must be 3 frames or more, not " + std::to_string(win_length));
    const dim_t bins = features.dims(0), frames = features.dims(1), clips = features.dims(2);
    const int n = (win_length - 1) / 2;
    // twice the sum of k^2, k = 1 .. n: exact in float32 for every window an int holds
    const double denominator = static_cast<double>(n) * (n + 1) * (2.0 * n + 1) / 3.0;
    const af::dim4 grid(frames, clips);
    const af::array at = af::range(grid, 0, s32);
    // The clip's last own frame, 0 for a clip of none. Bounds are af::clamp with
    // double bounds: af::max(array, int) / af::min(array, int) are reductions
    // along that dimension, not element-wise bounds.
    const af::array last =
        af::tile(af::clamp(own - 1, 0.0, static_cast<double>(frames - 1)).as(s32), static_cast<unsigned>(frames));  // (frames, clips)
    const af::array first = af::constant(0, grid, s32);
    const af::array column = af::range(grid, 1, s32) * static_cast<int>(frames);
    // (bins, frames x clips): one column per frame of every clip, read along
    // dimension 1 by af::lookup (not by an indexed array: ArrayFire 3.10.0
    // misreads those on OpenCL).
    const af::array columns = af::moddims(features.as(f32), bins, frames * clips);
    af::array sum = af::constant(0.0f, bins, frames * clips, f32);
    for (int k = 1; k <= n; ++k) {
        // The frames k after and k before, held inside the clip's own frames
        // (replicate padding at its own ends; past them nothing is read).
        const af::array later = af::min(at + k, last) + column;
        const af::array earlier = af::max(af::min(at - k, last), first) + column;
        sum += static_cast<float>(k) *
               (af::lookup(columns, af::flat(later), 1) - af::lookup(columns, af::flat(earlier), 1));
        sum.eval();
    }
    const af::array deltas = af::moddims(sum, bins, frames, clips) / static_cast<float>(denominator);
    const af::array own_frame =
        af::range(af::dim4(bins, frames, clips), 1, s32) <
        af::tile(af::moddims(own, 1, 1, clips), static_cast<unsigned>(bins), static_cast<unsigned>(frames));
    af::array out = af::select(own_frame, deltas, 0.0);
    out.eval();
    return out;
}

void RequireFeatures(const af::array& features) {
    if (features.isempty()) Refuse("the features for deltas are empty");
    if (!features.isfloating() || features.iscomplex()) Refuse("deltas need real floating-point features");
    if (features.dims(3) != 1) Refuse("the features must be (bins, frames, clips)");
}

}  // namespace

af::array ComputeDeltas(const af::array& features, int win_length) {
    RequireFeatures(features);
    return DeltasOver(features, af::constant(static_cast<int>(features.dims(1)), 1, features.dims(2), s32), win_length);
}

af::array ComputeDeltas(const af::array& features, const af::array& lengths, int win_length) {
    RequireFeatures(features);
    const dim_t clips = features.dims(2);
    if (lengths.elements() != clips || lengths.iscomplex())
        Refuse("deltas need one length for each of the " + std::to_string(clips) + " clips");
    const af::array own =
        af::clamp(af::moddims(lengths, 1, clips).as(s32), 0.0, static_cast<double>(features.dims(1))).as(s32);
    return DeltasOver(features, own, win_length);
}

MaskSpan MaskSpanOf(float u_width, float u_start, int mask_param, int64_t size) {
    // float32 throughout, as torch.rand's values are.
    const float width = u_width * static_cast<float>(mask_param);
    const float low = u_start * (static_cast<float>(size) - width);
    MaskSpan span;
    span.first = static_cast<int64_t>(low);  // .long() truncates toward 0
    span.end = span.first + static_cast<int64_t>(width);
    return span;
}

af::array MaskAlongAxis(const af::array& features, const af::array& firsts, const af::array& ends, int axis,
                        float value) {
    if (features.isempty()) Refuse("the features to mask are empty");
    if (!features.isfloating() || features.iscomplex()) Refuse("the features to mask must be real floating-point values");
    if (axis != 0 && axis != 1) Refuse("masks run along the bins (axis 0) or the frames (axis 1)");
    const dim_t bins = features.dims(0), frames = features.dims(1), clips = features.dims(2);
    if (features.dims(3) != 1) Refuse("the features must be (bins, frames, clips)");
    if (firsts.dims() != ends.dims() || firsts.dims(1) != clips || firsts.numdims() > 2)
        Refuse("the masks' firsts and ends must both be (masks, clips) with " + std::to_string(clips) + " clips");
    if (firsts.isempty()) return features;
    const af::dim4 shape(bins, frames, clips);
    const af::array position = af::range(shape, axis, s32);
    const af::array first = firsts.as(s32), end = ends.as(s32);
    const auto across = [&](const af::array& row) {  // (1, clips) -> (bins, frames, clips)
        return af::tile(af::moddims(row, 1, 1, clips), static_cast<unsigned>(bins), static_cast<unsigned>(frames));
    };
    af::array masked = af::constant(0, shape, b8);
    for (int m = 0; m < static_cast<int>(firsts.dims(0)); ++m)
        masked = masked || (position >= across(first.row(m)) && position < across(end.row(m)));
    return af::select(masked, static_cast<double>(value), features);
}

}  // namespace cyxwiz::audio
