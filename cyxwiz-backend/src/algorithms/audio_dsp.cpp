#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_matmul.h"

#include <arrayfire.h>

#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace cyxwiz::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxFft = 1 << 20;
constexpr int kMaxMels = 1 << 16;

void Refuse(const std::string& why) { throw std::invalid_argument("audio DSP: " + why); }

void RequireValid(const AudioFeatureSpec& spec) {
    const std::string error = ValidateSpec(spec);
    if (!error.empty()) Refuse(error);
}

// Tables (windows, filterbanks, DCT matrices) made once per parameters and
// device, then shared. The map is never destroyed: at process exit ArrayFire
// may be gone before a static destructor would free its arrays.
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

// float32 (samples, clips); a vector is one clip.
af::array AsClips(const af::array& waveforms) {
    if (waveforms.isempty()) Refuse("the waveform batch is empty");
    if (!waveforms.isfloating() || waveforms.iscomplex()) Refuse("waveforms must be real floating-point samples");
    if (waveforms.numdims() > 2) Refuse("waveforms must be (samples, clips): one clip per column");
    return waveforms.type() == f32 ? waveforms : waveforms.as(f32);
}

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

// (samples, clips) -> (n_fft, frames, clips), a frame every `hop` samples.
// Where the hop divides n_fft, a frame is n_fft / hop whole blocks of the
// signal, put one under another: plain copies, which ArrayFire's CPU backend
// makes about 15 times faster than its unwrap (a GPU takes the same time).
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

bool EnumInRange(int value, int last) { return value >= 0 && value <= last; }

}  // namespace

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
    const int64_t padded = samples + 2 * pad;
    if (padded < spec.n_fft) return 0;
    return 1 + (padded - spec.n_fft) / spec.HopLength();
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
    const dim_t samples = clips.dims(0);
    const dim_t count = clips.dims(1);
    const int64_t frames = FrameCount(spec, samples);
    if (frames < 1) {
        Refuse("a clip of " + std::to_string(samples) + " samples is too short for n_fft " + std::to_string(spec.n_fft) +
               (spec.center && spec.pad_mode == PadMode::Reflect
                    ? " with reflect padding (it needs more than n_fft / 2 samples)"
                    : (spec.center ? "" : " without center (it needs n_fft samples)")));
    }

    const af::array padded = spec.center ? PadEnds(clips, spec.n_fft / 2, spec.pad_mode) : clips;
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
    const std::string key = "mel " + std::to_string(n_freqs) + " " + std::to_string(n_mels) + " " +
                            std::to_string(spec.sample_rate) + " " + std::to_string(spec.f_min) + " " +
                            std::to_string(spec.FMax()) + " " + std::to_string(static_cast<int>(spec.mel_scale)) +
                            " " + std::to_string(static_cast<int>(spec.mel_norm));
    return Cached(key, [&]() {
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

}  // namespace cyxwiz::audio
