#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_processing.h"
#include "cyxwiz/audio_dsp.h"
#include "arrayfire_host_materialization.h"
#include "cyxwiz/portable_random.h"
#include <arrayfire.h>
#include <cmath>
#include <algorithm>
#include <cctype>
#include <numeric>
#include <random>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>

#ifdef CYXWIZ_HAS_SNDFILE
#include <sndfile.h>
#endif

#ifdef CYXWIZ_HAS_FFTW
#include <fftw3.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace cyxwiz {

namespace dsp = audio;

// ============================================================================
// Audio Loading via libsndfile
// ============================================================================

namespace {

std::string Utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

#ifdef CYXWIZ_HAS_SNDFILE
struct SndfileCloser {
    void operator()(SNDFILE* file) const { sf_close(file); }
};
using Sndfile = std::unique_ptr<SNDFILE, SndfileCloser>;

// libsndfile's error for `file` (nullptr: the last open), without the line break
// system errors end with.
std::string SndfileError(SNDFILE* file) {
    std::string text = sf_strerror(file);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
    return text;
}

Sndfile OpenForReading(const std::filesystem::path& path, SF_INFO& info) {
    info = SF_INFO{};
#ifdef _WIN32
    return Sndfile(sf_wchar_open(path.c_str(), SFM_READ, &info));
#else
    return Sndfile(sf_open(path.c_str(), SFM_READ, &info));
#endif
}
// Decodes up to `wanted` frames from where the file is, a block at a time, and
// hands each frame's channel average to `take`. Returns the frames decoded.
template <typename Take>
int64_t DecodeMono(SNDFILE* file, const SF_INFO& info, int64_t wanted, const Take& take) {
    const auto channels = static_cast<size_t>(info.channels);
    const size_t block_frames = std::max<size_t>(1, 65536 / channels);
    std::vector<float> block(block_frames * channels);
    int64_t decoded = 0;
    while (decoded < wanted) {
        const sf_count_t got = sf_readf_float(
            file, block.data(), static_cast<sf_count_t>(std::min<int64_t>(static_cast<int64_t>(block_frames), wanted - decoded)));
        if (got <= 0) break;
        for (size_t frame = 0; frame < static_cast<size_t>(got); ++frame) {
            float sum = 0.0f;
            for (size_t c = 0; c < channels; ++c) sum += block[frame * channels + c];
            take(channels == 1 ? sum : sum / static_cast<float>(channels));
        }
        decoded += got;
    }
    return decoded;
}
#endif  // CYXWIZ_HAS_SNDFILE

}  // namespace

AudioFileFacts AudioProcessing::CheckAudio(const std::filesystem::path& filepath) {
    AudioFileFacts facts;
#ifdef CYXWIZ_HAS_SNDFILE
    std::error_code size_error;
    if (std::filesystem::file_size(filepath, size_error) == 0 && !size_error) {
        facts.error_message = "the file is empty (0 bytes)";
        return facts;
    }
    SF_INFO info;
    const Sndfile file = OpenForReading(filepath, info);
    if (!file) {
        facts.error_message = std::string("the file cannot be opened as audio (") + sf_strerror(nullptr) + ")";
        return facts;
    }
    facts.sample_rate = info.samplerate;
    facts.channels = info.channels;
    double squares = 0.0;
    facts.frames = DecodeMono(file.get(), info, std::numeric_limits<int64_t>::max(),
                              [&](float v) { squares += static_cast<double>(v) * v; });
    if (facts.frames > 0) facts.rms = std::sqrt(squares / static_cast<double>(facts.frames));
    // libsndfile gives SF_COUNT_MAX for a stream that does not say its length.
    const bool states_length = info.frames != SF_COUNT_MAX && (info.format & SF_FORMAT_TYPEMASK) != SF_FORMAT_MPEG;
    if (sf_error(file.get()) != SF_ERR_NO_ERROR)
        facts.error_message = "decoding stopped after " + std::to_string(facts.frames) + " frames (" + sf_strerror(file.get()) + ")";
    else if (facts.frames == 0)
        facts.error_message = "the file holds no audio";
    else if (states_length && info.frames != facts.frames)
        facts.error_message = "its header says " + std::to_string(info.frames) + " frames, it holds " + std::to_string(facts.frames);
    else if (!std::isfinite(facts.rms))
        facts.error_message = "it holds samples that are not finite numbers";
    if (!std::isfinite(facts.rms)) facts.rms = 0.0;
    facts.valid = facts.error_message.empty();
#else
    (void)filepath;
    facts.error_message = "reading audio files requires libsndfile (not available in this build)";
#endif  // CYXWIZ_HAS_SNDFILE
    return facts;
}

AudioData AudioProcessing::ReadAudio(const std::filesystem::path& filepath, int64_t first_frame,
                                     int64_t samples, int sample_rate) {
    AudioData result;
    result.filepath = Utf8(filepath);
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info;
    const Sndfile file = OpenForReading(filepath, info);
    if (!file) {
        result.error_message = "Cannot open audio file: " + result.filepath + " (" + SndfileError(nullptr) + ")";
        return result;
    }
    if (first_frame < 0 || (first_frame > 0 && sf_seek(file.get(), first_frame, SEEK_SET) != first_frame)) {
        result.error_message = "Cannot read " + result.filepath + " from frame " + std::to_string(first_frame) +
                               " (its header says " + std::to_string(info.frames) + " frames)";
        return result;
    }
    const int64_t wanted = samples < 1 ? std::numeric_limits<int64_t>::max()
                                       : dsp::ResampleInputLength(samples, info.samplerate,
                                                                  sample_rate > 0 ? sample_rate : info.samplerate);

    // The samples kept grow with the frames the file gives.
    if (samples > 0) result.samples.reserve(static_cast<size_t>(std::clamp<int64_t>(info.frames, 0, wanted)));
    DecodeMono(file.get(), info, wanted, [&](float v) { result.samples.push_back(v); });
    if (sf_error(file.get()) != SF_ERR_NO_ERROR) {
        result.error_message = "Decoding " + result.filepath + " stopped after " +
                               std::to_string(result.samples.size()) + " frames (" + SndfileError(file.get()) + ")";
        result.samples.clear();
        return result;
    }
    if (result.samples.empty()) {
        result.error_message = "No audio in " + result.filepath +
                               (first_frame > 0 ? " from frame " + std::to_string(first_frame) : std::string());
        return result;
    }

    result.sample_rate = info.samplerate;
    result.original_sample_rate = info.samplerate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / static_cast<float>(result.sample_rate);
    result.valid = true;
#else
    result.error_message = "Reading audio files requires libsndfile (not available in this build)";
    (void)first_frame;
    (void)samples;
    (void)sample_rate;
#endif  // CYXWIZ_HAS_SNDFILE
    return result;
}

AudioData AudioProcessing::LoadAudio(const std::filesystem::path& filepath, int target_sr) {
    AudioData audio = ReadAudio(filepath);
    return audio.valid && target_sr > 0 ? Resample(audio, target_sr) : audio;
}

// ============================================================================
// Window Functions
// ============================================================================

std::vector<float> AudioProcessing::HannWindow(int size) {
    std::vector<float> w(size);
    for (int i = 0; i < size; i++) {
        w[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / (size - 1)));
    }
    return w;
}

std::vector<float> AudioProcessing::HammingWindow(int size) {
    std::vector<float> w(size);
    for (int i = 0; i < size; i++) {
        w[i] = 0.54f - 0.46f * std::cos(2.0f * static_cast<float>(M_PI) * i / (size - 1));
    }
    return w;
}

// ============================================================================
// Spectrogram via FFTW3
// ============================================================================

#ifdef CYXWIZ_HAS_FFTW
namespace {
// FFTW's planner is not thread-safe; only fftw_execute is (FFTW manual,
// "Thread safety"). Audio workers compute features in parallel, so making
// and destroying plans share this lock (TOFIX223 0.13, audit AUD-03).
std::mutex& FftwPlannerMutex() {
    static std::mutex mutex;
    return mutex;
}
}  // namespace
#endif

AudioFeatures AudioProcessing::ComputeSpectrogram(const AudioData& audio,
                                                   const SpectrogramConfig& config) {
    AudioFeatures result;

    if (!audio.valid || audio.samples.empty()) {
        result.error_message = "Invalid audio data";
        return result;
    }

    int n_fft = config.n_fft;
    int hop = config.hop_length > 0 ? config.hop_length : n_fft / 2;
    int win_len = config.win_length > 0 ? config.win_length : n_fft;
    // The window is copied into an n_fft buffer, so it cannot be longer
    // (torch.stft refuses win_length > n_fft the same way).
    if (n_fft < 2 || hop <= 0) {
        result.error_message = "n_fft must be at least 2 and hop_length at least 1 (n_fft " + std::to_string(n_fft) +
                               ", hop_length " + std::to_string(hop) + ")";
        return result;
    }
    if (win_len > n_fft) {
        result.error_message = "win_length (" + std::to_string(win_len) + ") must not be larger than n_fft (" +
                               std::to_string(n_fft) + ")";
        return result;
    }

    // Create window
    std::vector<float> window;
    if (config.window_type == 1) {
        window = HammingWindow(win_len);
    } else {
        window = HannWindow(win_len);
    }

    // Pad signal if center=true
    std::vector<float> padded;
    if (config.center) {
        int pad = n_fft / 2;
        padded.resize(audio.num_samples + 2 * pad, 0.0f);
        std::copy(audio.samples.begin(), audio.samples.end(), padded.begin() + pad);
    } else {
        padded = audio.samples;
    }

    if (padded.size() < static_cast<size_t>(win_len)) {
        result.error_message = "Audio too short for given FFT parameters";
        return result;
    }
    int n_frames = static_cast<int>((padded.size() - win_len) / hop) + 1;
    if (n_frames <= 0) {
        result.error_message = "Audio too short for given FFT parameters";
        return result;
    }

    int freq_bins = n_fft / 2 + 1;
    result.rows = freq_bins;
    result.cols = n_frames;
    result.data.resize(static_cast<size_t>(freq_bins) * static_cast<size_t>(n_frames));

#ifdef CYXWIZ_HAS_FFTW
    {
        // Buffers and plan made, and later destroyed, under the planner lock;
        // only fftw_execute runs unlocked.
        double* fft_in = nullptr;
        fftw_complex* fft_out = nullptr;
        fftw_plan plan = nullptr;
        {
            const std::lock_guard<std::mutex> planner(FftwPlannerMutex());
            fft_in = fftw_alloc_real(n_fft);
            fft_out = fftw_alloc_complex(freq_bins);
            if (fft_in && fft_out) plan = fftw_plan_dft_r2c_1d(n_fft, fft_in, fft_out, FFTW_ESTIMATE);
        }
        auto cleanup = [&]() {
            const std::lock_guard<std::mutex> planner(FftwPlannerMutex());
            if (plan) fftw_destroy_plan(plan);
            if (fft_in) fftw_free(fft_in);
            if (fft_out) fftw_free(fft_out);
        };
        if (!plan) {
            const bool allocated = fft_in && fft_out;
            cleanup();
            result.error_message = allocated ? "FFTW could not plan an FFT of size " + std::to_string(n_fft)
                                             : "FFTW allocation failed";
            return result;
        }

        for (int frame = 0; frame < n_frames; frame++) {
            // Zero-fill and apply window
            std::memset(fft_in, 0, n_fft * sizeof(double));
            int start = frame * hop;
            for (int i = 0; i < win_len && (start + i) < static_cast<int>(padded.size()); i++) {
                fft_in[i] = static_cast<double>(padded[start + i] * window[i]);
            }

            // Execute FFT
            fftw_execute(plan);

            // Compute magnitude spectrum
            for (int f = 0; f < freq_bins; f++) {
                double re = fft_out[f][0];
                double im = fft_out[f][1];
                result.data[static_cast<size_t>(f) * n_frames + frame] = static_cast<float>(std::sqrt(re * re + im * im));
            }
        }

        cleanup();
        result.valid = true;
    }
#else
    result.error_message = "Spectrogram computation requires FFTW3 (not available in this build)";
#endif // CYXWIZ_HAS_FFTW

    return result;
}

// ============================================================================
// Mel Spectrogram and MFCC: the DSP core's filterbank and DCT on the device
// ============================================================================

namespace {

// The wrapper keeps its meanings (the FFTW magnitude spectrogram above, ln
// with a 1e-10 floor) and takes the core's torchaudio filterbank (HTK, no
// norm) and DCT (type 2, ortho), on the device the calling thread is on.
dsp::AudioFeatureSpec WrapperMelSpec(const MelConfig& config, int sample_rate) {
    dsp::AudioFeatureSpec spec;
    spec.sample_rate = sample_rate;
    spec.n_fft = config.n_fft;
    spec.n_mels = config.n_mels;
    spec.f_min = config.fmin;
    spec.f_max = config.fmax;
    spec.power = 1.0f;
    spec.scale = dsp::FeatureScale::Log;
    spec.floor = 1e-10f;
    return spec;
}

// A host [rows, cols] row-major map as a device (rows, cols) array, and back.
af::array ToDevice(const AudioFeatures& map) {
    return af::transpose(af::array(map.cols, map.rows, map.data.data()));
}

AudioFeatures ToHost(const af::array& map) {
    AudioFeatures out;
    out.rows = static_cast<int>(map.dims(0));
    out.cols = static_cast<int>(map.dims(1));
    out.data.resize(static_cast<size_t>(map.elements()));
    af::array row_major = af::transpose(map);
    row_major.eval();
    MaterializeArrayFireToHost(row_major, out.data.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "AudioProcessing features", "row_major_rows_by_frames");
    out.valid = true;
    return out;
}

// ln of the mel energies of the wrapper's spectrogram: (n_mels, frames).
af::array LogMel(const AudioFeatures& spectrogram, const MelConfig& config, int sample_rate) {
    const dsp::AudioFeatureSpec spec = WrapperMelSpec(config, sample_rate);
    return dsp::ScaleFeatures(dsp::MelScaleSpectrogram(ToDevice(spectrogram), spec), spec);
}

}  // namespace

AudioFeatures AudioProcessing::ComputeMelSpectrogram(const AudioData& audio,
                                                      const MelConfig& config) {
    AudioFeatures spec = ComputeSpectrogram(audio, config);
    if (!spec.valid) return spec;
    AudioFeatures result;
    try {
        return ToHost(LogMel(spec, config, audio.sample_rate));
    } catch (const std::invalid_argument& e) {
        result.error_message = e.what();
    } catch (const af::exception& e) {
        result.error_message = std::string("Mel spectrogram failed on the ArrayFire device: ") + e.what();
    }
    return result;
}

AudioFeatures AudioProcessing::ComputeMFCC(const AudioData& audio, const MFCCConfig& config) {
    AudioFeatures spec = ComputeSpectrogram(audio, config);
    if (!spec.valid) return spec;
    AudioFeatures result;
    try {
        return ToHost(dsp::MfccFromMel(LogMel(spec, config, audio.sample_rate), config.n_mfcc));
    } catch (const std::invalid_argument& e) {
        result.error_message = e.what();
    } catch (const af::exception& e) {
        result.error_message = std::string("MFCC failed on the ArrayFire device: ") + e.what();
    }
    return result;
}

// ============================================================================
// Augmentation
// ============================================================================

AudioData AudioProcessing::AddNoise(const AudioData& audio, float snr_db, uint32_t seed) {
    AudioData result = audio;
    if (!audio.valid) return result;

    float signal_power = 0.0f;
    for (float s : audio.samples) signal_power += s * s;
    signal_power /= audio.num_samples;

    float noise_power = signal_power / std::pow(10.0f, snr_db / 10.0f);
    float noise_std = std::sqrt(noise_power);

    std::mt19937 rng(seed);
    for (size_t i = 0; i < result.num_samples; i++) {
        result.samples[i] += static_cast<float>(cyxwiz::portable::Normal(rng, 0.0, noise_std));
    }

    return result;
}

AudioData AudioProcessing::TimeStretch(const AudioData& audio, float rate) {
    if (!audio.valid || rate <= 0.0f) return audio;

    AudioData result;
    size_t new_length = static_cast<size_t>(audio.num_samples / rate);
    result.samples.resize(new_length);

    for (size_t i = 0; i < new_length; i++) {
        float src_idx = i * rate;
        int idx0 = static_cast<int>(src_idx);
        float frac = src_idx - idx0;
        int idx1 = std::min(idx0 + 1, static_cast<int>(audio.num_samples) - 1);
        idx0 = std::min(idx0, static_cast<int>(audio.num_samples) - 1);
        result.samples[i] = audio.samples[idx0] * (1.0f - frac) + audio.samples[idx1] * frac;
    }

    result.sample_rate = audio.sample_rate;
    result.original_sample_rate = audio.original_sample_rate;
    result.channels = 1;
    result.num_samples = new_length;
    result.duration_seconds = static_cast<float>(new_length) / result.sample_rate;
    result.filepath = audio.filepath;
    result.valid = true;
    return result;
}

AudioData AudioProcessing::PitchShift(const AudioData& audio, float semitones) {
    if (!audio.valid || semitones == 0.0f) return audio;

    float rate = std::pow(2.0f, semitones / 12.0f);
    AudioData stretched = TimeStretch(audio, rate);
    int new_sr = static_cast<int>(audio.sample_rate * rate);
    stretched.sample_rate = new_sr;
    return Resample(stretched, audio.sample_rate);
}

// ============================================================================
// Utility
// ============================================================================

AudioData AudioProcessing::Resample(const AudioData& audio, int target_sr) {
    if (!audio.valid || target_sr == audio.sample_rate) return audio;

    // The DSP core's band-limited resampler (torchaudio's), on the device the
    // calling thread is on.
    AudioData result;
    result.filepath = audio.filepath;
    try {
        const af::array samples(static_cast<dim_t>(audio.samples.size()), audio.samples.data());
        af::array resampled = dsp::Resample(samples, audio.sample_rate, target_sr);
        resampled.eval();
        result.samples.resize(static_cast<size_t>(resampled.elements()));
        MaterializeArrayFireToHost(resampled, result.samples.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "AudioProcessing::Resample", "samples");
    } catch (const std::invalid_argument& e) {
        result.error_message = e.what();
        return result;
    } catch (const af::exception& e) {
        result.error_message = std::string("Resampling failed on the ArrayFire device: ") + e.what();
        return result;
    }
    result.sample_rate = target_sr;
    result.original_sample_rate = audio.original_sample_rate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / static_cast<float>(target_sr);
    result.valid = true;
    return result;
}

AudioData AudioProcessing::Normalize(const AudioData& audio) {
    if (!audio.valid) return audio;
    AudioData result = audio;

    float max_val = 0.0f;
    for (float s : result.samples) max_val = std::max(max_val, std::abs(s));

    if (max_val > 0.0f) {
        float scale = 1.0f / max_val;
        for (float& s : result.samples) s *= scale;
    }

    return result;
}

AudioData AudioProcessing::TrimSilence(const AudioData& audio, float threshold_db) {
    if (!audio.valid) return audio;

    float peak = 0.0f;
    for (float s : audio.samples) peak = std::max(peak, std::abs(s));
    if (peak == 0.0f) return audio;

    float threshold = peak * std::pow(10.0f, threshold_db / 20.0f);

    size_t start = 0, end = audio.num_samples;
    for (size_t i = 0; i < audio.num_samples; i++) {
        if (std::abs(audio.samples[i]) > threshold) { start = i; break; }
    }
    for (size_t i = audio.num_samples; i > 0; i--) {
        if (std::abs(audio.samples[i - 1]) > threshold) { end = i; break; }
    }

    if (start >= end) return audio;

    AudioData result;
    result.samples.assign(audio.samples.begin() + start, audio.samples.begin() + end);
    result.sample_rate = audio.sample_rate;
    result.original_sample_rate = audio.original_sample_rate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / result.sample_rate;
    result.filepath = audio.filepath;
    result.valid = true;
    return result;
}

} // namespace cyxwiz
