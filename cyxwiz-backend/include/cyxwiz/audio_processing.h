// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include <vector>
#include <string>
#include <cstdint>
#include <filesystem>

namespace cyxwiz {

// ============================================================================
// Audio Data Structures
// ============================================================================

/**
 * Raw audio data in memory
 */
struct CYXWIZ_API AudioData {
    std::vector<float> samples;       // Mono audio samples (normalized to [-1, 1])
    int sample_rate = 16000;          // Sample rate in Hz
    int original_sample_rate = 0;     // Original sample rate before resampling
    int channels = 1;                 // Number of channels (stored as mono)
    size_t num_samples = 0;           // Number of samples
    float duration_seconds = 0.0f;    // Duration in seconds
    std::string filepath;             // Source file path, UTF-8
    bool valid = false;
    std::string error_message;
};

/**
 * What an audio file holds, found by decoding all of it
 */
struct CYXWIZ_API AudioFileFacts {
    int sample_rate = 0;              // Hz
    int channels = 0;
    int64_t frames = 0;               // decoded (not the header's claim)
    double rms = 0.0;                 // of the channels' average; 0: only silence
    bool valid = false;
    std::string error_message;        // why the file cannot be used, without its name
};

/**
 * What an audio file's header says, without decoding it
 */
struct CYXWIZ_API AudioFileHeader {
    int sample_rate = 0;              // Hz
    int channels = 0;
    int64_t frames = -1;              // -1: the header does not say
    std::string sample_format;        // "16-bit", "32-bit float"; empty for a compressed format (MP3, Vorbis, Opus)
    bool valid = false;
    std::string error_message;        // why the file cannot be opened, without its name
};

/**
 * How a WAV file holds its samples
 */
enum class WavFormat {
    Pcm16,                            // 16-bit integers: about 96 dB of range, read by everything
    Float32                           // The samples as they are
};

/**
 * What AudioProcessing::WriteAudioFile did
 */
struct CYXWIZ_API AudioWriteResult {
    bool valid = false;               // The whole file is written
    int64_t clipped = 0;              // Pcm16: samples beyond full scale (outside [-1, 1]), written at full scale
    std::string error_message;        // Why there is no new file
};

/**
 * Spectrogram configuration (torch.stft's conventions)
 */
struct CYXWIZ_API SpectrogramConfig {
    int n_fft = 512;                  // FFT size
    int hop_length = 256;             // Samples between frames (0: win_length / 2)
    int win_length = 0;               // Window samples, at most n_fft (0: n_fft), centred in n_fft
    bool center = true;               // Reflect-pad n_fft / 2 samples at each end: 1 + samples / hop_length
                                      // frames. The clip must be longer than n_fft / 2 (n_fft without center)
    int window_type = 0;              // Window type, periodic: 0 = Hann, 1 = Hamming, 2 = Rectangular
};

/**
 * Mel spectrogram configuration (extends SpectrogramConfig)
 */
struct CYXWIZ_API MelConfig : public SpectrogramConfig {
    int n_mels = 128;                 // Number of mel filterbanks
    float fmin = 0.0f;               // Minimum frequency for mel
    float fmax = 0.0f;               // Maximum frequency (0 = sample_rate/2)
};

/**
 * MFCC configuration
 */
struct CYXWIZ_API MFCCConfig : public MelConfig {
    int n_mfcc = 13;                  // Number of MFCCs to return
};

/**
 * 2D feature map result (e.g., spectrogram, mel spectrogram, MFCC)
 */
struct CYXWIZ_API AudioFeatures {
    std::vector<float> data;          // Flattened [rows, cols] row-major
    int rows = 0;                     // Frequency bins (or n_mels / n_mfcc)
    int cols = 0;                     // Time frames
    bool valid = false;
    std::string error_message;
};

// ============================================================================
// Audio Processing Class
// Uses libsndfile for I/O. The features and resampling are the audio DSP
// core's (cyxwiz/audio_dsp.h: torchaudio's results), on the ArrayFire device
// the calling thread is on; one clip at a time, the result read back to the
// host. To compute on the device over a batch of clips, call the core.
// ============================================================================

class CYXWIZ_API AudioProcessing {
public:
    // ==================== Loading ====================

    /**
     * Decode a part of an audio file: one channel (the file's channels
     * averaged) at the file's own rate, from `first_frame`. With `samples` at
     * least 1: only the frames the first `samples` samples at `sample_rate`
     * are resampled from (audio::ResampleInputLength; sample_rate 0 = the
     * file's), so a long recording costs the length that is used. With
     * samples 0: to the end of the file. Memory follows the audio the file
     * holds, not the frame count its header claims. Formats: those of the
     * libsndfile build (WAV, AIFF, FLAC, Ogg Vorbis, Ogg Opus, MP3).
     * @param filepath The file (a path, so any Unicode name)
     * @return AudioData, at sample rate and original_sample_rate the file's;
     *         invalid, with the reason, when the file cannot be opened or
     *         decoded, or holds nothing at first_frame
     */
    static AudioData ReadAudio(const std::filesystem::path& filepath, int64_t first_frame = 0,
                               int64_t samples = 0, int sample_rate = 0);

    /**
     * Decode a whole file, a block at a time (none of it is kept), and say
     * what it holds. Invalid, with the reason: a file that cannot be opened or
     * decoded to its end, is empty, holds samples that are not finite, or
     * holds another number of frames than its header says (an MP3's header
     * says none).
     */
    static AudioFileFacts CheckAudio(const std::filesystem::path& filepath);

    /**
     * Read an audio file's header: its rate, channels, length and sample
     * format. Quick whatever the file's length; the length is the header's
     * claim (CheckAudio counts what the file holds).
     */
    static AudioFileHeader ReadAudioHeader(const std::filesystem::path& filepath);

    /**
     * Load a whole audio file: ReadAudio, then Resample
     * @param filepath The file (a path, so any Unicode name)
     * @param target_sr Target sample rate (resamples if different, 0 = keep original)
     * @return AudioData with samples
     */
    static AudioData LoadAudio(const std::filesystem::path& filepath, int target_sr = 16000);

    // ==================== Writing ====================

    /**
     * Write one channel of samples as a WAV file. The file is written beside
     * `filepath` and then takes its place, so a failure leaves no half file
     * and keeps the file that was there. ReadAudio gives the samples back:
     * Float32 exactly, Pcm16 within half a step of 1 / 32768 (one step at
     * +1, whose nearest value is 32767 / 32768).
     * @param filepath The file, in a folder that exists (a path, so any
     *        Unicode name); replaced if it exists
     * @param samples The sound, full scale at -1 and 1
     * @param sample_rate Hz
     * @param format 16-bit integers or 32-bit float
     * @return invalid, with the reason: no samples, a sample that is not a
     *         finite number, a rate below 1 Hz, more than a WAV file holds
     *         (4 GB), or a file that cannot be written
     */
    static AudioWriteResult WriteAudioFile(const std::filesystem::path& filepath, const std::vector<float>& samples,
                                           int sample_rate, WavFormat format = WavFormat::Pcm16);

    // ==================== Feature Extraction ====================

    /**
     * Compute the magnitude spectrogram, |STFT| (audio::Spectrogram with power
     * 1)
     * @param audio Audio data
     * @param config Spectrogram configuration
     * @return AudioFeatures [n_fft/2 + 1, time_frames]; invalid, with the
     *         reason, for settings or a clip length the core refuses
     */
    static AudioFeatures ComputeSpectrogram(const AudioData& audio,
                                            const SpectrogramConfig& config = {});

    /**
     * Compute the log mel spectrogram: ln(max(mel, 1e-10)) of the magnitude
     * spectrogram projected on torchaudio's mel filterbank (HTK, no norm)
     * @param audio Audio data
     * @param config Mel spectrogram configuration
     * @return AudioFeatures [n_mels, time_frames]
     */
    static AudioFeatures ComputeMelSpectrogram(const AudioData& audio,
                                               const MelConfig& config = {});

    /**
     * Compute MFCCs (Mel-Frequency Cepstral Coefficients): the type-2 ortho
     * DCT of the log mel spectrogram (its first coefficient included); n_mfcc
     * at most n_mels
     * @param audio Audio data
     * @param config MFCC configuration
     * @return AudioFeatures [n_mfcc, time_frames]
     */
    static AudioFeatures ComputeMFCC(const AudioData& audio,
                                     const MFCCConfig& config = {});

    // ==================== Augmentation ====================

    /**
     * Add Gaussian noise at a signal-to-noise ratio in dB over the whole
     * clip: the audio DSP core's AddNoise with CounterNormal's noise, keyed
     * by `seed` (the same on every platform and device): give each clip its
     * own seed, or every clip gets the same noise. A silent clip is returned
     * unchanged; a failure returns valid = false with error_message.
     */
    static AudioData AddNoise(const AudioData& audio, float snr_db = 20.0f, uint32_t seed = 42);

    // ==================== Utility ====================

    /**
     * Resample audio to target sample rate: band-limited, torchaudio's
     * resample (Hann-windowed sinc, 6 zero crossings, rolloff 0.99) through
     * the DSP core (cyxwiz/audio_dsp.h). Invalid, with the reason, for rates
     * the core refuses
     */
    static AudioData Resample(const AudioData& audio, int target_sr);

    /**
     * Normalize audio to peak amplitude
     */
    static AudioData Normalize(const AudioData& audio);

    /**
     * Trim silence from beginning and end
     */
    static AudioData TrimSilence(const AudioData& audio, float threshold_db = -40.0f);
};

} // namespace cyxwiz
