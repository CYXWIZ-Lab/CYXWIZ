#pragma once

// Audio files tests write themselves, with libsndfile (the test links
// SndFile::sndfile).

#include "../src/core/path_text.h"

#include <sndfile.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test {

constexpr int kWav = SF_FORMAT_WAV | SF_FORMAT_PCM_16;
constexpr int kFlac = SF_FORMAT_FLAC | SF_FORMAT_PCM_16;

inline std::vector<float> Tone(size_t samples, double hz, int rate, double level = 0.4) {
    std::vector<float> out(samples);
    for (size_t i = 0; i < samples; ++i)
        out[i] = static_cast<float>(level * std::sin(6.283185307179586 * hz * static_cast<double>(i) / rate));
    return out;
}

// `samples` written in `format` (SF_FORMAT_*): one channel, or `channels` of
// them interleaved.
inline void WriteAudio(const std::filesystem::path& path, int format, int rate, const std::vector<float>& samples,
                       int channels = 1) {
    std::filesystem::create_directories(path.parent_path());
    SF_INFO info{};
    info.samplerate = rate;
    info.channels = channels;
    info.format = format;
#ifdef _WIN32
    SNDFILE* file = sf_wchar_open(path.c_str(), SFM_WRITE, &info);
#else
    SNDFILE* file = sf_open(path.c_str(), SFM_WRITE, &info);
#endif
    if (!file) throw std::runtime_error("cannot write " + PathText(path) + ": " + sf_strerror(nullptr));
    const auto frames = static_cast<sf_count_t>(samples.size()) / channels;
    // Keep the encoder's per-call scratch bounded. A single large Vorbis
    // write can exhaust the Windows test thread's stack.
    sf_count_t wrote = 0;
    while (wrote < frames) {
        const auto block = std::min<sf_count_t>(8192, frames - wrote);
        if (sf_writef_float(file, samples.data() + wrote * channels, block) != block) break;
        wrote += block;
    }
    sf_close(file);
    if (wrote != frames) throw std::runtime_error("short write: " + PathText(path));
}

// Sets the frame count a FLAC file's header states (STREAMINFO: 36 bits from
// byte 21 on); the audio stays as it is.
inline void ClaimFrames(const std::filesystem::path& flac, uint64_t frames) {
    std::fstream file(flac, std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(21);
    const int first = file.get();
    const char bytes[5] = {static_cast<char>((first & 0xF0) | ((frames >> 32) & 0xF)), static_cast<char>(frames >> 24),
                           static_cast<char>(frames >> 16), static_cast<char>(frames >> 8), static_cast<char>(frames)};
    file.seekp(21);
    file.write(bytes, 5);
}

}  // namespace cyxwiz::test
