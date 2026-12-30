// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "audio_dsp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

// Shared by Studio's prepared reader and PyCyxWiz. Use the original manifest
// row, never the position of the recording in a shuffled minibatch.
namespace cyxwiz::audio::training {

inline int64_t CropStart(int64_t spare, bool random, uint64_t round, int64_t row) {
    if (spare <= 0) return 0;
    if (!random) return spare / 2;
    return static_cast<int64_t>(CounterHash(round ^ CounterHash(static_cast<uint64_t>(row))) %
                                (static_cast<uint64_t>(spare) + 1));
}

inline uint64_t Key(uint64_t round, int64_t row) {
    return CounterHash(CounterHash(round ^ 0x41554731ull) ^ static_cast<uint64_t>(row));  // AUG1
}

// The ArrayFire gain and noise kernels compute a Float32 multiplier.
// A finite dB value can still give infinity or be flushed to zero.
inline bool ValidDbFactor(float db) {
    return std::isnormal(std::pow(10.0f, db / 20.0f));
}

struct WaveDraw {
    float gain_db = 0;
    float snr_db = std::numeric_limits<float>::infinity();
    uint64_t noise_key = 0;
};

template <typename Spec>
WaveDraw DrawWave(const Spec& spec, uint64_t key) {
    WaveDraw draws;
    const auto between = [](float low, float high, float u) { return low + (high - low) * u; };
    if (CounterUniform(key, 0) < spec.gain_probability)
        draws.gain_db = between(spec.gain_min_db, spec.gain_max_db, CounterUniform(key, 1));
    if (CounterUniform(key, 2) < spec.noise_probability) {
        draws.snr_db = between(spec.snr_min_db, spec.snr_max_db, CounterUniform(key, 3));
        draws.noise_key = CounterHash(key ^ 0x4E4F495345ull);  // NOISE
    }
    return draws;
}

inline constexpr uint64_t kRoomStream = 0x524F4F4D31ull;  // "ROOM1"
inline constexpr uint64_t kRecordedApplies = 6, kRecordedValue = 7, kRecording = 8, kRecordingStart = 9,
                   kRoomApplies = 10, kRoomChoice = 11, kRoomRatio = 12;

inline float Between(float low, float high, float u) { return low + (high - low) * u; }

// Position floor(u x count) of `count`, u in [0, 1).
inline int64_t PositionOf(float u, int64_t count) {
    return std::clamp<int64_t>(static_cast<int64_t>(static_cast<double>(u) * static_cast<double>(count)), 0, count - 1);
}

template <class Spec, class Draw>
void DrawSources(const Spec& spec, uint64_t key, bool recorded, bool room, bool made, Draw& draws) {
    if (recorded && CounterUniform(key, kRecordedApplies) < spec.recorded_noise_probability) {
        draws.recorded_snr_db =
            Between(spec.recorded_snr_min_db, spec.recorded_snr_max_db, CounterUniform(key, kRecordedValue));
        draws.recording = CounterUniform(key, kRecording);
        draws.start = CounterUniform(key, kRecordingStart);
    }
    if (room && CounterUniform(key, kRoomApplies) < spec.room_probability) {
        draws.echo = true;
        draws.room = CounterUniform(key, kRoomChoice);
        if (made) {
            draws.echo_s = Between(spec.echo_min_s, spec.echo_max_s, draws.room);
            draws.direct_db = Between(spec.direct_min_db, spec.direct_max_db, CounterUniform(key, kRoomRatio));
            draws.room_key = CounterHash(key ^ kRoomStream);
        }
    }
}

using Spans = std::vector<std::pair<int64_t, int64_t>>;

inline void DrawMasks(uint64_t key, bool time, float probability, int count, int param, int64_t size, Spans& spans) {
    if (size <= 0 || CounterUniform(key, time ? 5 : 4) >= probability) return;
    const int widest = static_cast<int>(std::min<int64_t>(param, size));
    const uint64_t first = time ? 1024 : 16;
    for (int m = 0; m < count; ++m) {
        const uint64_t at = first + 2 * static_cast<uint64_t>(m);
        const auto span = MaskSpanOf(CounterUniform(key, at), CounterUniform(key, at + 1), widest, size);
        if (span.end > span.first) spans.emplace_back(span.first, span.end);
    }
}

}  // namespace cyxwiz::audio::training
