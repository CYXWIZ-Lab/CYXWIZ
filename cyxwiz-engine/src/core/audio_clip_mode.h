#pragma once

// Which part of each recording an audio Data Input gives the model (TOFIX251
// 251.7, D13): the words are its parameter values (audio_clip_mode), the
// checkpoint's record and the messages.

#include <array>
#include <cstddef>
#include <string>

namespace cyxwiz {

enum class AudioClipMode {
    Head,    // from the start, cut at the length cap or padded after the end
    Centre,  // around the middle, cut at the length cap or padded after the end
    Random,  // Train: a window at a place drawn per epoch and row; Validation and Test: Centre
    Whole,   // every recording whole; a batch is padded to its longest clip
};

inline constexpr std::array<const char*, 4> kAudioClipModeWords{"head", "centre", "random", "whole"};

inline const char* AudioClipModeWord(AudioClipMode mode) { return kAudioClipModeWords.at(static_cast<size_t>(mode)); }

// False for a word that names no mode (`mode` is left as it was).
inline bool ReadAudioClipMode(const std::string& word, AudioClipMode& mode) {
    for (size_t i = 0; i < kAudioClipModeWords.size(); ++i) {
        if (word == kAudioClipModeWords[i]) {
            mode = static_cast<AudioClipMode>(i);
            return true;
        }
    }
    return false;
}

// Where an old graph of recordings with their texts has the characters' lengths
// from (TOFIX251 251.11): aligned in the Engine, or a column of the file.
enum class AudioDurationsMode {
    Align,
    Column,
};

inline constexpr std::array<const char*, 2> kAudioDurationsModeWords{"align", "column"};

inline const char* AudioDurationsModeWord(AudioDurationsMode mode) {
    return kAudioDurationsModeWords.at(static_cast<size_t>(mode));
}

// False for a word that names no mode (`mode` is left as it was).
inline bool ReadAudioDurationsMode(const std::string& word, AudioDurationsMode& mode) {
    for (size_t i = 0; i < kAudioDurationsModeWords.size(); ++i) {
        if (word == kAudioDurationsModeWords[i]) {
            mode = static_cast<AudioDurationsMode>(i);
            return true;
        }
    }
    return false;
}

// What the numbers of a durations column count (TOFIX251 251.16b): frames of
// the graph's Mel node, frames of another hop or sample rate, or time.
enum class AudioDurationsUnit {
    MelFrames,
    Frames,
    Seconds,
    Milliseconds,
};

inline constexpr std::array<const char*, 4> kAudioDurationsUnitWords{"mel_frames", "frames", "seconds",
                                                                     "milliseconds"};

inline const char* AudioDurationsUnitWord(AudioDurationsUnit unit) {
    return kAudioDurationsUnitWords.at(static_cast<size_t>(unit));
}

// False for a word that names no unit (`unit` is left as it was).
inline bool ReadAudioDurationsUnit(const std::string& word, AudioDurationsUnit& unit) {
    for (size_t i = 0; i < kAudioDurationsUnitWords.size(); ++i) {
        if (word == kAudioDurationsUnitWords[i]) {
            unit = static_cast<AudioDurationsUnit>(i);
            return true;
        }
    }
    return false;
}

// The unit, and with Frames their hop (samples) at their rate (Hz).
struct AudioDurationsCount {
    AudioDurationsUnit unit = AudioDurationsUnit::MelFrames;
    int hop = 256;
    int rate = 22050;

    // Hop and rate are read with Frames only.
    bool operator==(const AudioDurationsCount& other) const {
        return unit == other.unit && (unit != AudioDurationsUnit::Frames || (hop == other.hop && rate == other.rate));
    }
};

}  // namespace cyxwiz
