#pragma once

// Explore > Profile for an audio dataset, also the Data Input dialog's Profile
// tab: counts, lengths and levels, the same by any category column, what the
// index found, the statistics of the graph's features on the training
// recordings, and the prepared sets in cache/audio. All of the first part
// comes from the sound index; no file is read for it. Pure data in and out;
// gui/data_studio/sound_profile_view draws it.

#include "sound_index.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::sound_profile {

// A set in cache/audio (prepared_audio_list.h).
struct PreparedSet {
    std::string settings;  // "Mel Spectrogram, n_fft 256, hop 64, 40 bands, dB"
    std::string clip;      // "head", "whole", ...
    int sample_rate = 0;
    std::string device;    // that computed it
    uint64_t bytes = 0;
    bool in_use = false;   // the set this graph trains from
};

// The graph's features and its Normalize node, from the live compile.
struct GraphFeatures {
    bool any = false;            // the graph has a feature node reading this set
    std::string name;            // "Mel Spectrogram"
    size_t bins = 0;             // values a frame
    bool mel = false;            // they are Mel bands, nothing added
    double lowest_hz = 0.0, highest_hz = 0.0;  // of the bands
    bool normalize = false;      // a Normalize node scales them
    std::string statistics;      // its own: none, same, per_clip, per_bin
    bool can_set = false;        // its settings can be written from here
    bool parts_known = true;     // false: steps before the Data Split say which rows are in Train
    bool operator==(const GraphFeatures&) const = default;
};

struct Input {
    std::shared_ptr<const SoundIndex> index;
    int sample_rate = 0;         // the Data Input's: what the recordings are read at
    std::string by;              // the category of the table; "": the first that is not the class
    GraphFeatures features;
    // Measure.
    enum class Step { Idle, Preparing, Measuring } step = Step::Idle;
    std::vector<double> mean, std_dev;  // per value; empty until measured
    size_t measured_on = 0;      // training recordings
    size_t usable = 0;           // of all that training can read
    int64_t frames = 0;
    std::string error;
    std::vector<PreparedSet> sets;
    bool sets_listed = false;    // false while the cache is being read
};

struct Tile {
    std::string label, value, note;  // "Recordings", "400", "10 classes, 40 each"
};

struct Histogram {
    double lo = 0.0, hi = 0.0;   // of all the bins together
    std::vector<int64_t> counts;
};

struct GroupRow {
    std::string name, count, level, length;  // "theo", "100", "-44.3 dB", "0.33 s"
    float share = 0.0f;          // of the recordings, 0..1
};

struct Finding {
    std::string text;            // "100 are very quiet, ..."
    std::string check;           // the check of Explore > Samples that lists them; "": nothing to list
    size_t count = 0;            // of recordings
    bool fix = false;            // a step of Prepare can help with them
};

struct SetRow {
    std::string settings, clip, rate, bytes, device;
    bool in_use = false;
};

struct View {
    std::vector<Tile> tiles;
    Histogram lengths, levels, silences;  // seconds, dB, per cent of the length
    std::vector<std::string> categories;  // for the choice above the table
    int category = -1;                    // the one shown; -1: the set has none
    std::vector<GroupRow> groups;         // by its values, in their order
    std::string balance;                  // "Balanced." / "The largest is 3.2x the smallest."
    std::vector<Finding> findings;
    // Band statistics.
    std::string bands_title;     // "Band statistics"
    std::string bands_note;
    std::vector<double> band, mean, low, high;  // the chart; low and high: the mean less and plus the spread
    std::string band_lo, band_hi;               // its ends: "60 Hz", "4 kHz"
    bool running = false;
    bool can_measure = false;
    std::string measure_reason;  // why not
    bool uses_them = false;      // Normalize already scales by them
    bool can_use = false;
    std::string use_reason;      // why not, or what the button does
    std::vector<SetRow> sets;
    std::string sets_note;
};

View Build(const Input& in);

// Bins of a round width (1, 2 or 5 times a power of ten) over the finite
// values, at most `most` of them.
Histogram MakeHistogram(const std::vector<double>& values, size_t most = 24);

}  // namespace cyxwiz::sound_profile
