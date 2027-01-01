#pragma once

// What an audio Data Input holds, decided once when it is applied: one row per
// recording with its label, what its file decodes to and whether training can
// use it. A row's number is the clip's row id in every split, batch and test
// result. Kept in the project's cache/audio, so applying the same files again
// decodes none of them.

#include "data_parts.h"
#include "data_registry.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct AudioFileFacts;

struct AudioManifestRow {
    std::string path;       // inside the audio folder, "/" separators, UTF-8
    int label = -1;         // class index; -1: a row that names no class
    uint64_t bytes = 0;     // the file's size and write time when it was read
    int64_t modified = 0;
    int sample_rate = 0;    // Hz, as the file says
    int channels = 0;
    int64_t frames = 0;     // decoded, not the header's claim
    double rms = 0.0;       // of the channels' average; 0: only silence
    std::string unusable;   // why training cannot use the row; empty: it can
    int group = -1;         // index in group_names; -1: none (no group column, or a row listed without one)
    // Paired speech (TOFIX251 251.11): the transcript as the file has it
    // (trimmed; the case is lowered at the fit), the speaker, the durations.
    std::string text;
    std::string speaker;
    std::vector<double> durations;  // the file's numbers; the Data Input says what they count
    size_t line = 0;  // paired speech: its line in the file (messages; not in the fingerprint)

    bool Usable() const { return unusable.empty(); }
    double Seconds() const { return sample_rate > 0 ? static_cast<double>(frames) / sample_rate : 0.0; }
    // `unusable` for a message: what decoding found names the file, so a
    // paired row's line goes before it (the listing's reasons have theirs).
    std::string WhyLeftOut() const {
        return line > 0 && !unusable.empty() ? "line " + std::to_string(line) + ": " + unusable : unusable;
    }
};

struct AudioManifest {
    std::vector<AudioManifestRow> rows;
    std::vector<std::string> class_names;  // UTF-8, SortClassNames order
    // The labels CSV's group column (TOFIX251 251.11) and its values, in
    // SortClassNames order: the rows of a value stay in one part of the split.
    std::string group_column;  // empty: none
    std::vector<std::string> group_names;
    bool paired = false;       // a paired speech file: rows have text, no classes
    RecordingColumns columns;  // paired: the file's columns that were read, by what they hold
    // SHA-256 over the classes and every row's path, label, size and write
    // time; with a group column, also its name and every row's group; paired,
    // every row's text, speaker and durations.
    std::string fingerprint;
    // Of a manifest with rows a graph leaves out (media_row_filter.h): the
    // recordings as they were loaded. The prepared set holds those, so what a
    // graph leaves out does not prepare the set again.
    std::shared_ptr<const AudioManifest> whole;
    // By row: the file, as `path` is written, of a row left out for another
    // reason (no label, listed again). Its `path` is the CSV's text.
    std::map<size_t, std::string> file_of;

    // Read by the graph compiler, so here and not in audio_manifest.cpp (the
    // Engine's: it decodes; the compiler's library links no decoder).
    std::vector<size_t> UsableRows() const {  // ascending
        std::vector<size_t> usable;
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].Usable()) usable.push_back(i);
        return usable;
    }
    std::vector<int> Labels() const {  // one per row
        std::vector<int> labels;
        labels.reserve(rows.size());
        for (const auto& row : rows) labels.push_back(row.label);
        return labels;
    }
    // One per row, the row's index in group_names (-1: none); empty without a
    // group column. What SplitSamples keeps together.
    std::vector<int64_t> Groups() const {
        if (group_column.empty()) return {};
        std::vector<int64_t> groups;
        groups.reserve(rows.size());
        for (const auto& row : rows) groups.push_back(row.group);
        return groups;
    }
};

// The rate most of its recordings have, of two as common the higher; 0: none can be used.
int UsualRate(const AudioManifest& manifest);

// Recordings checked of total; return false to stop.
using AudioManifestProgress = std::function<bool(size_t done, size_t total)>;

// Checks a recording by decoding it, `path` its rows'; called from several threads.
using AudioFileCheck = std::function<AudioFileFacts(const std::string& path, const std::filesystem::path& file)>;

// Lists the entry's recordings (ListAudioClips), decodes each once on every
// core (a block at a time: no recording is held in memory), or takes what an
// earlier Apply found for the same files from cache/audio, and fills the
// entry's manifest, counts and class names. An entry that says no sample rate
// (0) gets the one most of its files have. Throws with the reason when the
// folder or CSV cannot be listed, not one recording is usable, or `progress`
// stopped it. `check`: for a caller that finds out more in that one decode;
// AudioProcessing::CheckAudio when there is none.
void LoadAudioManifest(DataRegistry::AudioDatasetEntry& entry, const AudioManifestProgress& progress = {},
                       const AudioFileCheck& check = {});

// What is different now from the files the entry was loaded with, in words
// ("'dog/3.wav' was added"); empty when they are the same. Lists the files;
// decodes nothing.
std::string AudioManifestChange(const DataRegistry::AudioDatasetEntry& entry);

}  // namespace cyxwiz
