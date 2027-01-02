#pragma once

// The index of an audio dataset: what each recording of its manifest sounds
// like (its level and peak, the silence at its ends, clipping, an exact copy
// of another, a small wave to draw) and the columns that group the recordings
// (class, speaker, any other of the labels file). Explore > Samples and Profile
// read it; as a table it is registered as "<dataset>_index"
// (DataRegistry::ImageIndexName), so Query and the other tools work on
// recordings too.
//
// The manifest has decoded every file once; the index reads each once more, a
// block at a time, and keeps what it found in the project's cache/audio by the
// file's size and write time, so a set is read once and a changed file alone
// again.

#include "audio_manifest.h"
#include "data_registry.h"
#include "sample_gallery_presentation.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

// A recording below this level (RMS, dB of full scale) is quiet; one with
// only silence is too.
inline constexpr double kQuietDb = -35.0;
// Silence at the ends: the whole 10 ms pieces before the first and after the
// last one that is within 35 dB of the recording's loudest piece. More than
// this share of its length is long.
inline constexpr double kSilenceBelowLoudestDb = 35.0;
inline constexpr double kLongSilenceShare = 0.30;
// Clipped: this many samples in a row at full scale.
inline constexpr int kClippedRun = 3;

// Columns of the small wave.
inline constexpr size_t kSoundWaveColumns = 64;

// What one file holds, as training hears it: its channels' average.
struct SoundFacts {
    std::string error;       // why it cannot be read; empty: it was
    int sample_rate = 0;     // Hz, as the file says
    int channels = 0;
    int64_t frames = 0;
    double rms = 0.0;        // 1 at full scale; 0: only silence
    float peak = 0.0f;       // the largest |sample|
    int64_t silent_start = 0, silent_end = 0;  // samples
    int64_t clipped = 0;     // samples in runs of kClippedRun or more at full scale
    std::array<uint8_t, 16> digest{};  // of the samples and their rate, to tell copies
    // The lowest and highest sample of each column, 127 at the peak; a
    // recording of fewer samples than columns leaves the last ones 0.
    std::array<int8_t, 2 * kSoundWaveColumns> wave{};

    double Seconds() const { return sample_rate > 0 ? static_cast<double>(frames) / sample_rate : 0.0; }
    double LevelDb() const;  // -infinity: only silence
    double PeakDb() const;
    double SilenceShare() const {
        return frames > 0 ? static_cast<double>(silent_start + silent_end) / static_cast<double>(frames) : 0.0;
    }
};

// Bits of SoundIndex::checks, in the order the page lists them.
enum SoundCheck : uint32_t {
    kSoundQuiet = 1u << 0,
    kSoundLongSilence = 1u << 1,
    kSoundUnreadable = 1u << 2,
    kSoundClipped = 1u << 3,
    kSoundCopy = 1u << 4,     // the same samples as an earlier recording
    kSoundEmpty = 1u << 5,    // 0 bytes, or a file without a sample
    kSoundLeftOut = 1u << 6,  // it can be read, but its row cannot be used (no label, listed again)
};

struct SoundIndex {
    std::filesystem::path folder;
    std::shared_ptr<const AudioManifest> manifest;  // a row's file and label
    // One per manifest row.
    std::vector<SoundFacts> facts;
    std::vector<uint32_t> checks;
    std::vector<int32_t> copy_of;  // the earlier row with the same sound; -1: none
    std::vector<samples::Category> categories;
    std::vector<std::string> texts;  // the text column beside the recordings; empty: none
    std::vector<uint64_t> bytes;     // of each row's file
    // Of the recordings that a table's rows name; empty for a loaded set of them.
    std::string column;              // the one that names them
    std::shared_ptr<const std::vector<uint32_t>> file_of_row;  // which each row of the table names; kNoName: none that is there
    std::shared_ptr<const DataRegistry::AudioDatasetEntry> recordings;  // as a run reads them, those not there last
    // The middle level of the recordings that are not quiet, dB; NaN: none.
    double usual_level_db = std::numeric_limits<double>::quiet_NaN();
    size_t files_read = 0;  // by this build; the others were kept

    size_t Count() const { return facts.size(); }
    const std::string& Inside(size_t row) const;  // its path inside the folder, "/" separators, UTF-8
    std::string_view File(size_t row) const;  // its name alone
    std::filesystem::path Path(size_t row) const;
    std::string_view Text(size_t row) const;
    // Why it cannot be read or used; empty: it is fine.
    std::string Problem(size_t row) const;
};

// Reads one file that is in no loaded set. A file that cannot be read says so in
// `error`; never throws.
SoundFacts ReadSoundFacts(const std::filesystem::path& file);

// What LoadAudioManifest's check of the recordings found out for their index, in
// the one decode of each; by their path inside the folder.
struct HeardSounds {
    std::mutex mutex;
    std::unordered_map<std::string, SoundFacts> facts;
};
AudioFileCheck HearWhileChecking(std::shared_ptr<HeardSounds> heard);

// Files read of those to read; return false to stop.
using SoundIndexProgress = std::function<bool(size_t done, size_t total)>;

// The index of a loaded audio dataset, on `threads` threads (0: a quarter of
// the cores, at most 4, so work in front goes on). `again`: reads every file,
// whatever was kept. `heard`: what the check of these recordings found, taken
// out of it; those files are not read again. Null when `progress` stopped it;
// what was read until then is kept. Throws when the entry has no manifest.
std::shared_ptr<const SoundIndex> BuildSoundIndex(const DataRegistry::AudioDatasetEntry& entry,
                                                  const SoundIndexProgress& progress = {}, bool again = false,
                                                  int threads = 0, HeardSounds* heard = nullptr);

// A table whose column `column` names the recordings (its type of data is
// Sound); relative names lie in `folder`, the folder of the table's own file.
struct TableSounds {
    std::shared_ptr<arrow::Table> table;
    std::string column;
    std::string folder;
    int sample_rate = 0;  // they are read at; 0: the one most of them have
};
// The index of the recordings that the rows name, each once, with the cells
// beside it in the first row that names it: the columns of few values group the
// recordings, and the first column of texts is what is said in them. A name
// whose file is not there is a recording that cannot be read. Throws what
// SoundsOfColumn does (sound_reader.h).
std::shared_ptr<const SoundIndex> BuildSoundIndex(const TableSounds& sounds, const SoundIndexProgress& progress = {},
                                                  bool again = false, int threads = 0);

// The index as a table, a row per recording: path, file, label and label_name
// (a set with classes), the other categories, text, seconds, sample_rate,
// channels, level_db, peak_db, silence (the share of its length), clipped,
// bytes, readable, found, copy_of. Nulls where a file could not be read.
std::shared_ptr<arrow::Table> SoundIndexTable(const SoundIndex& index);

// The bits' names, bit i at i; and those of `checks`: "Quiet, Long silence".
const std::vector<samples::Check>& SoundChecks();
std::string SoundChecksText(uint32_t checks);

}  // namespace cyxwiz
