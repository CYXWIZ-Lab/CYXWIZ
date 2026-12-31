#pragma once

// The prepared audio set (TOFIX251 251.8, D14): what an audio Data Input's
// recordings give a run, computed once and kept in the project's cache/audio
// as an Arrow IPC file, opened memory-mapped. A run reads its batches from it
// instead of decoding every recording again each epoch; Run Test, Local Debug,
// a warm start and a resume of the same settings on the same device read the
// same file.
//
// The pitch of the recordings (AudioFeatureType::Pitch) is a set of its own, on
// the frames of the Mel node's: the two files do not share a key, so asking for
// pitch, or for another threshold, leaves the Mel's as it is.
//
// Two kinds:
// - Features: each usable recording's clip (Head, Centre: its window at the
//   length cap; Whole: all of it) decoded, resampled and given to the feature
//   node on the run's device, as ComputeAudioFeatures computes a batch. One
//   row per recording: its manifest row id, its own frames and its features
//   (frames x bins, row-major; Head and Centre: fixed rows of the clip
//   length's frames, zeros after the clip's own; Whole: list rows of its own
//   frames).
// - Waveform: what cannot be kept as features (a Random window, which moves
//   every epoch; the steps an Audio Augmentation has on waveforms, drawn every epoch;
//   its masks run on the features and keep this kind): each usable
//   recording whole at the Data Input's rate (resampled once on the run's
//   device when its file has another). The batches cut their windows from it
//   and compute the features with the same core.
//
// A Voice Activity node (TOFIX251 251.21b) takes each recording's silence out
// first, in both kinds: the recording is decoded and resampled whole, judged
// and trimmed on the device, and the clip is cut from what is left (from a
// waveform set by the batches). One with nothing above its background stays
// whole. The file holds what was left of each part (Activity). An Even Out the
// Level node brings each recording to one level there too, before or after its
// silence goes, as the graph has them (recording_steps.h).
//
// The recordings a graph leaves out are in the set all the same: which they are
// is the split's business, and leaving out another one prepares nothing again.
//
// The file's name is its key: a hash of the format, the recordings (the
// manifest's fingerprint), the sample rate, the settings of those two nodes when
// there are any, the clip mode and length, the feature node's spec and kind
// (features only), the DSP version and the device that computes it. Each record
// batch carries a checksum of its
// buffers; a file that is not whole, or whose bytes do not match, is refused
// when it is opened and made again. No ImGui.

#include "audio_clip_mode.h"
#include "data_registry.h"
#include "graph_compiler.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace arrow {
class RecordBatch;
namespace io {
class MemoryMappedFile;
}
}  // namespace arrow

namespace cyxwiz {

enum class PreparedAudioKind { Features, Waveform };

inline const char* PreparedAudioKindWord(PreparedAudioKind kind) {
    return kind == PreparedAudioKind::Features ? "features" : "waveform";
}

// What a set is made of. `features` is the graph's feature node (its kind and
// spec); a waveform set does not read it.
struct PreparedAudioSpec {
    PreparedAudioKind kind = PreparedAudioKind::Features;
    int sample_rate = 0;
    AudioClipMode clip_mode = AudioClipMode::Head;
    int64_t clip_samples = 0;  // the length cap (Head, Centre, Random)
    AudioPreprocessingConfig features;
};

// The kind a run needs: Waveform for a Random window, an Audio Augmentation
// with a step on the waveforms, a graph that reads the sound beside its features
// (reads_waves), or no feature node (the model reads the raw waveform);
// Features otherwise (masks alone included).
PreparedAudioKind PreparedAudioKindFor(AudioClipMode mode, const AudioPreprocessingConfig& features);

// "arrayfire_cpu:<device name>": the calling thread's ArrayFire device, which
// computes the set and so is part of its key.
std::string PreparedAudioDeviceId();

// The key of the set of `entry` at `spec` on `device` (hex).
std::string PreparedAudioSetKey(const DataRegistry::AudioDatasetEntry& entry, const PreparedAudioSpec& spec,
                                const std::string& device);
std::filesystem::path PreparedAudioSetPath(const std::string& key);

// What a Voice Activity node left of a set's recordings, in samples at the
// set's rate.
struct PreparedAudioActivity {
    int sample_rate = 0;
    int64_t recorded = 0;  // of every recording together
    int64_t kept = 0;
    size_t kept_whole = 0;  // recordings with nothing above their background
    int64_t shortest = 0;   // what is left of the one with the least, and with the most
    int64_t longest = 0;
    int64_t shorter = 0;    // recordings it took something out of; -1: a set made before this was counted
};

// What this session's prepared sets (made or opened) of the recordings with
// `fingerprint` at `sample_rate` say of these settings; nothing before one was.
// The serial grows with every answer that is new.
std::optional<PreparedAudioActivity> KnownVoiceActivity(const std::string& fingerprint, int sample_rate,
                                                        const AudioVoiceActivity& settings);
uint64_t KnownVoiceActivitySerial();
// "Kept 5 h 40 min of 6 h 36 min (86 %)."
std::string VoiceActivityKeptText(const PreparedAudioActivity& activity);
// "3 clips had nothing above their background. They were kept whole."; empty
// when every clip had something.
std::string VoiceActivityKeptWholeText(const PreparedAudioActivity& activity);

class PreparedAudioSet {
public:
    ~PreparedAudioSet();
    PreparedAudioSet(const PreparedAudioSet&) = delete;
    PreparedAudioSet& operator=(const PreparedAudioSet&) = delete;

    PreparedAudioKind Kind() const { return kind_; }
    // Rows: the usable recordings, in manifest order.
    size_t Count() const { return row_ids_.size(); }
    // Values per frame: the feature bins; 1 for a waveform set.
    size_t Bins() const { return bins_; }
    // Frames of a fixed row (Head, Centre features); 0 for list rows.
    size_t FixedFrames() const { return fixed_frames_; }
    // The row of manifest row `row`, or -1 when the set has none (unusable).
    int64_t RowOf(size_t manifest_row) const {
        return manifest_row < row_of_.size() ? row_of_[manifest_row] : -1;
    }
    int64_t RowId(size_t i) const { return row_ids_[i]; }
    // Row i's own frames (a waveform set: its samples).
    int32_t Length(size_t i) const { return lengths_[i]; }
    // Row i's values: Length(i) x Bins() of them are its own (a fixed row has
    // FixedFrames() x Bins(), zeros after its own). Valid while the set lives.
    const float* Values(size_t i) const { return values_[i]; }
    // Floats row i holds (fixed rows: FixedFrames() x Bins()).
    size_t Stored(size_t i) const { return fixed_frames_ ? fixed_frames_ * bins_ : lengths_[i] * bins_; }
    // Floats in every row together.
    uint64_t TotalValues() const { return total_values_; }
    const std::filesystem::path& Path() const { return path_; }
    const std::string& Key() const { return key_; }
    const std::string& Device() const { return device_; }
    // Of a set made with a Voice Activity node.
    const std::optional<PreparedAudioActivity>& Activity() const { return activity_; }

    // The set at `path` when it is whole and its key is `key`: nullptr, with
    // the reason, otherwise (not there, cut short, another format or key, a
    // record batch whose checksum or layout does not match, rows that are not
    // the manifest's usable ones). `manifest_rows`: the manifest's rows.
    static std::shared_ptr<const PreparedAudioSet> Open(const std::filesystem::path& path, const std::string& key,
                                                        size_t manifest_rows, std::string* error = nullptr);

private:
    PreparedAudioSet() = default;

    PreparedAudioKind kind_ = PreparedAudioKind::Features;
    size_t bins_ = 1;
    size_t fixed_frames_ = 0;
    std::vector<int64_t> row_ids_;
    std::vector<int32_t> lengths_;
    std::vector<const float*> values_;
    std::vector<int64_t> row_of_;
    uint64_t total_values_ = 0;
    std::optional<PreparedAudioActivity> activity_;
    std::filesystem::path path_;
    std::string key_;
    std::string device_;
    std::shared_ptr<arrow::io::MemoryMappedFile> file_;
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches_;
};

// The bytes one clip of `samples` (at the set's rate) takes while a chunk is
// prepared: its decoded, uploaded and resampled waveform, and for features
// its frames, their spectrum and the features read back. An estimate, on the
// generous side.
uint64_t PreparedAudioClipWorkingBytes(int64_t samples, const PreparedAudioSpec& spec);

// How many clips of `samples` one chunk of the preparation takes: as many as
// keep the chunk's working memory within `budget` (bytes), at most 256 and at
// least 1 (a single recording longer than the budget is still prepared alone).
size_t PreparedAudioChunkClips(int64_t samples, const PreparedAudioSpec& spec, uint64_t budget);

// Clips done of total; return false to stop.
using PreparedAudioProgress = std::function<bool(size_t done, size_t total)>;

struct PreparedAudioResult {
    std::shared_ptr<const PreparedAudioSet> set;  // nullptr: see error
    bool from_cache = false;
    size_t decoded = 0;    // recordings decoded by this call (0 when from the cache)
    double seconds = 0.0;  // preparing time (0 when from the cache)
    std::string error;     // "stopped" when `progress` stopped it
};

// The set of `entry` at `spec`, on the calling thread's ArrayFire device:
// opened from cache/audio when it is there and whole, otherwise made there in
// chunks (each recording decoded once on `threads` threads, 0: every core;
// resampling and the features on the device) and opened. A set another run
// writes at the same time is fine: each writes its own temporary file, and the
// one renamed last is the file both read afterwards (equal, as both come from
// the same recordings on the same device). The folder keeps files for 30 days
// and at most 10 GB.
PreparedAudioResult PrepareAudioSet(const DataRegistry::AudioDatasetEntry& entry, const PreparedAudioSpec& spec,
                                    int threads = 0, const PreparedAudioProgress& progress = {});

// Applies the cache rules to cache/audio (AudioCacheRules: the manifests by
// themselves, the prepared sets among themselves keeping the most recently
// used); an open set stays.
void PruneAudioCache(const std::filesystem::path& folder);

}  // namespace cyxwiz
