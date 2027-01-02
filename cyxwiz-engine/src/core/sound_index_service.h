#pragma once

// Builds the sound index of an audio dataset, or of a table whose rows name
// recordings, on a background task after it loads, keeps it for Explore, and
// registers its table as DataRegistry::ImageIndexName(name). Training never
// waits for it.

#include "data_registry.h"
#include "image_index_service.h"  // ImageIndexStatus
#include "sound_index.h"

#include <memory>
#include <optional>
#include <string>

namespace gui {
struct MLNode;
}

namespace cyxwiz {

// Starts (or restarts) the index of `dataset`, loaded as `entry`; a build still
// running for it is stopped, and the table of other recordings goes. `again`:
// reads every file, whatever the project kept of it. `heard`: what their check
// just found (LoadAudioManifest).
void BuildSoundIndexInBackground(const std::string& dataset, const DataRegistry::AudioDatasetEntry& entry,
                                 bool again = false, std::shared_ptr<HeardSounds> heard = nullptr);

// The index of the recordings that the rows of the table `dataset` name; it goes
// when the table does, or is loaded again.
void BuildSoundIndexInBackground(const std::string& dataset, const TableSounds& sounds, bool again = false);

// After a load of `dataset`, or a change of how its Data Input `data_input`
// reads it: indexes the sounds that a column of the table names, of several such
// columns in use the first one's, or lets go of its index when none is in use
// now. Looks for the column on a task, so it waits for nothing. Nothing starts
// for a dataset that is no table in memory, nor while the same recordings are
// being indexed, or are and every one could be read.
void IndexSoundsOfTable(const std::string& dataset, const gui::MLNode& data_input);

// Starts the index of `dataset` again, of the same recordings.
void BuildSoundIndexAgain(const std::string& dataset);

// Stops the build of `dataset`; what it has read is kept for the next one.
void StopSoundIndex(const std::string& dataset);

ImageIndexStatus GetSoundIndexStatus(const std::string& dataset);

// The finished index; null while there is none.
std::shared_ptr<const SoundIndex> GetSoundIndex(const std::string& dataset);

// Whether `dataset` is a set of recordings, or a table whose recordings are
// indexed, or were asked to be.
bool HasRecordings(const std::string& dataset);
// The column of the table `dataset` whose recordings are indexed; empty: none
// is, or it is a set of recordings.
std::string SoundColumnOf(const std::string& dataset);
// The recordings as a run reads them; none for a table whose index is not made.
std::optional<DataRegistry::AudioDatasetEntry> RecordingsOf(const std::string& dataset);

// Stops the builds and lets go of the indexes of datasets no longer loaded.
void ReleaseSoundIndexesOfUnloadedSets();

}  // namespace cyxwiz
