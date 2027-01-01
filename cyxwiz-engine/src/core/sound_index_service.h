#pragma once

// Builds the sound index of an audio dataset, or of a table whose rows name
// recordings, on a background task after it loads, keeps it for Explore, and
// registers its table as DataRegistry::ImageIndexName(name). Training never
// waits for it.

#include "data_registry.h"
#include "image_index_service.h"  // ImageIndexStatus
#include "sound_index.h"

#include <memory>
#include <string>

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

// Stops the build of `dataset`; what it has read is kept for the next one.
void StopSoundIndex(const std::string& dataset);

ImageIndexStatus GetSoundIndexStatus(const std::string& dataset);

// The finished index; null while there is none.
std::shared_ptr<const SoundIndex> GetSoundIndex(const std::string& dataset);

// Stops the builds and lets go of the indexes of datasets no longer loaded.
void ReleaseSoundIndexesOfUnloadedSets();

}  // namespace cyxwiz
