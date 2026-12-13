#pragma once

// The clips of an audio Data Input: class folders, a flat folder with a labels
// CSV, or a flat folder without labels. Lists files only; no audio is read.

#include "data_registry.h"

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz {

struct AudioClipList {
    std::vector<std::filesystem::path> files;
    std::vector<int> labels;               // class index per file
    std::vector<std::string> class_names;  // UTF-8
};

// Class folders: classes in SortClassNames order, each one's files by path.
// A labels CSV: its rows in order. A row names a file relative to the audio
// folder first (with or without its extension), then by its bare name when one
// file has it. Throws with the reason: a folder or CSV that is missing, a named
// column that is not in the CSV's header, a name that fits several files (both
// named), no clip found.
AudioClipList ListAudioClips(const DataRegistry::AudioDatasetEntry& entry);

}  // namespace cyxwiz
