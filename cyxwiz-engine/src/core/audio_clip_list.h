#pragma once

// The clips of an audio Data Input: class folders, a flat folder with a labels
// CSV, or a flat folder without labels. Lists files only; no audio is read.

#include "data_registry.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz {

struct AudioClip {
    std::filesystem::path path;
    std::string name;      // inside the audio folder, "/" separators, UTF-8 (a CSV row without a file: its text)
    int label = -1;        // class index; -1: none
    uint64_t bytes = 0;    // the file's size and write time
    int64_t modified = 0;  // (its clock's own count: compared, never shown)
    std::string unusable;  // why the row cannot be a clip, when the listing can tell; else empty
    std::string group;     // its cell of the group column (a labels CSV with one); else empty
};

struct AudioClipList {
    std::vector<AudioClip> clips;
    std::vector<std::string> class_names;  // UTF-8, SortClassNames order
    std::string group_column;              // the labels CSV's group column; empty: none
};

// Class folders: classes in order, each one's files by path. A labels CSV: its
// rows in order, the classes those of the rows whose file is there. A row names
// a file relative to the audio folder first (with or without its extension),
// then by its bare name when one file has it. A row whose file is missing,
// without a name or a label, and a file of an audio type the Engine does not
// read are listed as unusable with the reason. With a group column (the
// entry's group_col, labels CSV only), each clip has its cell, and a row whose
// cell is empty is unusable. Throws with the reason: a folder or CSV that is
// missing, a named column that is not in the CSV's header, a name that fits
// several files (both named), nothing to list.
AudioClipList ListAudioClips(const DataRegistry::AudioDatasetEntry& entry);

}  // namespace cyxwiz
