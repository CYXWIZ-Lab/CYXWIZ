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
    // Paired speech: the row's transcript (trimmed, its case as written), its
    // speaker and durations (when those columns are read).
    std::string text;
    std::string speaker;
    std::vector<int32_t> durations;
    size_t line = 0;  // paired speech: the row's line in the file, for messages
};

struct AudioClipList {
    std::vector<AudioClip> clips;
    std::vector<std::string> class_names;  // UTF-8, SortClassNames order
    std::string group_column;              // the labels CSV's group column; empty: none
    bool paired = false;                   // a paired speech file (text, speaker, durations)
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
//
// A paired speech file (entry.paired): its rows in order, each a recording
// (a path relative to the file's folder, found as a labels CSV's are) with its
// text, and its speaker, group and durations when those columns are read; no
// classes. A row is unusable, with "line N: " and the reason, when it has too
// few or too many fields, no file, no text, an empty speaker or group cell,
// cells that are not UTF-8, durations that are not whole numbers of 0 or more
// or not one per character. Also thrown: a UTF-16 file, no text column, one
// file given another text, speaker, group or durations on a later line.
AudioClipList ListAudioClips(const DataRegistry::AudioDatasetEntry& entry);

}  // namespace cyxwiz
