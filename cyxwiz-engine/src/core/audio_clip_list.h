#pragma once

// The clips of an audio Data Input: class folders, a flat folder with a labels
// CSV, or a flat folder without labels; or the recordings an entry names. Lists files only; no audio is read.

#include "data_registry.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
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
    // The file, as `name` is written, of a clip that is unusable for another
    // reason (no label, listed again): its name can lack the folder and the extension.
    std::map<size_t, std::string> file_of;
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

// The sound file a cell names: the path relative to `folder`, that path without
// its extension, or the bare name or stem of a file anywhere under it. The
// folder is listed only when a name needs the last of these.
class AudioFileFinder {
public:
    explicit AudioFileFinder(std::filesystem::path folder) : folder_(std::move(folder)) {}

    // The files the name can mean, best rule first; of several the ones the
    // Engine reads. None: no such file.
    std::vector<std::filesystem::path> Find(const std::string& name);
    // "'a' (x/a.wav, y/a.wav)", for a name that means several.
    std::string Several(const std::string& name, const std::vector<std::filesystem::path>& fits) const;

private:
    std::vector<std::filesystem::path> Candidates(const std::string& name);

    std::filesystem::path folder_;
    std::optional<std::map<std::string, std::vector<std::filesystem::path>>> by_name_;
};

// What a column of a table of recordings gives, and the header names it is found
// by when none is picked (lower case): Audio (filename, file, path, ...; the
// first column when none is named), Text (text, transcript, transcription,
// normalized_text, sentence), Speaker (speaker, speaker_id, voice), Durations
// (durations); a Group column only when picked.
enum class PairedSpeechRole { Audio, Text, Speaker, Durations, Group };
// The column of `columns` the role is read from: `picked` when given (-1 when the file has no such column), else the first
// named as above; -1: none.
int FindPairedSpeechColumn(const std::vector<std::string>& columns, PairedSpeechRole role, const std::string& picked);

// The start of a table of recordings, for what an old graph's columns are and
// for the columns of a labels CSV: the delimiter (`delimiter` '\0': the
// first line's most common of , ; tab |), the columns (the header's names, or
// "column 1", ... without one), up to `rows` rows of trimmed cells, and the
// first line as written. `error`: why it cannot be read (not there, empty,
// UTF-16, not UTF-8).
struct PairedSpeechHead {
    std::string first_line;
    char delimiter = ',';
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
    std::string error;
};
PairedSpeechHead ReadPairedSpeechHead(const std::filesystem::path& path, char delimiter, bool has_header, char quote,
                                      size_t rows);

}  // namespace cyxwiz
