#pragma once

// The clips of an audio Data Input: class folders, a flat folder with a labels
// CSV, or a flat folder without labels; or the recordings an entry names. Lists files only; no audio is read.

#include "data_parts.h"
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
    // Paired speech: the row's transcript (trimmed, its case as written), its
    // speaker and durations (when those columns are read).
    std::string text;
    std::string speaker;
    std::vector<double> durations;
    size_t line = 0;  // paired speech: the row's line in the file, for messages
};

struct AudioClipList {
    std::vector<AudioClip> clips;
    std::vector<std::string> class_names;  // UTF-8, SortClassNames order
    std::string group_column;              // the labels CSV's group column; empty: none
    bool paired = false;                   // a paired speech file (text, speaker, durations)
    RecordingColumns columns;              // paired: the file's columns that were read, by what they hold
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
//
// A paired speech file (entry.paired): its rows in order, each a recording
// (a path relative to the file's folder, found as a labels CSV's are) with its
// text, and its speaker, group and durations when those columns are read; no
// classes. A row is unusable, with "line N: " and the reason, when it has too
// few or too many fields, no file, no text, an empty speaker or group cell,
// cells that are not UTF-8, durations that are not numbers of 0 or more (whole
// ones in frames) or not one per character. Also thrown: a UTF-16 file, no text column, one
// file given another text, speaker, group or durations on a later line.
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

// What a paired speech file's column gives, and the header names it is found
// by when none is picked (lower case): Audio (filename, file, path, ...; the
// first column when none is named), Text (text, transcript, transcription,
// normalized_text, sentence), Speaker (speaker, speaker_id, voice), Durations
// (durations); a Group column only when picked.
enum class PairedSpeechRole { Audio, Text, Speaker, Durations, Group };
const std::vector<std::string>& PairedSpeechColumnNames(PairedSpeechRole role);
// The column of `columns` the role is read from, as ListAudioClips finds it:
// `picked` when given (-1 when the file has no such column), else the first
// named as above; -1: none.
int FindPairedSpeechColumn(const std::vector<std::string>& columns, PairedSpeechRole role, const std::string& picked);

// What keeps a paired speech row out, read from its `unusable` reason:
// Unreadable (not UTF-8, the wrong number of fields, no file named), Audio
// (the file is not there, or does not decode at the rate asked), EmptyText,
// NoSpeaker, NoGroup (an empty cell of a column that is read), Durations, or
// ListedAgain (the same file on an earlier line); None: the row is usable.
enum class PairedSpeechProblem { None, Unreadable, Audio, EmptyText, NoSpeaker, NoGroup, Durations, ListedAgain };
PairedSpeechProblem PairedSpeechProblemOf(const std::string& unusable);

// The start of a paired speech file as ListAudioClips reads it, for the Data
// Input's column pickers and first rows: the delimiter (`delimiter` '\0': the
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
