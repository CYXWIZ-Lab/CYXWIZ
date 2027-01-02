#include "audio_clip_list.h"

#include "audio_formats.h"
#include "datasets/class_order.h"
#include "path_text.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;

// The delimiter the header line holds most of: comma, semicolon, tab or pipe.
char DetectDelimiter(const std::string& header) {
    char best = ',';
    for (const char c : {';', '\t', '|'})
        if (std::count(header.begin(), header.end(), c) > std::count(header.begin(), header.end(), best)) best = c;
    return best;
}

// One physical line. Quoted fields may hold the delimiter and a doubled quote
// for one; a quoted field over several lines gives short rows. `quote` '\0':
// quotes are ordinary text.
std::vector<std::string> ParseCsvLine(const std::string& line, char delimiter, char quote = '"') {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quote != '\0' && c == quote) {
            if (quoted && i + 1 < line.size() && line[i + 1] == quote) {
                field += quote;
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (c == delimiter && !quoted) {
            fields.push_back(std::move(field));
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(std::move(field));
    return fields;
}

void Trim(std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return text.clear();
    text = text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// A line of a table of recordings with its line end ("\r" of CRLF) taken off, and nothing else: a tab at either end is an empty cell of
// a tab-separated file (the cells are trimmed one by one). False when the
// line holds nothing but blanks, a line the readers skip.
bool CsvLineHasCells(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line.find_first_not_of(" \t\r\n") != std::string::npos;
}

// `file` inside the folder; one on another drive (a CSV can name it): whole.
std::string NameIn(const fs::path& folder, const fs::path& file) {
    const fs::path inside = file.lexically_relative(folder);
    return GenericPathText(inside.empty() ? file : inside);
}

// The clip of a file in the folder, with its size and write time as a file
// opened now has them (a directory listing's can be older).
AudioClip ClipOf(const fs::path& folder, fs::path file, int label) {
    AudioClip clip;
    clip.name = NameIn(folder, file);
    clip.label = label;
    std::error_code size_error, time_error;
    const auto bytes = fs::file_size(file, size_error);
    const auto written = fs::last_write_time(file, time_error);
    if (!size_error) clip.bytes = static_cast<uint64_t>(bytes);
    if (!time_error) clip.modified = static_cast<int64_t>(written.time_since_epoch().count());
    const auto* format = audio_formats::Find(PathText(file.extension()));
    if (!format || !format->read)
        clip.unusable = (format ? std::string(format->name) + " files are" : std::string("this type of file is")) +
                        " not read (" + audio_formats::ReadFormatsText() + " are)";
    clip.path = std::move(file);
    return clip;
}

// Every audio file under `folder`, by its path inside it with "/" separators,
// so the order is the same on every platform.
std::vector<fs::path> AudioFilesUnder(const fs::path& folder) {
    std::vector<std::pair<std::string, fs::path>> found;
    for (const auto& entry : fs::recursive_directory_iterator(folder, fs::directory_options::skip_permission_denied))
        if (entry.is_regular_file() && audio_formats::IsAudioExtension(PathText(entry.path().extension())))
            found.emplace_back(GenericPathText(entry.path().lexically_relative(folder)), entry.path());
    std::sort(found.begin(), found.end());
    std::vector<fs::path> files;
    files.reserve(found.size());
    for (auto& [name, path] : found) files.push_back(std::move(path));
    return files;
}

void ListClassFolders(const fs::path& folder, AudioClipList& list) {
    std::map<std::string, fs::path> folders;
    for (const auto& entry : fs::directory_iterator(folder)) {
        const std::string name = PathText(entry.path().filename());
        if (entry.is_directory() && name.front() != '.') folders.emplace(name, entry.path());  // not .git and the like
    }
    for (const auto& [name, path] : folders) list.class_names.push_back(name);
    SortClassNames(list.class_names);
    for (size_t c = 0; c < list.class_names.size(); ++c)
        for (auto& file : AudioFilesUnder(folders.at(list.class_names[c])))
            list.clips.push_back(ClipOf(folder, std::move(file), static_cast<int>(c)));
}

// The header names a file column is found by.
const std::vector<std::string> kFileColumnNames = {"filename", "file_name", "file", "path", "audio_path",
                                                   "audio_file", "audio", "wav", "id", "name",
                                                   "call_id", "clip_id", "utterance_id"};

// The column `wanted` names, or, with none named, the first of `known` the
// header has, or `fallback`.
// `source` names the file in the message ("Labels CSV 'x.csv'").
size_t FindColumn(const std::vector<std::string>& header, const std::string& wanted, const char* what,
                  const std::vector<std::string>& known, size_t fallback, const std::string& source) {
    if (!wanted.empty()) {
        const auto it = std::find(header.begin(), header.end(), wanted);
        if (it != header.end()) return static_cast<size_t>(it - header.begin());
        // Reading another column in its place would attach other labels.
        std::string have;
        for (const auto& name : header) have += (have.empty() ? "" : ", ") + name;
        throw std::runtime_error(source + ": the " + what + " column '" + wanted + "' is not in the header (" + have +
                                 ")");
    }
    for (const auto& name : known) {
        for (size_t i = 0; i < header.size(); ++i) {
            std::string lower = header[i];
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lower == name) return i;
        }
    }
    return fallback;
}

// Each file's first row, by its resolved path, with the cells that say what
// the file is (its label, group, ...): a file listed twice would be two rows,
// and could land in Train and in Test. A later row with the same cells is
// left out, saying where the first is; with another value in any of them the
// CSV is refused, naming the cell and both lines (up to three examples).
class FirstRows {
public:
    explicit FirstRows(std::vector<std::string> cell_names) : names_(std::move(cell_names)) {}

    // True: the file's first row. False: a later one; `listed_again` is then
    // its reason to be unusable, or empty when its cells differ (counted).
    bool Add(const std::string& file, const std::string& shown, size_t line, std::vector<std::string> cells,
             std::string& listed_again) {
        listed_again.clear();
        const auto first = rows_.find(file);
        if (first == rows_.end()) {
            rows_.emplace(file, Row{line, std::move(cells)});
            return true;
        }
        const Row& was = first->second;
        const std::vector<std::string>& now = cells;
        size_t differ = 0;
        while (differ < names_.size() && was.cells[differ] == now[differ]) ++differ;
        if (differ == names_.size()) {
            listed_again = "listed again on line " + std::to_string(line) + "; its first row (line " +
                           std::to_string(was.line) + ") is used";
        } else if (++conflicts_ <= 3) {
            examples_ += (examples_.empty() ? "'" : "; '") + shown + "' (" + names_[differ] + " on line " +
                         std::to_string(was.line) + ": " + was.cells[differ] + ", on line " + std::to_string(line) +
                         ": " + now[differ] + ")";
        }
        return false;
    }

    // `source` names the file ("Labels CSV 'x.csv'").
    void ThrowIfConflicting(const std::string& source) const {
        if (conflicts_ == 0) return;
        throw std::runtime_error(source + ": " + std::to_string(conflicts_) +
                                 " row(s) give a file another value than its first row, e.g. " + examples_ +
                                 ". Give each file one row in the CSV.");
    }

private:
    struct Row {
        size_t line = 0;
        std::vector<std::string> cells;
    };
    std::vector<std::string> names_;
    std::map<std::string, Row> rows_;
    size_t conflicts_ = 0;
    std::string examples_;
};

void ListCsvRows(const fs::path& folder, const DataRegistry::AudioDatasetEntry& entry, AudioClipList& list) {
    const std::string csv = PathText(entry.csv_path);
    const std::string source = "Labels CSV '" + csv + "'";
    std::ifstream file(entry.csv_path);
    if (!file.is_open()) throw std::runtime_error(source + " cannot be opened");
    std::string line;
    size_t line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);
        if (CsvLineHasCells(line)) break;
        line.clear();
    }
    if (line.empty()) throw std::runtime_error("Labels CSV '" + csv + "' is empty");

    const char delimiter = DetectDelimiter(line);
    std::vector<std::string> header = ParseCsvLine(line, delimiter);
    for (auto& name : header) Trim(name);
    const size_t name_column = FindColumn(header, entry.filename_col, "file name", kFileColumnNames, 0, source);
    const size_t label_column = FindColumn(header, entry.label_col, "label",
                                           {"label", "labels", "class", "class_name", "category", "categories", "target",
                                            "y", "emotion", "sentiment", "intent", "diagnosis"},
                                           std::min<size_t>(1, header.size() - 1), source);
    // The group column only when named: a column picked by its name could
    // join rows that are not one speaker.
    const size_t group_column =
        entry.group_col.empty() ? header.size() : FindColumn(header, entry.group_col, "group", {}, 0, source);
    list.group_column = entry.group_col;

    AudioFileFinder finder(folder);
    std::vector<std::string> label_of;  // each clip's label text
    size_t ambiguous = 0;
    std::string ambiguous_examples;
    std::vector<std::string> cell_names = {"label"};
    if (group_column < header.size()) cell_names.push_back(entry.group_col);
    FirstRows first_rows(cell_names);
    // `fits`: the files its name can mean, when the reason is another one.
    const auto unusable = [&](std::string name, const std::string& why, const std::vector<fs::path>& fits = {}) {
        AudioClip clip;
        clip.name = std::move(name);
        clip.unusable = why;
        if (fits.size() == 1) list.file_of.emplace(list.clips.size(), NameIn(folder, fits.front()));
        list.clips.push_back(std::move(clip));
        label_of.emplace_back();
    };
    while (std::getline(file, line)) {
        ++line_number;
        if (!CsvLineHasCells(line)) continue;
        std::vector<std::string> row = ParseCsvLine(line, delimiter);
        row.resize(std::max(row.size(), header.size()));
        std::string& name = row[name_column];
        std::string& label = row[label_column];
        Trim(name);
        Trim(label);
        if (name.empty() || label.empty()) {
            if (name.empty()) unusable("line " + std::to_string(line_number) + " of the labels CSV", "the row gives no file name");
            else unusable(name, "the row gives no label", finder.Find(name));
            continue;
        }
        std::string group;
        if (group_column < header.size()) {
            group = row[group_column];
            Trim(group);
            // Left in, it would be in no group and could share a speaker
            // with rows in another part.
            if (group.empty()) {
                unusable(name, "the row gives no " + entry.group_col + " (the group column)", finder.Find(name));
                continue;
            }
        }
        const std::vector<fs::path> fits = finder.Find(name);
        if (fits.size() > 1) {
            // Picking one would attach the label to another recording.
            if (++ambiguous <= 3)
                ambiguous_examples += (ambiguous_examples.empty() ? "" : "; ") + finder.Several(name, fits);
            continue;
        }
        if (fits.empty()) {
            unusable(name, "the file is not in the audio folder");
            continue;
        }
        std::error_code ec;
        fs::path resolved = fs::weakly_canonical(fits.front(), ec);
        if (ec) resolved = fits.front().lexically_normal();
        std::vector<std::string> cells = {label};
        if (group_column < header.size()) cells.push_back(group);
        std::string listed_again;
        if (!first_rows.Add(GenericPathText(resolved), NameIn(folder, fits.front()), line_number, std::move(cells),
                            listed_again)) {
            if (!listed_again.empty()) unusable(name, listed_again, fits);
            continue;
        }
        list.clips.push_back(ClipOf(folder, fits.front(), -1));
        list.clips.back().group = std::move(group);
        label_of.push_back(label);
    }
    if (ambiguous > 0)
        throw std::runtime_error("Labels CSV '" + csv + "': " + std::to_string(ambiguous) +
                                 " row(s) fit more than one audio file, e.g. " + ambiguous_examples +
                                 ". Write each file's path relative to the audio folder in the CSV.");
    first_rows.ThrowIfConflicting(source);
    // Classes in the order class folders give them, not the rows': the same
    // labels are the same class indices in both layouts.
    for (const auto& label : label_of)
        if (!label.empty()) list.class_names.push_back(label);
    std::sort(list.class_names.begin(), list.class_names.end());
    list.class_names.erase(std::unique(list.class_names.begin(), list.class_names.end()), list.class_names.end());
    SortClassNames(list.class_names);
    std::map<std::string, int> class_of;
    for (size_t c = 0; c < list.class_names.size(); ++c) class_of[list.class_names[c]] = static_cast<int>(c);
    for (size_t i = 0; i < list.clips.size(); ++i)
        if (!label_of[i].empty()) list.clips[i].label = class_of.at(label_of[i]);
}

// The first line of a table of recordings with cells, read in binary (a BOM
// skipped, a UTF-16 file refused); `line_number` its line. Throws with the
// reason when there is none or it is not UTF-8.
std::string PairedFirstLine(std::istream& file, const std::string& source, size_t& line_number) {
    std::string line;
    line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        if (line_number == 1) {
            // Its line ends and cells would be read as other characters.
            if (line.rfind("\xFF\xFE", 0) == 0 || line.rfind("\xFE\xFF", 0) == 0 || line.find('\0') != std::string::npos)
                throw std::runtime_error(source + " is UTF-16 text: save the file as UTF-8");
            if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);
        }
        if (CsvLineHasCells(line)) break;
        line.clear();
    }
    if (line.empty()) throw std::runtime_error(source + " is empty");
    if (!IsUtf8(line)) throw std::runtime_error(source + " is not UTF-8 text: save the file as UTF-8");
    return line;
}

// The header of a table of recordings: its names trimmed, or "column 1", ...
std::vector<std::string> PairedHeader(const std::string& line, char delimiter, bool has_header, char quote) {
    std::vector<std::string> header = ParseCsvLine(line, delimiter, quote);
    for (size_t i = 0; i < header.size(); ++i) {
        if (has_header) Trim(header[i]);
        else header[i] = "column " + std::to_string(i + 1);
    }
    return header;
}

const std::vector<std::string>& ColumnNamesOf(PairedSpeechRole role) {
    static const std::vector<std::string> kText = {"text", "transcript", "transcription", "normalized_text", "sentence"};
    static const std::vector<std::string> kSpeaker = {"speaker", "speaker_id", "voice"};
    static const std::vector<std::string> kDurations = {"durations"};
    static const std::vector<std::string> kNone;
    switch (role) {
        case PairedSpeechRole::Audio: return kFileColumnNames;
        case PairedSpeechRole::Text: return kText;
        case PairedSpeechRole::Speaker: return kSpeaker;
        case PairedSpeechRole::Durations: return kDurations;
        case PairedSpeechRole::Group: return kNone;
    }
    return kNone;
}

}  // namespace

int FindPairedSpeechColumn(const std::vector<std::string>& columns, PairedSpeechRole role, const std::string& picked) {
    if (!picked.empty()) {
        const auto it = std::find(columns.begin(), columns.end(), picked);
        return it == columns.end() ? -1 : static_cast<int>(it - columns.begin());
    }
    const size_t none = columns.size();
    const size_t found = FindColumn(columns, {}, "", ColumnNamesOf(role),
                                    role == PairedSpeechRole::Audio && !columns.empty() ? 0 : none, {});
    return found == none ? -1 : static_cast<int>(found);
}

PairedSpeechHead ReadPairedSpeechHead(const std::filesystem::path& path, char delimiter, bool has_header, char quote,
                                      size_t rows) {
    PairedSpeechHead head;
    try {
        const std::string source = "The file";
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) throw std::runtime_error(source + " cannot be opened");
        size_t line_number = 0;
        const std::string line = PairedFirstLine(file, source, line_number);
        head.first_line = line;
        head.delimiter = delimiter != '\0' ? delimiter : DetectDelimiter(line);
        head.columns = PairedHeader(line, head.delimiter, has_header, quote);
        if (!has_header) head.rows.push_back(ParseCsvLine(line, head.delimiter, quote));
        std::string next;
        while (head.rows.size() < rows && std::getline(file, next))
            if (CsvLineHasCells(next)) head.rows.push_back(ParseCsvLine(next, head.delimiter, quote));
        for (auto& row : head.rows)
            for (auto& cell : row) Trim(cell);
    } catch (const std::exception& e) {
        head.error = e.what();
    }
    return head;
}

std::vector<fs::path> AudioFileFinder::Find(const std::string& name) {
    std::vector<fs::path> fits = Candidates(name);
    // a.wav beside a.m4a: the row means the one that is read.
    const auto read = [](const fs::path& file) { return audio_formats::IsReadExtension(PathText(file.extension())); };
    if (fits.size() > 1 && std::any_of(fits.begin(), fits.end(), read))
        fits.erase(std::remove_if(fits.begin(), fits.end(), [&](const fs::path& f) { return !read(f); }), fits.end());
    return fits;
}

std::vector<fs::path> AudioFileFinder::Candidates(const std::string& name) {
    const fs::path direct = folder_ / PathFromText(name);
    std::error_code ec;
    if (fs::is_regular_file(direct, ec)) return {direct};
    std::vector<fs::path> fits;
    for (const auto& format : audio_formats::kFormats) {
        fs::path with_extension = direct;
        with_extension += std::string(format.extension);
        if (fs::is_regular_file(with_extension, ec)) fits.push_back(with_extension);
    }
    if (!fits.empty()) return fits;
    if (!by_name_) {
        by_name_.emplace();
        if (fs::is_directory(folder_, ec))
            for (const auto& file : AudioFilesUnder(folder_)) {
                (*by_name_)[PathText(file.filename())].push_back(file);
                (*by_name_)[PathText(file.stem())].push_back(file);
            }
    }
    const auto it = by_name_->find(name);
    return it == by_name_->end() ? std::vector<fs::path>{} : it->second;
}

std::string AudioFileFinder::Several(const std::string& name, const std::vector<fs::path>& fits) const {
    std::string text = "'" + name + "' (";
    for (size_t i = 0; i < fits.size() && i < 3; ++i)
        text += (i ? ", " : "") + GenericPathText(fits[i].lexically_relative(folder_));
    return text + (fits.size() > 3 ? ", ...)" : ")");
}

AudioClipList ListAudioClips(const DataRegistry::AudioDatasetEntry& entry) {
    AudioClipList list;
    if (!entry.files.empty()) {
        list.class_names = {"audio"};
        // Named inside the folder, when they have one: a project that moved is the same set.
        const fs::path folder = entry.folder_path.empty() ? fs::path() : fs::absolute(entry.folder_path);
        for (const fs::path& file : entry.files) {
            std::error_code missing;
            if (!fs::is_regular_file(file, missing))
                throw std::runtime_error("no recording at '" + PathText(file) + "'");
            list.clips.push_back(ClipOf(folder, fs::absolute(file), 0));
        }
        return list;
    }
    const fs::path& folder = entry.folder_path;
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) throw std::runtime_error("no audio folder at '" + PathText(folder) + "'");
    if (!entry.csv_path.empty()) {
        ListCsvRows(folder, entry, list);
    } else if (entry.labeled_subdirs) {
        ListClassFolders(folder, list);
    } else {
        list.class_names = {"audio"};
        for (auto& file : AudioFilesUnder(folder)) list.clips.push_back(ClipOf(folder, std::move(file), 0));
    }
    if (list.clips.empty())
        throw std::runtime_error("no audio file (" + audio_formats::ReadFormatsText() + ") in '" + PathText(folder) + "'");
    return list;
}

}  // namespace cyxwiz
