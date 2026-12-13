#include "audio_clip_list.h"

#include "audio_formats.h"
#include "datasets/class_order.h"
#include "path_text.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;

// The delimiter the header line holds most of: comma, semicolon or tab.
char DetectDelimiter(const std::string& header) {
    char best = ',';
    for (const char c : {';', '\t'})
        if (std::count(header.begin(), header.end(), c) > std::count(header.begin(), header.end(), best)) best = c;
    return best;
}

// One physical line. Quoted fields may hold the delimiter and "" for a quote; a
// quoted field over several lines gives short rows, which the caller skips.
std::vector<std::string> ParseCsvLine(const std::string& line, char delimiter) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                field += '"';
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

bool IsReadAudioFile(const fs::path& file) {
    return audio_formats::IsReadExtension(PathText(file.extension()));
}

// Every audio file under `folder`, by its path inside it with "/" separators,
// so the order is the same on every platform.
std::vector<fs::path> AudioFilesUnder(const fs::path& folder) {
    std::vector<std::pair<std::string, fs::path>> found;
    for (const auto& entry : fs::recursive_directory_iterator(folder, fs::directory_options::skip_permission_denied))
        if (entry.is_regular_file() && IsReadAudioFile(entry.path()))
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
    for (size_t c = 0; c < list.class_names.size(); ++c) {
        for (auto& file : AudioFilesUnder(folders.at(list.class_names[c]))) {
            list.files.push_back(std::move(file));
            list.labels.push_back(static_cast<int>(c));
        }
    }
}

// The column `wanted` names, or, with none named, the first of `known` the
// header has, or `fallback`.
size_t FindColumn(const std::vector<std::string>& header, const std::string& wanted, const char* what,
                  const std::vector<std::string>& known, size_t fallback, const std::string& csv) {
    if (!wanted.empty()) {
        const auto it = std::find(header.begin(), header.end(), wanted);
        if (it != header.end()) return static_cast<size_t>(it - header.begin());
        // Reading another column in its place would attach other labels.
        std::string have;
        for (const auto& name : header) have += (have.empty() ? "" : ", ") + name;
        throw std::runtime_error("Labels CSV '" + csv + "': the " + what + " column '" + wanted +
                                 "' is not in the header (" + have + ")");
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

// The files a CSV name can mean, best rule first: the path relative to the
// audio folder, that path without its extension, the bare name or stem.
class ClipResolver {
public:
    explicit ClipResolver(const fs::path& folder) : folder_(folder) {
        for (const auto& file : AudioFilesUnder(folder)) {
            by_name_[PathText(file.filename())].push_back(file);
            by_name_[PathText(file.stem())].push_back(file);
        }
    }

    std::vector<fs::path> Find(const std::string& name) const {
        const fs::path direct = folder_ / PathFromText(name);
        std::error_code ec;
        if (fs::is_regular_file(direct, ec)) return {direct};
        std::vector<fs::path> fits;
        for (const auto& format : audio_formats::kFormats) {
            fs::path with_extension = direct;
            with_extension += std::string(format.extension);
            if (format.read && fs::is_regular_file(with_extension, ec)) fits.push_back(with_extension);
        }
        if (!fits.empty()) return fits;
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? std::vector<fs::path>{} : it->second;
    }

private:
    fs::path folder_;
    std::map<std::string, std::vector<fs::path>> by_name_;
};

void ListCsvRows(const fs::path& folder, const DataRegistry::AudioDatasetEntry& entry, AudioClipList& list) {
    const std::string csv = PathText(entry.csv_path);
    std::ifstream file(entry.csv_path);
    if (!file.is_open()) throw std::runtime_error("Labels CSV '" + csv + "' cannot be opened");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);
        Trim(line);
        if (!line.empty()) break;
    }
    if (line.empty()) throw std::runtime_error("Labels CSV '" + csv + "' is empty");

    const char delimiter = DetectDelimiter(line);
    std::vector<std::string> header = ParseCsvLine(line, delimiter);
    for (auto& name : header) Trim(name);
    const size_t name_column = FindColumn(header, entry.filename_col, "file name",
                                          {"filename", "file_name", "file", "path", "audio_path", "audio_file", "audio",
                                           "wav", "id", "name", "call_id", "clip_id", "utterance_id"},
                                          0, csv);
    const size_t label_column = FindColumn(header, entry.label_col, "label",
                                           {"label", "labels", "class", "class_name", "category", "categories", "target",
                                            "y", "emotion", "sentiment", "intent", "diagnosis"},
                                           std::min<size_t>(1, header.size() - 1), csv);

    const ClipResolver resolver(folder);
    std::map<std::string, int> class_of;  // label text -> index, in the order the CSV gives them
    size_t rows = 0, incomplete = 0, missing = 0, ambiguous = 0;
    std::string ambiguous_examples;
    while (std::getline(file, line)) {
        Trim(line);
        if (line.empty()) continue;
        ++rows;
        std::vector<std::string> row = ParseCsvLine(line, delimiter);
        if (row.size() <= std::max(name_column, label_column)) {
            ++incomplete;
            continue;
        }
        std::string& name = row[name_column];
        std::string& label = row[label_column];
        Trim(name);
        Trim(label);
        if (name.empty() || label.empty()) {
            ++incomplete;
            continue;
        }
        const std::vector<fs::path> fits = resolver.Find(name);
        if (fits.size() > 1) {
            // Picking one would attach the label to another recording.
            if (++ambiguous <= 3) {
                ambiguous_examples += (ambiguous_examples.empty() ? "'" : "; '") + name + "' (";
                for (size_t i = 0; i < fits.size() && i < 3; ++i)
                    ambiguous_examples += (i ? ", " : "") + GenericPathText(fits[i].lexically_relative(folder));
                ambiguous_examples += fits.size() > 3 ? ", ...)" : ")";
            }
            continue;
        }
        if (fits.empty()) {
            ++missing;
            continue;
        }
        const auto [it, added] = class_of.emplace(label, static_cast<int>(class_of.size()));
        if (added) list.class_names.push_back(label);
        list.files.push_back(fits.front());
        list.labels.push_back(it->second);
    }
    if (ambiguous > 0)
        throw std::runtime_error("Labels CSV '" + csv + "': " + std::to_string(ambiguous) +
                                 " row(s) fit more than one audio file, e.g. " + ambiguous_examples +
                                 ". Write each file's path relative to the audio folder in the CSV.");
    if (incomplete + missing > 0)
        spdlog::warn("Labels CSV '{}': {} of {} rows left out ({} without a file name or a label, {} naming a file that "
                     "is not in the folder)", csv, incomplete + missing, rows, incomplete, missing);
}

}  // namespace

AudioClipList ListAudioClips(const DataRegistry::AudioDatasetEntry& entry) {
    const fs::path& folder = entry.folder_path;
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) throw std::runtime_error("no audio folder at '" + PathText(folder) + "'");
    AudioClipList list;
    if (!entry.csv_path.empty()) {
        ListCsvRows(folder, entry, list);
    } else if (entry.labeled_subdirs) {
        ListClassFolders(folder, list);
    } else {
        list.class_names = {"audio"};
        list.files = AudioFilesUnder(folder);
        list.labels.assign(list.files.size(), 0);
    }
    if (list.files.empty())
        throw std::runtime_error("no audio file the Engine reads (" + audio_formats::ReadFormatsText() + ") in '" +
                                 PathText(folder) + "'");
    return list;
}

}  // namespace cyxwiz
