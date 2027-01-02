#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>

namespace cyxwiz {

inline std::string NormalizeDataInputFormat(std::string value) {
    const auto begin = std::find_if_not(
        value.begin(), value.end(),
        [](unsigned char c) { return std::isspace(c); });
    const auto end = std::find_if_not(
        value.rbegin(), value.rend(),
        [](unsigned char c) { return std::isspace(c); }).base();
    value = begin < end ? std::string(begin, end) : std::string{};
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value.empty() ? "auto" : value;
}

// Data Input originally persisted its format as `type`; current nodes use
// `file_type`. During migration a graph can legitimately contain `auto` in
// one alias and a detected concrete format in the other. A concrete value is
// authoritative over `auto`, while two different concrete formats remain a
// real configuration error.
inline bool ResolveDataInputFormatAliases(
    const std::map<std::string, std::string>& parameters,
    std::string& format,
    std::string& error) {
    const auto legacy = parameters.find("type");
    const auto canonical = parameters.find("file_type");
    const bool has_legacy =
        legacy != parameters.end() && !legacy->second.empty();
    const bool has_canonical =
        canonical != parameters.end() && !canonical->second.empty();

    const std::string legacy_value = has_legacy
        ? NormalizeDataInputFormat(legacy->second)
        : "auto";
    const std::string canonical_value = has_canonical
        ? NormalizeDataInputFormat(canonical->second)
        : "auto";

    if (legacy_value != "auto" && canonical_value != "auto" &&
        legacy_value != canonical_value) {
        error = "DataInput type and file_type disagree";
        return false;
    }

    format = canonical_value != "auto"
        ? canonical_value
        : legacy_value;
    error.clear();
    return true;
}

// Canonicalize only compatible aliases. Genuine concrete conflicts are left
// intact so runtime validation can fail closed with an actionable message.
inline bool MigrateDataInputFormatAliases(
    std::map<std::string, std::string>& parameters) {
    std::string format;
    std::string error;
    if (!ResolveDataInputFormatAliases(parameters, format, error)) {
        return false;
    }
    parameters["file_type"] = format;
    parameters.erase("type");
    return true;
}

// Where a Data Input's file or folder was downloaded from (TOFIX268): the
// provider's id ("kaggle"), the dataset's or competition's name there, its
// version and the file's path there. Saved with the graph, shown by the dialog
// as its From line, and no part of what a run computes: the file says that
// (graph_run_identity.cpp). Never a token or a web address.
namespace data_input_origin {

inline constexpr const char* kProviderKey = "hub_provider";
inline constexpr const char* kIdKey = "hub_id";
inline constexpr const char* kVersionKey = "hub_version";
inline constexpr const char* kFileKey = "hub_file";
inline constexpr std::array<const char*, 4> kKeys = {kProviderKey, kIdKey, kVersionKey, kFileKey};

inline bool IsKey(const std::string& key) {
    return std::any_of(kKeys.begin(), kKeys.end(), [&key](const char* own) { return key == own; });
}

}  // namespace data_input_origin

// The CyxCloud file that a Data Input names, when it reads one
inline constexpr std::array<const char*, 5> kDataInputCloudKeys = {"cloud_dataset_id", "cloud_dataset_name", "cloud_file_id",
                                                                  "cloud_file_name", "cloud_size_bytes"};

// Settings of a Data Input that its dialog writes and shows in words (its
// CyxCloud source, its From line): no field of its own declares them
inline bool IsDataInputSourceKey(const std::string& key) {
    return data_input_origin::IsKey(key) ||
           std::any_of(kDataInputCloudKeys.begin(), kDataInputCloudKeys.end(), [&key](const char* own) { return key == own; });
}

// The line a completed load writes under a Data Input: the source's name,
// then what loaded ("survival.csv\n1146 rows, 234 cols"). The shapes of the
// second line live here, one per kind of data, so the loaders build it from
// them and the unsaved check (WithoutSessionState) knows the whole line for
// what this session loaded, not a setting, whichever source it names (a
// graph copied from another and given a new file keeps the old line until
// its next load). '#' stands for a count.
namespace data_input_load_line {

inline constexpr const char* kTable = "# rows, # cols";
inline constexpr const char* kTableOnDisk = "# rows, # cols (disk-backed)";
inline constexpr const char* kImages = "# images, # classes";
inline constexpr const char* kTextSamples = "# samples, # classes";
inline constexpr const char* kAudioFiles = "# audio files, # classes";
inline constexpr const char* kUnlabeled = "# audio files, no labels";
inline constexpr const char* kRecordings = "# recordings with text";
inline constexpr std::array<const char*, 7> kShapes = {kTable,      kTableOnDisk, kImages,    kTextSamples,
                                                       kAudioFiles, kUnlabeled,   kRecordings};

inline std::string Fill(const char* shape, std::initializer_list<int64_t> counts) {
    std::string out;
    auto next = counts.begin();
    for (const char* c = shape; *c; ++c) {
        if (*c == '#' && next != counts.end()) out += std::to_string(*next++);
        else out += *c;
    }
    return out;
}

// `line` is `shape` with a count of one or more digits at each '#'.
inline bool Matches(const std::string& line, const char* shape) {
    size_t i = 0;
    for (const char* c = shape; *c; ++c) {
        if (*c == '#') {
            const size_t start = i;
            while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
            if (i == start) return false;
        } else if (i < line.size() && line[i] == *c) {
            ++i;
        } else {
            return false;
        }
    }
    return i == line.size();
}

}  // namespace data_input_load_line

// What loaded, per kind of data ("1146 rows, 234 cols", "1146 rows, 234 cols
// (disk-backed)", "120 images, 3 classes", "500 samples, 2 classes",
// "80 audio files, 4 classes", "80 audio files, no labels"; audio without
// classes is paired speech, "80 recordings with text").
inline std::string TableLoadSummary(int64_t rows, int64_t cols, bool on_disk) {
    return data_input_load_line::Fill(on_disk ? data_input_load_line::kTableOnDisk : data_input_load_line::kTable,
                                      {rows, cols});
}
inline std::string ImageLoadSummary(int64_t images, int64_t classes) {
    return data_input_load_line::Fill(data_input_load_line::kImages, {images, classes});
}
inline std::string TextLoadSummary(int64_t samples, int64_t classes) {
    return data_input_load_line::Fill(data_input_load_line::kTextSamples, {samples, classes});
}
inline std::string AudioLoadSummary(int64_t files, int64_t classes, bool unlabeled) {
    if (unlabeled) return data_input_load_line::Fill(data_input_load_line::kUnlabeled, {files});
    return classes == 0 ? data_input_load_line::Fill(data_input_load_line::kRecordings, {files})
                        : data_input_load_line::Fill(data_input_load_line::kAudioFiles, {files, classes});
}

// The whole line under the node after a load: the source's file or folder
// name, then the summary.
inline std::string DataInputLoadDescription(const std::string& source_name, const std::string& summary) {
    return source_name + "\n" + summary;
}

inline bool IsDataInputLoadSummary(const std::string& line) {
    for (const char* shape : data_input_load_line::kShapes)
        if (data_input_load_line::Matches(line, shape)) return true;
    return false;
}

// A line DataInputLoadDescription wrote, whatever source it names: two
// lines, a file or folder name (no path separator) then a load summary. A
// user's own two lines whose second is not a summary are not one.
inline bool IsDataInputLoadDescription(const std::string& description) {
    const size_t newline = description.find('\n');
    if (newline == std::string::npos) return false;
    const std::string name = description.substr(0, newline);
    if (name.find_first_of("/\\") != std::string::npos) return false;
    return IsDataInputLoadSummary(description.substr(newline + 1));
}

}  // namespace cyxwiz
