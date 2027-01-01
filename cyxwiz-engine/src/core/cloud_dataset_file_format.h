#pragma once

// What a file's name in CyxCloud says about its format, in one place for the
// job plan (core/graph_training_job.cpp), the Data Input dialog and the
// cloud browser (TOFIX164). Remote nodes train from Arrow IPC and Parquet.

#include <algorithm>
#include <cctype>
#include <string>

namespace cyxwiz {

// A file's name from its path inside a dataset. The path starts with the
// bucket's name (user-<id>/...) on an older gateway and with the first folder
// or the file itself on a newer one; only the last part is the file's name.
inline std::string CloudFileName(const std::string& path_in_dataset) {
    const size_t slash = path_in_dataset.find_last_of("/\\");
    return slash == std::string::npos ? path_in_dataset : path_in_dataset.substr(slash + 1);
}

inline std::string CloudFileExtensionLower(const std::string& file_name) {
    // Not std::filesystem::path: its conversions throw on a name that this
    // computer's code page cannot hold.
    const std::string name = CloudFileName(file_name);
    const size_t dot = name.rfind('.');
    std::string extension = dot == std::string::npos || dot == 0 ? std::string() : name.substr(dot);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension;
}

// Arrow IPC (.arrow, .feather, .ipc) or Parquet (.parquet): the two formats a
// node trains from without the Engine.
inline bool CloudDatasetFileFormatKnown(const std::string& file_name) {
    const std::string extension = CloudFileExtensionLower(file_name);
    return extension == ".arrow" || extension == ".feather" || extension == ".ipc" || extension == ".parquet";
}

// The format word a screen shows for a cloud file: "Parquet", "Arrow IPC",
// "CSV", "Text", "ZIP", "JSON", else the upper-cased extension or "File".
inline std::string CloudFileFormatWord(const std::string& file_name) {
    const std::string extension = CloudFileExtensionLower(file_name);
    if (extension == ".parquet") return "Parquet";
    if (extension == ".arrow" || extension == ".feather" || extension == ".ipc") return "Arrow IPC";
    if (extension == ".csv" || extension == ".tsv") return "CSV";
    if (extension == ".txt") return "Text";
    if (extension == ".zip") return "ZIP";
    if (extension == ".json" || extension == ".jsonl") return "JSON";
    if (extension.size() > 1) {
        std::string word = extension.substr(1);
        std::transform(word.begin(), word.end(), word.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return word;
    }
    return "File";
}

}  // namespace cyxwiz
