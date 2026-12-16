#pragma once

// A checkpoint folder of format 1.0 as an older Engine wrote it
// (metadata.json, model/manifest.json and one tensor file per parameter),
// for the tests of the read-only path (training_checkpoint.h): the Engine
// writes only checkpoint v2.

#include "algorithms/arrayfire_backend_utils.h"
#include "core/tensor_file.h"

#include <cyxwiz/tensor.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

namespace cyxwiz::test {

// `metadata` is written as metadata.json with "version" 1.0 added; false when
// a file cannot be written.
inline bool WriteFormatOneCheckpoint(const std::filesystem::path& folder,
                                     const std::map<std::string, Tensor>& parameters,
                                     nlohmann::json metadata = nlohmann::json::object()) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(folder / "model", ec);
    if (ec) return false;
    nlohmann::json manifest = nlohmann::json::object();
    for (const auto& [name, tensor] : parameters) {
        std::string file = name;
        std::replace(file.begin(), file.end(), '.', '_');
        file += ".bin";
        if (!WriteTensorFile(folder / "model" / file, tensor, ArrayFireHostSyncCategory::CheckpointOutput,
                             "WriteFormatOneCheckpoint"))
            return false;
        manifest[file] = name;
    }
    std::ofstream(folder / "model" / "manifest.json") << manifest.dump(2);
    metadata["version"] = "1.0";
    std::ofstream out(folder / "metadata.json");
    out << metadata.dump(2);
    return out.good();
}

}  // namespace cyxwiz::test
