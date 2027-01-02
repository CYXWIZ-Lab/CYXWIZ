#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "../core/model_format.h"

namespace network {

// Float32 inputs to CyxModelFormat::Create. num_parameters counts elements.
struct RemoteModelWeights {
    std::map<std::string, std::vector<uint8_t>> weights;
    std::map<std::string, std::vector<int64_t>> shapes;
    uint64_t num_parameters = 0;
};

// The node's job program (WriteModel in node_job_main.cpp) writes native integers (including size_t)
// and Float32 data. The sender must match this host's byte order and word size.
// On failure, error describes the problem and result remains unchanged.
bool ReadRemoteModelWeights(const std::filesystem::path& path, RemoteModelWeights& result,
                            std::string& error);

struct RemoteModelExport {
    std::string graph_json;
    cyxwiz::TrainingConfig config;
    cyxwiz::TrainingHistory history;
};

// Package the named parameters from a completed download using the Engine's
// native archive writer. The caller retains ownership of the downloaded file.
bool ExportRemoteModel(const std::filesystem::path& weights_path, const std::string& output_path,
                       const std::string& job_id, const RemoteModelExport& details, std::string& error);

}  // namespace network
