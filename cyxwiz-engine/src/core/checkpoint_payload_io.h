#pragma once

#include "checkpoint_manifest.h"

#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>

#include <filesystem>
#include <map>
#include <string>

namespace cyxwiz {

class IExecutableModel;

struct CheckpointSlice {
    std::vector<size_t> shape;
    std::vector<float> values;
    std::streamoff data_offset = 0;
    size_t elements = 0;
    size_t start = 0;
    std::optional<int> step;
};
struct CheckpointPreview {
    std::map<std::string, CheckpointSlice> model, state;
    int step = 0;
    double rate = 0;
    std::string optimizer;
    std::map<std::string,double> settings;
};
bool ReadCheckpointPreview(const std::filesystem::path& path, const CheckpointManifestV2& manifest,
                           CheckpointPreview& preview, std::string& error,
                           const std::string& parameter = {}, size_t start = 0);

bool VerifyCheckpointPayloadFile(
    const std::filesystem::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    std::string& error);

bool SaveModelPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const std::string& relative_path,
    const SequentialModel& model,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error);

bool LoadModelPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    SequentialModel& model,
    std::string& error);

// Any executable model (SequentialModel-backed or graph): the payload is its
// parameter map (TOFIX118 P4e - graph jobs checkpoint too).
bool SaveModelPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const std::string& relative_path,
    IExecutableModel& model,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error);

bool LoadModelPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    IExecutableModel& model,
    std::string& error);

bool SaveOptimizerPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const std::string& relative_path,
    const Optimizer& optimizer,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error);

bool LoadOptimizerPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    Optimizer& optimizer,
    std::string& error);

} // namespace cyxwiz
