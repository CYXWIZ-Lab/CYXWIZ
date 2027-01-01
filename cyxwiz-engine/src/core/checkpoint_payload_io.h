#pragma once

#include "checkpoint_manifest.h"

#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>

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

// The bytes SaveOptimizerPayloadV2 writes, given to `write` in order without a
// file: `begin` gets their number first. One tensor at a time is copied from
// the device and released once written; one the optimizer keeps in the host's
// memory is read where it is. A callback that returns false stops it: then this
// returns false with an empty `error`.
bool StreamOptimizerPayloadV2(
    const Optimizer& optimizer,
    const std::function<bool(std::uint64_t)>& begin,
    const std::function<bool(std::string_view)>& write,
    std::string& error);

// The same bytes (`bytes` in all) taken back into `optimizer`, read in order:
// `read` fills the buffer it is given. `take` gets each tensor as soon as it is
// read, in the host's memory: one at a time is there when it moves them to the
// device; it may refuse one with an error. The optimizer then holds the tensors
// read, not copies of them. Nothing is imported unless all of it was read and
// fits. When `read` returns false this does too, with an empty `error`.
bool ReadOptimizerPayloadV2(
    std::uint64_t bytes,
    const std::function<bool(char*, std::size_t)>& read,
    const std::function<bool(Tensor&, std::string&)>& take,
    Optimizer& optimizer,
    std::string& error);

bool LoadOptimizerPayloadV2(
    const std::filesystem::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    Optimizer& optimizer,
    std::string& error);

} // namespace cyxwiz
