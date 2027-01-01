#include "checkpoint_payload_io.h"
#include "executable_model.h"
#include "sha256_digest.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <sstream>

namespace cyxwiz {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr std::array<char, 8> kArchiveMagic = {
    'C', 'Y', 'X', 'V', '2', 'A', 'R', '1'};
constexpr std::uint32_t kArchiveSchemaVersion = 1;
constexpr std::uint64_t kMaxArchiveHeaderBytes = 16ULL * 1024ULL * 1024ULL;

using TensorMap = std::map<std::string, Tensor>;

struct LoadedArchive {
    std::string payload_type;
    json metadata;
    TensorMap tensors;
};

std::size_t DataTypeBytes(DataType type) {
    switch (type) {
        case DataType::Float32: return 4;
        case DataType::Float64: return 8;
        case DataType::Int32: return 4;
        case DataType::Int64: return 8;
        case DataType::UInt8: return 1;
    }
    return 0;
}

bool ComputeFileSha256(
    const fs::path& path,
    std::string& digest,
    std::string& error)
{
    if (Sha256File(path, digest, error)) return true;
    error = "checkpoint payload SHA-256 failed: " + error;
    return false;
}

bool ResolvePayloadPath(
    const fs::path& directory,
    const std::string& relative_path,
    fs::path& resolved,
    std::string& error)
{
    if (!IsSafeCheckpointPayloadPath(relative_path)) {
        error = "checkpoint payload path must be safe and relative: " +
                relative_path;
        return false;
    }
    resolved = directory / fs::path(relative_path);
    return true;
}

using ByteSink = std::function<bool(std::string_view)>;

// The tensors of an archive to be written, in the order of their bytes.
struct ArchiveInventory {
    json tensors = json::array();
    std::uint64_t bytes = 0;

    bool Add(const std::string& name, const Tensor& tensor, std::string& error) {
        if (name.empty() || tensor.NumBytes() == 0) {
            error = "checkpoint tensor payload contains an invalid tensor";
            return false;
        }
        tensors.push_back({
            {"name", name},
            {"shape", tensor.Shape()},
            {"data_type", static_cast<int>(tensor.GetDataType())},
            {"byte_size", tensor.NumBytes()},
        });
        bytes += tensor.NumBytes();
        return true;
    }
};

// What an archive holds before its tensors' bytes (magic, header size,
// header), and its size with them.
bool DescribeArchive(
    const std::string& payload_type,
    const json& metadata,
    ArchiveInventory inventory,
    std::string& head,
    std::uint64_t& archive_bytes,
    std::string& error)
{
    const json header = {
        {"archive_schema_version", kArchiveSchemaVersion},
        {"payload_type", payload_type},
        {"metadata", metadata},
        {"tensors", std::move(inventory.tensors)},
    };
    const std::string header_bytes = header.dump();
    if (header_bytes.size() > kMaxArchiveHeaderBytes) {
        error = "checkpoint payload header is too large";
        return false;
    }
    const std::uint64_t header_size = header_bytes.size();
    head.assign(kArchiveMagic.data(), kArchiveMagic.size());
    head.append(reinterpret_cast<const char*>(&header_size),
                sizeof(header_size));
    head += header_bytes;
    archive_bytes = head.size() + inventory.bytes;
    return true;
}

// A tensor's bytes from where it is: read from the host's memory in place, and
// from the device through a copy of this one tensor (its own would keep the
// host copy as long as it lives). False when `write` stops it.
bool WriteTensorBytes(const Tensor& tensor, const ByteSink& write)
{
    const auto bytes_of = [&write](const Tensor& held) {
        return write({static_cast<const char*>(held.ReadData()), held.NumBytes()});
    };
    if (tensor.HasCurrentHostData()) return bytes_of(tensor);
    return bytes_of(Tensor(tensor));
}

bool WriteArchiveAtomic(
    const fs::path& checkpoint_directory,
    const std::string& relative_path,
    const std::string& head,
    std::uint64_t archive_bytes,
    const std::function<bool(const ByteSink&)>& write_tensors,
    CheckpointPayloadKind kind,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error)
{
    error.clear();
    fs::path final_path;
    if (!ResolvePayloadPath(checkpoint_directory, relative_path,
                            final_path, error)) {
        return false;
    }

    std::error_code ec;
    fs::create_directories(final_path.parent_path(), ec);
    if (ec) {
        error = "could not create checkpoint payload directory: " + ec.message();
        return false;
    }
    if (fs::exists(final_path)) {
        error = "checkpoint payload already exists and is immutable: " +
                final_path.string();
        return false;
    }
    fs::path temporary_path = final_path;
    temporary_path += ".tmp." + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());

    try {
        std::ofstream output(temporary_path,
                             std::ios::binary | std::ios::trunc);
        if (!output.is_open()) {
            error = "could not open temporary checkpoint payload";
            return false;
        }
        const ByteSink write = [&output](std::string_view bytes) {
            output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            return output.good();
        };
        const bool written = write(head) && write_tensors(write);
        output.flush();
        if (!written || !output.good()) {
            error = "could not write checkpoint payload" + (error.empty() ? "" : ": " + error);
            output.close();
            fs::remove(temporary_path, ec);
            return false;
        }
        output.close();

        std::string sha256;
        if (!ComputeFileSha256(temporary_path, sha256, error)) {
            fs::remove(temporary_path, ec);
            return false;
        }
        const std::uint64_t byte_size = fs::file_size(temporary_path, ec);
        if (ec || byte_size != archive_bytes) {
            error = "could not measure checkpoint payload";
            fs::remove(temporary_path, ec);
            return false;
        }
        fs::rename(temporary_path, final_path, ec);
        if (ec) {
            error = "could not publish checkpoint payload atomically: " +
                    ec.message();
            fs::remove(temporary_path, ec);
            return false;
        }
        descriptor = {kind, relative_path, byte_size, sha256, true};
        return true;
    } catch (const std::exception& exception) {
        error = std::string("checkpoint payload save failed: ") +
                exception.what();
        fs::remove(temporary_path, ec);
        return false;
    }
}

using ByteSource = std::function<bool(char*, std::size_t)>;
using TensorTaker = std::function<bool(Tensor&, std::string&)>;

// One tensor an archive's header lists; the tensors' bytes follow the header
// in the header's order.
struct ArchivedTensor {
    std::string name;
    DataType type = DataType::Float32;
    std::vector<std::size_t> shape;
    std::size_t elements = 0;
    std::uint64_t bytes = 0;
};

// Reads what an archive of `archive_bytes` bytes holds before its tensors'
// bytes, which must fill the rest of it. False with an empty `error` when
// `read` gave no more.
bool ReadArchiveHead(
    std::uint64_t archive_bytes,
    const ByteSource& read,
    const std::string& expected_payload_type,
    LoadedArchive& archive,
    std::vector<ArchivedTensor>& tensors,
    std::string& error)
{
    error.clear();
    try {
        std::array<char, 8> magic{};
        std::uint64_t header_size = 0;
        constexpr std::uint64_t kPrefixBytes = sizeof(magic) + sizeof(header_size);
        if (archive_bytes < kPrefixBytes) {
            error = "checkpoint payload archive header is invalid";
            return false;
        }
        if (!read(magic.data(), magic.size()) ||
            !read(reinterpret_cast<char*>(&header_size), sizeof(header_size))) {
            return false;
        }
        if (magic != kArchiveMagic || header_size == 0 ||
            header_size > kMaxArchiveHeaderBytes ||
            header_size > archive_bytes - kPrefixBytes) {
            error = "checkpoint payload archive header is invalid";
            return false;
        }
        std::string header_bytes(static_cast<std::size_t>(header_size), '\0');
        if (!read(header_bytes.data(), header_bytes.size())) return false;
        const json header = json::parse(header_bytes);
        if (header.at("archive_schema_version").get<std::uint32_t>() !=
            kArchiveSchemaVersion) {
            error = "checkpoint payload archive schema is unsupported";
            return false;
        }
        archive.payload_type = header.at("payload_type").get<std::string>();
        if (archive.payload_type != expected_payload_type) {
            error = "checkpoint payload type '" + archive.payload_type +
                    "' does not match expected type '" + expected_payload_type + "'";
            return false;
        }
        archive.metadata = header.at("metadata");
        const auto& inventory = header.at("tensors");
        if (!inventory.is_array() ||
            (expected_payload_type == "model_parameters" && inventory.empty()) ||
            inventory.size() > 100000) {
            error = "checkpoint payload tensor inventory is invalid";
            return false;
        }

        std::uint64_t left = archive_bytes - kPrefixBytes - header_size;
        for (const auto& item : inventory) {
            const std::string name = item.at("name").get<std::string>();
            const int type_value = item.at("data_type").get<int>();
            const auto shape_values =
                item.at("shape").get<std::vector<std::uint64_t>>();
            const std::uint64_t declared_bytes =
                item.at("byte_size").get<std::uint64_t>();
            if (name.empty() || type_value < static_cast<int>(DataType::Float32) ||
                type_value > static_cast<int>(DataType::UInt8) ||
                shape_values.empty() || shape_values.size() > 16) {
                error = "checkpoint payload tensor metadata is invalid";
                return false;
            }
            ArchivedTensor tensor;
            tensor.name = name;
            tensor.type = static_cast<DataType>(type_value);
            tensor.bytes = declared_bytes;
            std::size_t elements = 1;
            tensor.shape.reserve(shape_values.size());
            for (const auto dimension : shape_values) {
                if (dimension == 0 ||
                    dimension > std::numeric_limits<std::size_t>::max() ||
                    elements > std::numeric_limits<std::size_t>::max() /
                                   static_cast<std::size_t>(dimension)) {
                    error = "checkpoint payload tensor shape is invalid";
                    return false;
                }
                tensor.shape.push_back(static_cast<std::size_t>(dimension));
                elements *= static_cast<std::size_t>(dimension);
            }
            tensor.elements = elements;
            const std::size_t element_bytes = DataTypeBytes(tensor.type);
            if (element_bytes == 0 ||
                elements > std::numeric_limits<std::size_t>::max() /
                               element_bytes ||
                declared_bytes != elements * element_bytes ||
                declared_bytes > left) {
                error = "checkpoint payload tensor byte size is invalid";
                return false;
            }
            tensors.push_back(std::move(tensor));
            left -= declared_bytes;
        }
        if (left != 0) {
            error = "checkpoint payload archive size does not match its inventory";
            return false;
        }
        return true;
    } catch (const json::exception& exception) {
        error = std::string("checkpoint payload archive is invalid: ") +
                exception.what();
        return false;
    }
}

// Reads an archive of `archive_bytes` bytes, each tensor through `take` when
// there is one. False with an empty `error` when `read` gave no more.
bool ReadArchive(
    std::uint64_t archive_bytes,
    const ByteSource& read,
    const TensorTaker& take,
    const std::string& expected_payload_type,
    LoadedArchive& archive,
    std::string& error)
{
    std::vector<ArchivedTensor> listed;
    if (!ReadArchiveHead(archive_bytes, read, expected_payload_type, archive, listed, error)) return false;
    for (const ArchivedTensor& entry : listed) {
        Tensor tensor(entry.shape, entry.type);
        if (!read(static_cast<char*>(tensor.MutableData()),
                  static_cast<std::size_t>(entry.bytes))) {
            return false;
        }
        if (take && !take(tensor, error)) return false;
        if (!archive.tensors.emplace(entry.name, std::move(tensor)).second) {
            error = "checkpoint payload holds a tensor twice: " + entry.name;
            return false;
        }
    }
    return true;
}

using Preview = std::map<std::string, CheckpointSlice>;

// Each tensor's first values, or those of `parameter` and its moments from
// `start` on; the file is not read past them. archive: its metadata only.
bool ReadArchiveSlices(
    std::uint64_t archive_bytes,
    std::ifstream& input,
    const ByteSource& read,
    const std::string& expected_payload_type,
    const std::string& parameter,
    size_t start,
    LoadedArchive& archive,
    Preview& preview,
    std::string& error)
{
    std::vector<ArchivedTensor> listed;
    if (!ReadArchiveHead(archive_bytes, read, expected_payload_type, archive, listed, error)) return false;
    for (const ArchivedTensor& entry : listed) {
        CheckpointSlice slice;
        slice.shape = entry.shape;
        slice.data_offset = input.tellg();
        slice.elements = entry.elements;
        size_t passed = 0;  // bytes of the tensor
        if (entry.type == DataType::Float32) {
            const bool page = !parameter.empty() &&
                (entry.name == parameter || entry.name == "first_moment/" + parameter ||
                 entry.name == "second_moment/" + parameter);
            if (page && start < entry.elements) {
                input.seekg(static_cast<std::streamoff>(start * sizeof(float)), std::ios::cur);
                slice.start = start;
                slice.values.resize(std::min<size_t>(64, entry.elements - start));
            } else {
                slice.values.resize(std::min<size_t>(8, entry.elements));
            }
            passed = (slice.start + slice.values.size()) * sizeof(float);
            if (!read(reinterpret_cast<char*>(slice.values.data()), slice.values.size() * sizeof(float))) return false;
        } else if (entry.type == DataType::Int32 && entry.elements == 1) {
            int32_t step = 0;
            passed = sizeof(step);
            if (!read(reinterpret_cast<char*>(&step), passed)) return false;
            slice.step = step;
        }
        input.seekg(static_cast<std::streamoff>(entry.bytes - passed), std::ios::cur);
        if (!input.good() || !preview.emplace(entry.name, std::move(slice)).second) {
            error = "Invalid or duplicate checkpoint tensor";
            return false;
        }
    }
    return true;
}

// Reads a checkpoint's payload file: whole, or slices of it into `preview`.
bool ReadArchiveFile(
    const fs::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    const std::string& expected_payload_type,
    LoadedArchive& archive,
    std::string& error,
    Preview* preview = nullptr,
    const std::string& parameter = {}, size_t start = 0)
{
    fs::path path;
    if (!VerifyCheckpointPayloadFile(checkpoint_directory, descriptor, error) ||
        !ResolvePayloadPath(checkpoint_directory, descriptor.relative_path,
                            path, error)) {
        return false;
    }
    try {
        std::ifstream input(path, std::ios::binary);
        const ByteSource read = [&input](char* to, std::size_t bytes) {
            input.read(to, static_cast<std::streamsize>(bytes));
            return input.good();
        };
        if (preview ? ReadArchiveSlices(descriptor.byte_size, input, read, expected_payload_type, parameter, start,
                                        archive, *preview, error)
                    : ReadArchive(descriptor.byte_size, read, {}, expected_payload_type, archive, error)) {
            return true;
        }
        if (error.empty()) error = "checkpoint payload archive is truncated";
    } catch (const std::exception& exception) {
        error = std::string("checkpoint payload archive is invalid: ") +
                exception.what();
    }
    return false;
}

// An optimizer-state archive into the optimizer, which checks it whole first.
bool ImportOptimizerArchive(LoadedArchive archive, Optimizer& optimizer, std::string& error)
{
    try {
        OptimizerState state;
        state.schema_version =
            archive.metadata.at("optimizer_state_schema_version").get<int>();
        state.optimizer_type =
            archive.metadata.at("optimizer_type").get<std::string>();
        state.learning_rate =
            archive.metadata.at("learning_rate").get<double>();
        state.step_count = archive.metadata.at("step_count").get<int>();
        state.hyperparameters =
            archive.metadata.at("hyperparameters")
                .get<std::map<std::string, double>>();
        state.tensors = std::move(archive.tensors);
        return optimizer.TakeState(std::move(state), error);
    } catch (const std::exception& exception) {
        error = std::string("checkpoint optimizer metadata is invalid: ") +
                exception.what();
        return false;
    }
}

} // namespace

bool ReadCheckpointPreview(const fs::path& path, const CheckpointManifestV2& manifest,
                           CheckpointPreview& preview, std::string& error,
                           const std::string& parameter, size_t start) {
    LoadedArchive model, state;
    CheckpointPreview next;
    try {
        for (const auto& p : manifest.payloads) {
            if (p.kind == CheckpointPayloadKind::ModelParameters &&
                !ReadArchiveFile(path, p, "model_parameters", model, error, &next.model, parameter, start)) return false;
            if (p.kind == CheckpointPayloadKind::OptimizerState &&
                !ReadArchiveFile(path, p, "optimizer_state", state, error, &next.state, parameter, start)) return false;
        }
        if (!parameter.empty()) {
            const auto it = next.model.find(parameter);
            if (it == next.model.end() || it->second.values.empty() || start >= it->second.elements) {
                error = "Parameter page missing, unsupported or outside this checkpoint";
                return false;
            }
        }
        next.step = state.metadata.at("step_count").get<int>();
        next.optimizer = state.metadata.at("optimizer_type").get<std::string>();
        next.rate = state.metadata.at("learning_rate").get<double>();
        state.metadata.at("hyperparameters").get_to(next.settings);
        if (next.step != manifest.optimizer_step || next.model.empty() || next.optimizer != manifest.optimizer_type) {
            error = "Checkpoint model, optimizer or step mismatch";
            return false;
        }
        preview = std::move(next);
        return true;
    } catch (const std::exception& e) { error = e.what(); return false; }
}

bool VerifyCheckpointPayloadFile(
    const fs::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    std::string& error)
{
    error.clear();
    fs::path path;
    if (!ResolvePayloadPath(checkpoint_directory, descriptor.relative_path,
                            path, error)) {
        return false;
    }
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        error = "checkpoint payload file was not found: " + path.string();
        return false;
    }
    const auto size = fs::file_size(path, ec);
    if (ec || size != descriptor.byte_size) {
        error = "checkpoint payload size mismatch: " + descriptor.relative_path;
        return false;
    }
    std::string actual_hash;
    if (!ComputeFileSha256(path, actual_hash, error)) return false;
    std::string expected_hash = descriptor.sha256;
    std::transform(expected_hash.begin(), expected_hash.end(),
                   expected_hash.begin(),
                   [](unsigned char value) {
                       return static_cast<char>(std::tolower(value));
                   });
    if (actual_hash != expected_hash) {
        error = "checkpoint payload SHA-256 mismatch: " +
                descriptor.relative_path;
        return false;
    }
    return true;
}

namespace {

// The model payload is a parameter map; SequentialModel and executable
// models share the same archive.
template <typename Model>
bool SaveModelParameters(const fs::path& checkpoint_directory, const std::string& relative_path, Model& model,
                         CheckpointPayloadDescriptor& descriptor, std::string& error) {
    const ScopedArrayFireHostSyncAttribution attribution(
        ArrayFireHostSyncCategory::CheckpointOutput, "SaveModelPayloadV2");
    const TensorMap parameters = model.GetParameters();
    if (parameters.empty()) {
        error = "checkpoint tensor payload cannot be empty";
        return false;
    }
    ArchiveInventory inventory;
    for (const auto& [name, tensor] : parameters) {
        if (!inventory.Add(name, tensor, error)) return false;
    }
    std::string head;
    std::uint64_t bytes = 0;
    return DescribeArchive("model_parameters", json::object(), std::move(inventory), head, bytes, error) &&
           WriteArchiveAtomic(
               checkpoint_directory, relative_path, head, bytes,
               [&parameters](const ByteSink& write) {
                   return std::all_of(parameters.begin(), parameters.end(),
                                      [&write](const auto& entry) { return WriteTensorBytes(entry.second, write); });
               },
               CheckpointPayloadKind::ModelParameters, descriptor, error);
}

template <typename Model>
bool LoadModelParameters(const fs::path& checkpoint_directory, const CheckpointPayloadDescriptor& descriptor,
                         Model& model, std::string& error) {
    if (descriptor.kind != CheckpointPayloadKind::ModelParameters) {
        error = "checkpoint descriptor is not a model-parameters payload";
        return false;
    }
    LoadedArchive archive;
    if (!ReadArchiveFile(checkpoint_directory, descriptor, "model_parameters",
                     archive, error)) {
        return false;
    }
    const auto expected = model.GetParameters();
    if (expected.size() != archive.tensors.size()) {
        error = "checkpoint model parameter count mismatch";
        return false;
    }
    for (const auto& [name, expected_tensor] : expected) {
        const auto found = archive.tensors.find(name);
        if (found == archive.tensors.end() ||
            found->second.Shape() != expected_tensor.Shape() ||
            found->second.GetDataType() != expected_tensor.GetDataType()) {
            error = "checkpoint model parameter is incompatible: " + name;
            return false;
        }
    }
    model.SetParameters(archive.tensors);
    return true;
}

}  // namespace

bool SaveModelPayloadV2(
    const fs::path& checkpoint_directory,
    const std::string& relative_path,
    const SequentialModel& model,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error)
{
    return SaveModelParameters(checkpoint_directory, relative_path, const_cast<SequentialModel&>(model),
                               descriptor, error);
}

bool LoadModelPayloadV2(
    const fs::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    SequentialModel& model,
    std::string& error)
{
    return LoadModelParameters(checkpoint_directory, descriptor, model, error);
}

bool SaveModelPayloadV2(
    const fs::path& checkpoint_directory,
    const std::string& relative_path,
    IExecutableModel& model,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error)
{
    return SaveModelParameters(checkpoint_directory, relative_path, model, descriptor, error);
}

bool LoadModelPayloadV2(
    const fs::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    IExecutableModel& model,
    std::string& error)
{
    return LoadModelParameters(checkpoint_directory, descriptor, model, error);
}

namespace {

json OptimizerMetadata(const OptimizerState& state)
{
    return {
        {"optimizer_state_schema_version", state.schema_version},
        {"optimizer_type", state.optimizer_type},
        {"learning_rate", state.learning_rate},
        {"step_count", state.step_count},
        {"hyperparameters", state.hyperparameters},
    };
}

// The head of an optimizer's archive and its size; the tensors stay where the
// optimizer holds them.
bool DescribeOptimizerArchive(const Optimizer& optimizer, std::string& head, std::uint64_t& bytes, std::string& error)
{
    OptimizerState state;
    ArchiveInventory inventory;
    const auto add = [&](const std::string& name, const Tensor& tensor) { return inventory.Add(name, tensor, error); };
    return optimizer.VisitState(state, add, error, false) &&
           DescribeArchive("optimizer_state", OptimizerMetadata(state), std::move(inventory), head, bytes, error);
}

// Its tensors' bytes, one tensor at a time.
bool WriteOptimizerTensors(const Optimizer& optimizer, const ByteSink& write, std::string& error)
{
    OptimizerState state;
    return optimizer.VisitState(
        state, [&write](const std::string&, const Tensor& tensor) { return WriteTensorBytes(tensor, write); }, error);
}

}  // namespace

bool SaveOptimizerPayloadV2(
    const fs::path& checkpoint_directory,
    const std::string& relative_path,
    const Optimizer& optimizer,
    CheckpointPayloadDescriptor& descriptor,
    std::string& error)
{
    const ScopedArrayFireHostSyncAttribution attribution(
        ArrayFireHostSyncCategory::CheckpointOutput, "SaveOptimizerPayloadV2");
    std::string head;
    std::uint64_t bytes = 0;
    return DescribeOptimizerArchive(optimizer, head, bytes, error) &&
           WriteArchiveAtomic(
               checkpoint_directory, relative_path, head, bytes,
               [&](const ByteSink& write) { return WriteOptimizerTensors(optimizer, write, error); },
               CheckpointPayloadKind::OptimizerState, descriptor, error);
}

bool StreamOptimizerPayloadV2(
    const Optimizer& optimizer,
    const std::function<bool(std::uint64_t)>& begin,
    const std::function<bool(std::string_view)>& write,
    std::string& error)
{
    error.clear();
    const ScopedArrayFireHostSyncAttribution attribution(
        ArrayFireHostSyncCategory::CheckpointOutput, "StreamOptimizerPayloadV2");
    std::string head;
    std::uint64_t bytes = 0;
    return DescribeOptimizerArchive(optimizer, head, bytes, error) && begin(bytes) && write(head) &&
           WriteOptimizerTensors(optimizer, write, error);
}

bool ReadOptimizerPayloadV2(
    std::uint64_t bytes,
    const std::function<bool(char*, std::size_t)>& read,
    const std::function<bool(Tensor&, std::string&)>& take,
    Optimizer& optimizer,
    std::string& error)
{
    LoadedArchive archive;
    return ReadArchive(bytes, read, take, "optimizer_state", archive, error) &&
           ImportOptimizerArchive(std::move(archive), optimizer, error);
}

bool LoadOptimizerPayloadV2(
    const fs::path& checkpoint_directory,
    const CheckpointPayloadDescriptor& descriptor,
    Optimizer& optimizer,
    std::string& error)
{
    if (descriptor.kind != CheckpointPayloadKind::OptimizerState) {
        error = "checkpoint descriptor is not an optimizer-state payload";
        return false;
    }
    LoadedArchive archive;
    return ReadArchiveFile(checkpoint_directory, descriptor, "optimizer_state",
                           archive, error) &&
           ImportOptimizerArchive(std::move(archive), optimizer, error);
}

} // namespace cyxwiz
