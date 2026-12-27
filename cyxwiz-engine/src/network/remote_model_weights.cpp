#include "remote_model_weights.h"

#include "../core/formats/cyxmodel_archive.h"
#include "../core/formats/cyxmodel_format.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace network {
namespace {

// JSON would serialize NaN and infinity as null, which cannot reopen as a
// floating-point setting or history sample. Tensor payloads stay binary.
bool FiniteMetadata(const RemoteModelExport& details) {
    const auto& config = details.config;
    const auto& history = details.history;
    for (const float value : {config.learning_rate, config.momentum, config.weight_decay,
                              config.beta1, config.beta2, config.epsilon,
                              history.best_accuracy, history.best_loss}) {
        if (!std::isfinite(value)) return false;
    }
    for (const auto* series : {&history.loss_history, &history.accuracy_history,
                               &history.val_loss_history, &history.val_accuracy_history,
                               &history.learning_rate_history}) {
        if (!std::all_of(series->begin(), series->end(), [](float v) { return std::isfinite(v); }))
            return false;
    }
    return true;
}

// This is the Server Node's raw parameter stream, before CyxModel packaging.
// Read directly into the final per-tensor vectors, with a file budget checked
// before allocating variable-length fields.
RemoteModelWeights Decode(std::ifstream& input) {
    // This stream comes from another machine and is held whole: at most 2 GB of it
    constexpr cyxwiz::formats::CyxModelArchiveLimits limits{.payload_bytes = uint64_t{2} * 1024 * 1024 * 1024};
    constexpr auto path_overhead = std::string_view("weights/.bin").size();
    static_assert(sizeof(float) == 4);
    const std::streamoff length = input.tellg();
    if (length < 0 || !input.seekg(0)) throw std::runtime_error("cannot determine download size");
    auto remaining = static_cast<uint64_t>(length);
    const auto read = [&](void* dest, size_t size) {
        if (size > remaining || size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
            !input.read(static_cast<char*>(dest), static_cast<std::streamsize>(size))) {
            throw std::runtime_error("truncated weight file");
        }
        remaining -= size;
    };

    char magic[4];
    read(magic, sizeof(magic));
    if (std::string_view(magic, sizeof(magic)) != "CYXW")
        throw std::runtime_error("expected the Server Node's CYXW weight file");
    uint32_t count;
    read(&count, sizeof(count));
    // Every package also has manifest.json, config.json and weights/manifest.json.
    if (count == 0 || count > limits.entries - 3)
        throw std::runtime_error("invalid tensor count");

    RemoteModelWeights decoded;
    uint64_t payload_budget = limits.payload_bytes;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t name_size;
        read(&name_size, sizeof(name_size));
        if (!name_size || name_size > limits.path_bytes - path_overhead || name_size > remaining)
            throw std::runtime_error("invalid tensor name length");
        std::string name(name_size, '\0');
        read(name.data(), name_size);
        if (name.find_first_of("\\:<>\"|?*") != std::string::npos)
            throw std::runtime_error("invalid tensor name");
        for (const unsigned char c : name) {
            if (c < 32 || c == 127) throw std::runtime_error("control character in tensor name");
        }
        // The package's JSON manifest requires UTF-8 names.
        (void)nlohmann::json(name).dump();
        auto [entry, inserted] = decoded.weights.try_emplace(name);
        if (!inserted) throw std::runtime_error("duplicate tensor name: " + name);

        uint32_t rank;
        read(&rank, sizeof(rank));
        if (rank > 8) throw std::runtime_error("unsupported tensor rank: " + name);
        auto& shape = decoded.shapes[name];
        shape.reserve(rank);
        uint64_t elements = 1;  // A rank-zero scalar contains one Float32.
        const auto capacity = static_cast<uint64_t>(std::numeric_limits<int>::max() - decoded.num_parameters);
        if (!capacity) throw std::runtime_error("too many parameters for model metadata");
        for (uint32_t axis = 0; axis < rank; ++axis) {
            uint64_t dim;
            read(&dim, sizeof(dim));
            if (!dim || dim > capacity / elements)
                throw std::runtime_error("invalid shape or parameter count: " + name);
            elements *= dim;
            shape.push_back(static_cast<int64_t>(dim));
        }

        size_t bytes;
        read(&bytes, sizeof(bytes));
        auto& data = entry->second;
        if (bytes != elements * sizeof(float) || bytes > remaining)
            throw std::runtime_error("invalid or truncated Float32 payload: " + name);
        const auto header = 2 * sizeof(uint32_t) + rank * sizeof(int64_t);
        if (header > payload_budget || bytes > payload_budget - header ||
            bytes > data.max_size() - header ||
            bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()))
            throw std::runtime_error("weights exceed package capacity");
        payload_budget -= header + bytes;
        data.resize(bytes);
        read(data.data(), bytes);
        decoded.num_parameters += static_cast<int>(elements);
    }
    if (remaining || input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("unexpected data after the final tensor");
    return decoded;
}

}  // namespace

bool ReadRemoteModelWeights(const std::filesystem::path& path, RemoteModelWeights& result,
                            std::string& error) {
    error.clear();
    try {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input) throw std::runtime_error("cannot open downloaded file");
        result = Decode(input);
        return true;
    } catch (const std::exception& exception) {
        error = std::string("Cannot read remote model weights: ") + exception.what();
        return false;
    }
}

bool ExportRemoteModel(const std::filesystem::path& weights_path, const std::string& output_path,
                       const std::string& job_id, const RemoteModelExport& details, std::string& error) {
    if (!FiniteMetadata(details)) {
        error = "Cannot export a model with non-finite training settings or metrics";
        return false;
    }
    RemoteModelWeights decoded;
    if (!ReadRemoteModelWeights(weights_path, decoded, error)) return false;
    try {
        cyxwiz::ModelManifest manifest;
        manifest.model_name = job_id;
        manifest.description = "P2P trained model";
        manifest.cyxwiz_version = "1.0.0";
        manifest.has_graph = !details.graph_json.empty();
        manifest.has_training_history = true;
        manifest.has_optimizer_state = false;
        manifest.num_parameters = decoded.num_parameters;

        cyxwiz::ExportOptions options;
        options.include_graph = manifest.has_graph;
        options.include_training_history = manifest.has_training_history;
        options.include_optimizer_state = manifest.has_optimizer_state;
        options.compress = false;  // CYXW v3 requires uncompressed assets.

        cyxwiz::formats::CyxModelFormat exporter;
        if (!exporter.Create(output_path, manifest, details.graph_json, details.config, &details.history,
                             decoded.weights, decoded.shapes, nullptr, options)) {
            error = exporter.GetLastError();
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        error = std::string("Cannot export remote model: ") + exception.what();
        return false;
    }
}

}  // namespace network
