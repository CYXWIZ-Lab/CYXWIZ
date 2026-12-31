#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/model_parameter_count.h"

#include <limits>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

template <class Action>
void RejectCount(Action action, const std::string& message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::overflow_error&) {
        return;
    }
    Check(false, message);
}

void CheckParameterCounts() {
    using Format = cyxwiz::formats::CyxModelFormat;
    using nlohmann::json;
    constexpr uint64_t limit = (std::numeric_limits<uint64_t>::max)();
    constexpr uint64_t large = uint64_t{1} << 32;
    Check(cyxwiz::CheckedParameterProduct(65536, 65536) == large, "wide matrix product");
    Check(cyxwiz::CheckedParameterSum(large - 1, 2) == large + 1, "cumulative count crosses 32 bits");
    Check(cyxwiz::CheckedParameterSum(limit - 1, 1) == limit, "largest valid sum");
    Check(cyxwiz::CheckedParameterProduct(limit, 0) == 0, "empty tensor");
    RejectCount([&] { cyxwiz::CheckedParameterSum(limit, 1); }, "wrapped parameter sum");
    RejectCount([&] { cyxwiz::CheckedParameterProduct(limit / 2 + 1, 2); }, "wrapped parameter product");

    auto doc = Format::ManifestToJson({});
    auto& model = doc.at("model");
    model.erase("num_parameters");
    Check(Format::JsonToManifest(doc).num_parameters == 0, "older manifest without total");
    for (uint64_t count : std::vector<uint64_t>{0, 1, 2147483647, 2147483648, large + 1,
                                               (uint64_t{1} << 53) + 1, limit}) {
        model["num_parameters"] = count;
        const auto restored = Format::JsonToManifest(json::parse(doc.dump()));
        const auto saved = Format::ManifestToJson(restored);
        Check(restored.num_parameters == count && saved.at("model").at("num_parameters") == count,
              "exact JSON count " + std::to_string(count));
    }
    for (const auto& bad : json::array({-1, 1.5, 42.0, "7", nullptr, true, json::parse("18446744073709551616")})) {
        model["num_parameters"] = bad;
        RejectCount([&] { Format::JsonToManifest(doc); }, "accepted invalid count " + bad.dump());
    }
    model["num_parameters"] = 1;
    model["num_layers"] = large;
    RejectCount([&] { Format::JsonToManifest(doc); }, "wrapped layer count");

    if constexpr (sizeof(size_t) >= sizeof(uint64_t)) {
        cyxwiz::WeightsManifest weights;
        weights.total_tensors = 1;
        weights.total_bytes = large + 4;
        weights.tensors.push_back({"weight", {65536, 16384}, cyxwiz::TensorDType::Float32, 4, large});
        auto inventory = Format::WeightsManifestToJson(weights);
        const auto back = Format::JsonToWeightsManifest(json::parse(inventory.dump()));
        Check(back.total_bytes == large + 4 && back.tensors.at(0).size_bytes == large, "wide byte inventory");
        auto& tensor = inventory["tensors"][0];
        tensor["offset"] = large + 3;
        Check(Format::JsonToWeightsManifest(inventory).tensors[0].offset == large + 3, "wide byte offset");
        for (const auto* field : {"offset", "size_bytes", "dtype"}) {
            const auto prior = tensor.at(field);
            tensor[field] = -1;
            RejectCount([&] { Format::JsonToWeightsManifest(inventory); }, "negative tensor " + std::string(field));
            tensor[field] = prior;
        }
        tensor["shape"] = json::array({2, 1.5});
        RejectCount([&] { Format::JsonToWeightsManifest(inventory); }, "fractional tensor shape");
    }
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    CheckParameterCounts();

    const fs::path root =
        fs::temp_directory_path() / "cyxwiz_cyxmodel_generation_metadata_test";
    const fs::path package_path = root / "causal_lm.cyxmodel";
    const fs::path default_package_path = root / "default_model.cyxmodel";

    fs::remove_all(root);
    fs::create_directories(root);

    cyxwiz::formats::CyxModelFormat format;
    cyxwiz::TrainingConfig config;
    config.dataset_name = "tiny_language_model";
    config.input_shape = {8};
    config.num_classes = 32;

    cyxwiz::ModelManifest manifest;
    manifest.model_name = "Tiny causal LM";
    manifest.model_type = "SequentialModel";
    manifest.model_family = "causal_lm";
    manifest.supports_generation = true;
    manifest.generation_output_contract = "Float32[1,seq,vocab]";
    manifest.has_graph = true;
    // Synthetic metadata only. A 65536 x 65536 matrix and one bias
    // must survive JSON without requesting a multi-gigabyte allocation.
    constexpr uint64_t wide = (uint64_t{1} << 32) + 1;
    using Format = cyxwiz::formats::CyxModelFormat;
    auto metadata = Format::ManifestToJson(manifest);
    metadata["model"]["num_parameters"] = wide;
    const auto parsed = Format::JsonToManifest(metadata);
    Check(parsed.num_parameters == wide, "4294967297 parameters read as " + std::to_string(parsed.num_parameters));
    manifest.num_parameters = parsed.num_parameters;

    cyxwiz::ExportOptions options;
    options.include_graph = true;

    const bool created = format.Create(
        package_path.string(),
        manifest,
        "{\"nodes\":[]}",
        config,
        nullptr,
        {},
        {},
        nullptr,
        options);
    Check(created, "failed to create causal LM package: " +
                       format.GetLastError());

    const cyxwiz::ProbeResult probe = format.Probe(package_path.string());
    Check(probe.valid, "probe should be valid: " + probe.error_message);
    Check(probe.num_parameters == wide, "package probe must preserve the exact parameter count");
    Check(probe.model_name == "Tiny causal LM",
          "probe should preserve model name");
    Check(probe.model_family == "causal_lm",
          "probe should preserve model family");
    Check(probe.supports_generation,
          "probe should preserve generation support flag");
    Check(probe.generation_output_contract == "Float32[1,seq,vocab]",
          "probe should preserve generation output contract");

    cyxwiz::ModelManifest default_manifest;
    default_manifest.model_name = "Default model";
    default_manifest.model_type = "SequentialModel";

    const bool default_created = format.Create(
        default_package_path.string(),
        default_manifest,
        "{\"nodes\":[]}",
        config,
        nullptr,
        {},
        {},
        nullptr,
        options);
    Check(default_created, "failed to create default package: " +
                               format.GetLastError());

    const cyxwiz::ProbeResult default_probe =
        format.Probe(default_package_path.string());
    Check(default_probe.valid,
          "default probe should be valid: " + default_probe.error_message);
    Check(default_probe.model_family.empty(),
          "default model family should remain empty");
    Check(!default_probe.supports_generation,
          "default generation support should remain false");
    Check(default_probe.generation_output_contract.empty(),
          "default generation contract should remain empty");

    fs::remove_all(root);
    std::cout << "CyxModel generation metadata test passed\n";
    return 0;
}
