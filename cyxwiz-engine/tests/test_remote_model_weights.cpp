// TOFIX254 B23. Feed Server Node records through the real package exporter and reader.
#include "network/remote_model_weights.h"

#include "core/formats/cyxmodel_format.h"
#include "core/user_folders.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
int checks = 0;

void Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

// JobExecutor::GetCurrentWeights uses native integers and actual Float32 bytes.
template <class T>
std::string Native(T value) {
    return {reinterpret_cast<const char*>(&value), sizeof(value)};
}

std::string Header(uint32_t count) {
    return "CYXW" + Native(count);
}

std::string Tensor(const std::string& name, std::initializer_list<uint64_t> shape,
                   const std::string& data) {
    std::string bytes = Native(static_cast<uint32_t>(name.size())) + name +
                        Native(static_cast<uint32_t>(shape.size()));
    for (uint64_t dim : shape) bytes += Native(dim);
    return bytes + Native(data.size()) + data;
}

void Write(const fs::path& path, const std::string& bytes) {
    std::ofstream output(path, std::ios::binary);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.close();
    Check(!output.fail(), "write native fixture");
}

void CheckPackage(const fs::path& raw, const fs::path& package, bool include_graph) {
    const auto matrix = Native(1.0f) + Native(0.0f) + Native(-2.5f) + Native(3.25f);
    const auto scalar = Native(-1.25f);
    Write(raw, Header(2) + Tensor("dense.weight", {2, 2}, matrix) + Tensor("scale", {}, scalar));

    network::RemoteModelExport details;
    if (include_graph) details.graph_json = R"({"nodes":[]})";
    details.config.learning_rate = 0.125f;
    details.config.batch_size = 4;
    details.history.loss_history = {0.75f, 0.5f};
    std::string error = "old error";
    const bool exported = network::ExportRemoteModel(raw, package.string(), "remote-job", details, error);
    Check(exported && error.empty(), "export failed: " + error);

    cyxwiz::formats::CyxModelFormat reader;
    cyxwiz::ModelManifest manifest;
    cyxwiz::TrainingConfig config;
    cyxwiz::TrainingHistory history;
    cyxwiz::ImportOptions options;
    options.load_training_history = true;
    std::string graph;
    network::RemoteModelWeights actual;
    std::map<std::string, cyxwiz::TensorDType> types;
    const bool extracted = reader.Extract(package.string(), manifest, graph, config, &history,
                                          actual.weights, actual.shapes, nullptr, options, &types);
    Check(extracted, "reopen failed: " + reader.GetLastError());
    Check(manifest.model_name == "remote-job" && manifest.num_parameters == 5 &&
              manifest.has_graph == include_graph && graph == details.graph_json,
          "graph presence and parameter count");
    Check(manifest.has_training_history && !manifest.has_optimizer_state &&
              history.loss_history == details.history.loss_history &&
              config.learning_rate == details.config.learning_rate && config.batch_size == 4,
          "export metadata, settings and history");
    // The reports are not epochs: the file says the best epoch is not known,
    // where one that says nothing is an older Engine's and counts from 0.
    const auto written = cyxwiz::formats::CyxModelFormat::HistoryToJson(details.history);
    Check(written.at("loss").size() == 2 &&
              written.at("best") == nlohmann::json{{"by", cyxwiz::kBestNotKnown}, {"epoch", 0}},
          "a history without a best says so: " + written.dump());
    Check(history.best_by == cyxwiz::kBestNotKnown && history.best_epoch == 0 &&
              history.best_loss == std::numeric_limits<float>::max(),
          "and the package says it: " + history.best_by + ", epoch " + std::to_string(history.best_epoch));
    Check(actual.weights.size() == 2 && actual.shapes.at("dense.weight") == std::vector<int64_t>{2, 2} &&
              actual.shapes.at("scale").empty(), "preserve named matrix and scalar shapes");
    Check(types.at("dense.weight") == cyxwiz::TensorDType::Float32 &&
              types.at("scale") == cyxwiz::TensorDType::Float32 &&
              actual.weights.at("dense.weight") == std::vector<uint8_t>(matrix.begin(), matrix.end()) &&
              actual.weights.at("scale") == std::vector<uint8_t>(scalar.begin(), scalar.end()),
          "preserve Float32 payload bits");
}

void CheckMalformed(const fs::path& raw, const fs::path& package) {
    const auto value = Native(2.0f);
    const auto field = Tensor("weight", {1}, value);
    const auto valid = Header(1) + field;
    network::RemoteModelWeights kept;
    std::string error;
    Write(raw, valid);
    Check(network::ReadRemoteModelWeights(raw, kept, error), "read one complete tensor");
    const auto reject = [&](const std::string& bytes, const char* reason) {
        Write(raw, bytes);
        Check(!network::ReadRemoteModelWeights(raw, kept, error) && !error.empty(), reason);
        Check(kept.num_parameters == 1 && kept.weights.size() == 1 && kept.weights.count("weight") &&
                  kept.shapes.at("weight") == std::vector<int64_t>{1}, "no partial result");
    };
    reject("", "empty file");
    reject("BAD!" + valid.substr(4), "bad magic");
    reject(Header(0), "empty inventory");
    reject(Header(std::numeric_limits<uint32_t>::max()), "excess tensor count");
    reject(Header(2) + field, "missing second tensor");
    reject(Header(2) + field + field, "duplicate name");
    reject(Header(1) + Native(std::numeric_limits<uint32_t>::max()), "impossible name length");
    reject(Header(1) + Tensor("", {1}, value), "empty name");
    reject(Header(1) + Tensor(std::string("x\0y", 3), {1}, value), "embedded null");
    reject(Header(1) + Tensor("\xff", {1}, value), "invalid UTF-8");
    reject(Header(1) + Tensor("x", {0}, ""), "zero extent");
    reject(Header(1) + Tensor("x", {1, 1, 1, 1, 1, 1, 1, 1, 1}, value), "invalid rank");
    reject(Header(1) + Tensor("x", {std::numeric_limits<uint64_t>::max()}, value), "dimension range");
    reject(Header(1) + Tensor("x", {65536, 65536}, value), "element count exceeds package capacity");
    reject(Header(1) + Tensor("x", {uint64_t{1} << 62, 4}, value), "overflowing shape product");
    reject(Header(1) + Tensor("x", {2}, value), "byte count mismatch");
    reject(valid.substr(0, valid.size() - 1), "truncated payload");
    reject(valid + "x", "trailing data");

    Write(raw, valid);
    Write(package, "kept");
    const auto expect_preserved = [&](const network::RemoteModelExport& details) {
        Check(!network::ExportRemoteModel(raw, package.string(), "job", details, error) &&
                  !error.empty(), "reject non-finite archive metadata");
        std::ifstream original(package, std::ios::binary);
        std::string text;
        Check(std::getline(original, text) && text == "kept", "preserve file on invalid metadata");
    };
    network::RemoteModelExport invalid;
    invalid.history.loss_history = {std::numeric_limits<float>::quiet_NaN()};
    expect_preserved(invalid);
    invalid.history.loss_history.clear();
    invalid.config.learning_rate = std::numeric_limits<float>::infinity();
    expect_preserved(invalid);

    // Distinct native names can still collide after package filename conversion.
    Write(raw, Header(2) + Tensor("a.b", {1}, value) + Tensor("a_b", {1}, value));
    Check(!network::ExportRemoteModel(raw, package.string(), "job", {}, error) && !error.empty(),
          "surface writer rejection");
    std::ifstream original(package, std::ios::binary);
    std::string text;
    Check(std::getline(original, text) && text == "kept", "failed export preserves existing destination");
}
}  // namespace

int main() {
    try {
        const auto cache = cyxwiz::UserCacheDir();
        Check(!cache.empty(), "resolve the test scratch cache");
        const auto dir = cache / "remote_model_weights";
        Check(fs::create_directories(dir), "reserve scratch directory");
        const auto raw = dir / "download.weights";
        const auto package = dir / "trained.cyxmodel";
        CheckPackage(raw, package, true);
        CheckPackage(raw, package, false);
        CheckMalformed(raw, package);
        Check(fs::remove(raw) && fs::remove(package) && fs::remove(dir), "remove fixture and package");
        std::cout << "Remote model weight checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
