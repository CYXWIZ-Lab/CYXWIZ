// The graph of a published model, made from its config.json by a model layout:
// it compiles, takes every weight and gives PyTorch's scores (TOFIX283 283.4b).
// Fixtures: tests/computation_truth/reference/generate_published_lm_fixture.py.
#include "oracle/oracle_test.h"

#include "core/graph_document.h"
#include "core/model_builder.h"
#include "core/model_graph_compile.h"
#include "core/model_layout.h"
#include "core/weight_start.h"
#include "gui/loaders/data_loader.h"

#include <cyxwiz/sequential.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Graph-only: no file loaders, so datasets are not read.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string&) { return FileCategory::Tabular; }
}  // namespace cyxwiz::loaders

namespace {

namespace ml = cyxwiz::model_layout;
using cyxwiz::Tensor;
using Json = nlohmann::json;

int checks = 0, failures = 0;

bool Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAILED: " << what << "\n";
    }
    return ok;
}

Json ReadJson(const std::filesystem::path& path) {
    std::ifstream in(path);
    return in ? Json::parse(in) : Json();
}

bool CompileFromLayout(const Json& config, cyxwiz::TrainingConfiguration& compiled, std::string& error) {
    const auto layouts = ml::All();
    const ml::Layout* layout = ml::ForModel(*layouts, config.dump());
    if (!layout) {
        error = "no layout reads this model_type";
        return false;
    }
    std::string graph;
    return ml::BuildGraph(*layout, config.dump(), graph, error) && cyxwiz::CompileModelGraph(graph, compiled, error);
}

void CheckFixture(const std::filesystem::path& fixture, size_t layers, size_t zero_biases) {
    const std::string name = fixture.filename().string() + ": ";
    const Json config = ReadJson(fixture / "config.json"), expected = ReadJson(fixture / "expected.json");
    if (!Check(config.is_object() && expected.is_object(), name + "its files are there")) return;
    std::string error;
    cyxwiz::TrainingConfiguration compiled;
    if (!Check(CompileFromLayout(config, compiled, error), name + "the graph is made and compiles: " + error)) return;
    auto built = cyxwiz::BuildExecutableFromConfig(compiled);
    if (!Check(built.ok() && built.model, name + "the model is built: " + built.error_message)) return;
    cyxwiz::weight_match::Report report;
    const bool started = cyxwiz::StartFromWeightsFile(fixture / "model.safetensors", *built.model,
                                                      built.module_provenance, report, error);
    Check(started && report.loaded == layers && report.fresh == 0 && report.unused.empty(),
          name + "every layer takes its weights, every tensor is used: " + report.Summary() + " " + error);
    size_t zeros = 0;
    for (const auto& row : report.layers)
        for (const auto& entry : row.file_entries)
            zeros += entry.find("self_attn.o_proj.bias: not in the file, zeros") != std::string::npos;
    Check(zeros == zero_biases, name + "the report names the biases that are zeros: " + std::to_string(zeros));
    built.model->SetTraining(false);
    const auto ids = expected.at("ids").get<std::vector<int64_t>>();
    const auto want = expected.at("logits").get<std::vector<float>>();
    const Tensor output = built.model->Forward(Tensor({1, ids.size()}, ids.data(), cyxwiz::DataType::Int64));
    if (!Check(output.NumElements() == want.size(), name + "a score for every token")) return;
    float gap = 0.0f;
    for (size_t i = 0; i < want.size(); ++i) gap = std::max(gap, std::fabs(output.Data<float>()[i] - want[i]));
    std::cout << name << "largest difference from PyTorch's scores " << gap << "\n";
    Check(gap < 1e-4f, name + "the scores are PyTorch's");
}

void CheckGraph(const std::filesystem::path& fixture) {
    Json config = ReadJson(fixture / "config.json");
    const auto layouts = ml::All();
    const ml::Layout* layout = ml::ForModel(*layouts, config.dump());
    if (!Check(layout != nullptr, "the Engine has a layout for llama")) return;
    config["import"] = {{"context_length", 12}, {"tokenizer", "C:/models/tokenizer.json"}};
    std::string text, error;
    cyxwiz::GraphDocument graph;
    if (!Check(ml::BuildGraph(*layout, config.dump(), text, error) && cyxwiz::ParseGraphDocument(text, graph, error),
               "Studio's loader reads the graph: " + error))
        return;
    const auto settings = [&](const std::string& name) {
        const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto& node) { return node.name == name; });
        return found == graph.nodes.end() ? std::map<std::string, std::string>{} : found->parameters;
    };
    Check(graph.nodes.size() == 11 && graph.links.size() == 11,
          "eleven nodes, eleven links: " + std::to_string(graph.nodes.size()) + ", " + std::to_string(graph.links.size()));
    Check(settings("Tokens")["max_length"] == "12" && settings("Batches")["max_sequence_length"] == "12" &&
              settings("Tokens")["vocab_file"] == "C:/models/tokenizer.json",
          "the import's own context and tokenizer are in the graph");
    auto block = settings("model.layers.1");
    Check(block["num_kv_heads"] == "2" && block["rope_base"] == "100000.0" && block["norm_eps"] == "1e-05" &&
              block["attention_bias"] == "false" && block["dim_feedforward"] == "24",
          "a block's settings are the model's");

    // What the layout does not build is refused, with the setting's name
    const auto refused = [&](const std::string& key, const Json& value, const std::string& reason) {
        Json changed = config;
        if (value.is_discarded()) changed.erase(key);
        else changed[key] = value;
        std::string kept = "kept", why;
        Check(!ml::BuildGraph(*layout, changed.dump(), kept, why) && why.find(reason) != std::string::npos && kept == "kept",
              "refused for " + key + ": " + why);
    };
    refused("rope_scaling", Json{{"rope_type", "llama3"}, {"factor", 8.0}}, "rope_scaling is {");
    refused("rope_parameters", Json{{"rope_type", "yarn"}, {"rope_theta", 1.0}}, "rope_parameters.rope_type is yarn");
    refused("use_sliding_window", true, "use_sliding_window is true");
    refused("hidden_act", "gelu", "hidden_act is gelu");
    refused("tie_word_embeddings", false, "tie_word_embeddings is false");
    refused("vocab_size", Json(Json::value_t::discarded), "has no vocab_size");
    refused("hidden_size", Json::array({1, 2}), "hidden_size is not a single value");
    refused("num_hidden_layers", 0, "0 blocks");
    refused("num_hidden_layers", 100'000, "more than");
    Json older = config;  // an older file: no key/value heads, the base at the top
    older.erase("num_key_value_heads");
    older.erase("rope_parameters");
    older["rope_theta"] = 5000;
    Check(ml::BuildGraph(*layout, older.dump(), text, error) && cyxwiz::ParseGraphDocument(text, graph, error) &&
              settings("model.layers.0")["num_kv_heads"] == "4" && settings("model.layers.0")["rope_base"] == "5000",
          "an older file's settings are read: " + error);
    Check(!ml::ForModel(*layouts, R"({"model_type": "mamba"})") && !ml::ForModel(*layouts, "[]"),
          "no layout for another model_type");
}

ml::Layout ReadGraph(const std::string& graph, std::string& error) {
    ml::Layout layout;
    ml::Read(R"({"format": "cyxwiz-model-layout-v1", "name": "x", "weights": {"W": "w"}, "graph": )" + graph + "}", layout, error);
    return layout;
}

void CheckMistakes() {
    // Refused when the file is read, with the place
    const auto refused = [](const std::string& graph, const std::string& reason) {
        std::string error;
        Check(ReadGraph(graph, error).name.empty() && error.find(reason) != std::string::npos,
              "refused with " + reason + ": " + error);
    };
    refused("[]", "\"graph\"");
    refused(R"([{"node": "Embeding", "name": "a"}])", "there is no node \"Embeding\"");
    refused(R"([{"node": "Embedding", "name": "a", "settings": {"embeding_dim": 3}}])", "no setting \"embeding_dim\"");
    refused(R"([{"node": "Data Loader", "name": "a", "settings": {"generation_preview_mode": "chat", "generation_preview_heat": "1"}}])",
            "no setting \"generation_preview_heat\"");
    refused(R"([{"node": "Embedding", "name": "a", "settings": {"embedding_dim": {"key": "d"}}}])", "unknown setting \"key\"");
    refused(R"([{"node": "Embedding", "name": "a", "settings": {"embedding_dim": [3]}}])", "not a single value");
    refused(R"([{"node": "Embedding", "name": "a", "from": "b"}])", "\"from\"");
    refused(R"([{"nodes": [{"node": "Embedding", "name": "a"}]}])", "\"repeat\"");

    // Refused when the graph is made
    const auto unmade = [](const std::string& graph, const std::string& reason) {
        std::string error, text;
        const ml::Layout layout = ReadGraph(graph, error);
        Check(!layout.name.empty() && !ml::BuildGraph(layout, "{}", text, error) && error.find(reason) != std::string::npos,
              "not made, " + reason + ": " + error);
    };
    unmade(R"([{"node": "Embedding", "name": "a", "from": ["b"]}])", "follows b, which is not before it");
    unmade(R"([{"node": "Embedding", "name": "a"}, {"node": "LayerNorm", "name": "b", "from": [{"node": "a", "pin": "Side"}]}])",
           "a has no output Side");
    unmade(R"([{"node": "Embedding", "name": "a"}, {"node": "Embedding", "name": "a"}])", "two nodes are named a");
    unmade(R"([{"node": "Embedding", "name": "a"}, {"node": "LayerNorm", "name": "b", "from": ["a", "a", "a"]}])", "inputs");
}

// A real published model, when this PC has one. CYXWIZ_PUBLISHED_LM_DIR: a folder
// with config.json and model.safetensors. CYXWIZ_PUBLISHED_LM_SCORES: what PyTorch
// gives, as {"items": [{"ids", "argmax", "top_ids", "top_logits"}]}: the best token
// at every position, and the last position's highest scores.
void CheckDownloadedModel() {
    const char* folder = std::getenv("CYXWIZ_PUBLISHED_LM_DIR");
    const char* scores = std::getenv("CYXWIZ_PUBLISHED_LM_SCORES");
    if (!folder || !scores) {
        std::cout << "A downloaded model: skipped (set CYXWIZ_PUBLISHED_LM_DIR and CYXWIZ_PUBLISHED_LM_SCORES)\n";
        return;
    }
    const Json config = ReadJson(std::filesystem::path(folder) / "config.json"), truth = ReadJson(scores);
    if (!Check(config.is_object() && truth.is_object(), "the downloaded model's config and scores are there")) return;

    std::string error;
    cyxwiz::TrainingConfiguration compiled;
    if (!Check(CompileFromLayout(config, compiled, error), "its graph is made and compiles: " + error)) return;
    auto built = cyxwiz::BuildExecutableFromConfig(compiled);
    if (!Check(built.ok() && built.model, "it is built: " + built.error_message)) return;
    cyxwiz::weight_match::Report report;
    const bool started = cyxwiz::StartFromWeightsFile(std::filesystem::path(folder) / "model.safetensors", *built.model,
                                                      built.module_provenance, report, error);
    std::cout << report.Summary() << ", " << report.tensors.size() << " tensors\n";
    if (!Check(started && report.fresh == 0 && report.unused.empty(), "every tensor reaches the model: " + error)) return;
    built.model->SetTraining(false);

    size_t positions = 0, same = 0;
    float gap = 0.0f;
    for (const auto& item : truth.at("items")) {
        const auto ids = item.at("ids").get<std::vector<int64_t>>();
        const auto best = item.at("argmax").get<std::vector<int64_t>>();
        const auto top_ids = item.at("top_ids").get<std::vector<size_t>>();
        const auto top_scores = item.at("top_logits").get<std::vector<float>>();
        const Tensor output = built.model->Forward(Tensor({1, ids.size()}, ids.data(), cyxwiz::DataType::Int64));
        const size_t vocabulary = output.Shape().back();
        const float* values = output.Data<float>();
        for (size_t at = 0; at < ids.size(); ++at) {
            const float* row = values + at * vocabulary;
            same += std::max_element(row, row + vocabulary) - row == best.at(at);
            ++positions;
        }
        const float* last = values + (ids.size() - 1) * vocabulary;
        for (size_t i = 0; i < top_ids.size(); ++i) gap = std::max(gap, std::fabs(last[top_ids[i]] - top_scores[i]));
    }
    std::cout << "the same best token at " << same << " of " << positions << " positions; largest score difference " << gap << "\n";
    Check(positions > 0 && same == positions, "PyTorch's best token at every position");
    Check(gap < 1e-2f, "PyTorch's highest scores");
}

}  // namespace

int main() {
    if (!Check(cyxwiz::test::BeginOracleTest("test_model_layout_graph"), "requested test device")) return 1;
    const std::filesystem::path fixtures = CYXWIZ_PUBLISHED_LM_FIXTURES;
    CheckMistakes();
    CheckGraph(fixtures / "published_lm");
    CheckFixture(fixtures / "published_lm", 4, 0);
    CheckFixture(fixtures / "published_lm_qwen2", 4, 2);
    CheckDownloadedModel();
    if (failures) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "A published model's graph from its settings: " << checks << " checks\n";
    return 0;
}
