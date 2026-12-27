// The LayerNorm node set to RMS normalization (norm_type=rms_norm, TOFIX283
// 283.2): its module's values and gradients, the settings check, and a whole
// published language model built from nodes, whose scores are PyTorch's.
// Fixture: tests/computation_truth/reference/generate_published_lm_fixture.py.
#include "oracle/oracle_test.h"

#include "core/graph_compiler.h"
#include "core/model_builder.h"
#include "core/model_exporter.h"
#include "core/model_graph_compile.h"
#include "core/model_importer.h"
#include "core/rl_placement_plan.h"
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
#include <map>
#include <string>
#include <vector>

// Graph-only: no file loaders, so datasets are not read.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string&) { return FileCategory::Tabular; }
}  // namespace cyxwiz::loaders

namespace {

using cyxwiz::Tensor;
using Json = nlohmann::json;
using Parameters = std::map<std::string, std::string>;

int checks = 0;
int failures = 0;

bool Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
    return ok;
}

float LargestGap(const Tensor& got, const std::vector<float>& want) {
    if (got.NumElements() != want.size()) return INFINITY;
    const float* values = got.Data<float>();
    float gap = 0.0f;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(values[i])) return INFINITY;
        gap = std::max(gap, std::fabs(values[i] - want[i]));
    }
    return gap;
}

std::vector<float> Values(const Tensor& tensor) {
    const float* values = tensor.Data<float>();
    return {values, values + tensor.NumElements()};
}

// y = x / sqrt(mean(x^2) + eps) * gamma, in double, `size` values at a time
std::vector<float> ByHand(const std::vector<float>& x, const std::vector<float>& gamma, double eps) {
    std::vector<float> y(x.size());
    for (size_t row = 0; row < x.size(); row += gamma.size()) {
        double sum = 0.0;
        for (size_t i = 0; i < gamma.size(); ++i) sum += double(x[row + i]) * x[row + i];
        const double rms = std::sqrt(sum / double(gamma.size()) + eps);
        for (size_t i = 0; i < gamma.size(); ++i) y[row + i] = float(x[row + i] / rms * gamma[i]);
    }
    return y;
}

void CheckModule() {
    const std::vector<float> x = {0.5f, -1.0f, 2.0f, 0.25f, 1.5f, -0.75f, 3.0f, 0.1f, -2.0f, 1.0f, 0.6f, -0.4f};
    const std::vector<float> gamma = {0.5f, 1.5f, -0.25f, 2.0f, 1.0f, 0.75f};
    const std::vector<float> dy = {1.0f, -0.5f, 0.25f, 2.0f, -1.0f, 0.5f, 0.3f, 0.7f, -0.2f, 1.1f, -0.9f, 0.4f};
    constexpr double kEps = 1e-5;
    // One trailing dimension of 6, and the same six as [2, 3]
    for (const auto& [shape, sizes] : std::vector<std::pair<std::vector<size_t>, std::vector<int>>>{
             {{2, 6}, {6}}, {{2, 2, 3}, {2, 3}}}) {
        cyxwiz::RMSNormModule module(sizes, float(kEps));
        const std::string name = module.GetName() + ": ";
        module.SetParameters({{"gamma", Tensor({6}, gamma.data(), cyxwiz::DataType::Float32)}});
        const Tensor y = module.Forward(Tensor(shape, x.data(), cyxwiz::DataType::Float32));
        Check(y.Shape() == shape && LargestGap(y, ByHand(x, gamma, kEps)) < 1e-6f, name + "values by hand");
        const Tensor dx = module.Backward(Tensor(shape, dy.data(), cyxwiz::DataType::Float32));

        const auto loss = [&](const std::vector<float>& at, const std::vector<float>& scale) {
            const std::vector<float> out = ByHand(at, scale, kEps);
            double sum = 0.0;
            for (size_t i = 0; i < out.size(); ++i) sum += double(out[i]) * dy[i];
            return sum;
        };
        const auto slope = [&](std::vector<float> at, std::vector<float> scale, bool of_gamma, size_t i) {
            constexpr float kStep = 1e-2f;
            std::vector<float>& moved = of_gamma ? scale : at;
            const float middle = moved[i];
            moved[i] = middle + kStep;
            const double up = loss(at, scale);
            moved[i] = middle - kStep;
            return float((up - loss(at, scale)) / (2.0 * kStep));
        };
        std::vector<float> want_dx, want_dgamma;
        for (size_t i = 0; i < x.size(); ++i) want_dx.push_back(slope(x, gamma, false, i));
        for (size_t i = 0; i < gamma.size(); ++i) want_dgamma.push_back(slope(x, gamma, true, i));
        Check(dx.Shape() == shape && LargestGap(dx, want_dx) < 1e-3f, name + "the input's gradient");
        const auto gradients = module.GetGradients();
        Check(gradients.size() == 1 && gradients.count("gamma") && LargestGap(gradients.at("gamma"), want_dgamma) < 1e-3f,
              name + "the scale's gradient");
        Check(module.GetParameters().size() == 1, name + "its only weight is the scale");
    }
    cyxwiz::RMSNormModule plain({6}, float(kEps), false);
    Check(!plain.HasParameters() && plain.GetParameters().empty() && plain.GetGradients().empty(),
          "without a learned scale it has no weights");
    bool refused = false;
    try {
        plain.Forward(Tensor({3, 4}, x.data(), cyxwiz::DataType::Float32));
    } catch (const std::exception&) {
        refused = true;
    }
    Check(refused, "an input of another width is refused");
}

// The model's graph as a user draws it, from its config.json: every node named
// as the file names its modules.
std::string PublishedGraph(const Json& config, size_t length, const Parameters& norm_changes = {}) {
    const auto text = [&](const char* key) { return config.at(key).dump(); };
    // Older files keep rope_theta at the top, newer ones in rope_parameters.
    const std::string rope_base = (config.contains("rope_theta") ? config : config.at("rope_parameters")).at("rope_theta").dump();
    const std::string width = text("hidden_size"), vocabulary = text("vocab_size"), eps = text("rms_norm_eps");
    Json graph{{"nodes", Json::array()}, {"links", Json::array()}};
    int id = 0;
    const auto node = [&](gui::NodeType type, const std::string& name, const Parameters& parameters) {
        graph["nodes"].push_back({{"id", ++id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
        return id;
    };
    const auto link = [&](int from, int to) {
        graph["links"].push_back({{"id", 100 + int(graph["links"].size())}, {"from_node", from}, {"to_node", to}});
    };
    const int ids = node(gui::NodeType::DataInput, "Token ids",
                         {{"dataset_name", "published_lm_scores"}, {"shape", "[" + std::to_string(length) + "]"},
                          {"create_causal_lm_targets", "true"}, {"max_sequence_length", std::to_string(length)}});
    int last = node(gui::NodeType::Embedding, "model.embed_tokens", {{"num_embeddings", vocabulary}, {"embedding_dim", width}});
    link(ids, last);
    for (int block = 0; block < config.at("num_hidden_layers").get<int>(); ++block) {
        const int next = node(gui::NodeType::TransformerDecoder, "model.layers." + std::to_string(block),
                              {{"d_model", width}, {"num_heads", text("num_attention_heads")},
                               {"num_kv_heads", text("num_key_value_heads")}, {"dim_feedforward", text("intermediate_size")},
                               {"dropout", "0"}, {"norm_first", "true"}, {"norm_type", "rms_norm"}, {"norm_eps", eps},
                               {"ffn_type", "gated"}, {"ffn_activation", "silu"}, {"ffn_bias", "false"},
                               {"attention_bias", "false"}, {"position_encoding", "rope"},
                               {"rope_base", rope_base}});
        link(last, next);
        last = next;
    }
    Parameters norm = {{"norm_type", "rms_norm"}, {"eps", eps}};
    for (const auto& [key, value] : norm_changes) norm[key] = value;
    const int final_norm = node(gui::NodeType::LayerNorm, "model.norm", norm);
    link(last, final_norm);
    const int head = node(gui::NodeType::TimeDistributed, "lm_head", {{"units", vocabulary}, {"tie_embedding", "true"}});
    link(final_norm, head);
    link(head, node(gui::NodeType::Output, "Scores", {{"num_classes", vocabulary}}));
    const int loss = node(gui::NodeType::CrossEntropyLoss, "Loss", {});
    link(head, loss);
    link(ids, loss);
    link(node(gui::NodeType::Adam, "Adam", {{"learning_rate", "0.001"}}), loss);
    return graph.dump();
}

void CheckPublishedModel(const std::filesystem::path& fixture) {
    const auto read = [&](const char* name) {
        std::ifstream in(fixture / name);
        return in ? Json::parse(in) : Json();
    };
    const Json config = read("config.json"), expected = read("expected.json");
    if (!Check(config.is_object() && expected.is_object(), "the published model's files are there")) return;
    const auto want = expected.at("logits").get<std::vector<float>>();
    const auto ids = expected.at("ids").get<std::vector<int64_t>>();
    const Tensor input({1, ids.size()}, ids.data(), cyxwiz::DataType::Int64);
    const std::filesystem::path weights = fixture / "model.safetensors";
    std::string error;

    const std::string graph = PublishedGraph(config, ids.size());
    cyxwiz::TrainingConfiguration compiled;
    if (!Check(cyxwiz::CompileModelGraph(graph, compiled, error), "the graph compiles: " + error)) return;
    auto built = cyxwiz::BuildExecutableFromConfig(compiled);
    if (!Check(built.ok() && built.model, "the model is built: " + built.error_message)) return;
    cyxwiz::weight_match::Report report;
    const bool started = cyxwiz::StartFromWeightsFile(weights, *built.model, built.module_provenance, report, error);
    Check(started && report.loaded == 4 && report.fresh == 0 && report.unused.empty(),
          "every layer takes its weights, every tensor is used: " + report.Summary() + " " + error);
    built.model->SetTraining(false);
    const float gap = LargestGap(built.model->Forward(input), want);
    std::cout << "largest difference from PyTorch's scores: " << gap << "\n";
    Check(gap < 1e-4f, "the scores are PyTorch's: largest difference " + std::to_string(gap));

    // LayerNorm there takes the mean out and wants a bias: the report says so
    compiled = {};
    Check(cyxwiz::CompileModelGraph(PublishedGraph(config, ids.size(), {{"norm_type", "layer_norm"}}), compiled, error),
          "the same graph with layer_norm compiles: " + error);
    auto other = cyxwiz::BuildExecutableFromConfig(compiled);
    if (!Check(other.ok(), "the model with layer_norm is built: " + other.error_message)) return;
    cyxwiz::StartFromWeightsFile(weights, *other.model, other.module_provenance, report, error);
    Check(report.loaded == 3 && report.fresh == 1,
          "with layer_norm the last norm starts fresh: " + report.Summary());

    compiled = {};
    error.clear();
    Check(!cyxwiz::CompileModelGraph(PublishedGraph(config, ids.size(), {{"norm_type", "batch"}}), compiled, error) &&
              error.find("norm_type must be layer_norm or rms_norm") != std::string::npos,
          "another norm_type is refused, naming the setting: " + error);

    // A package keeps the setting: the model read back gives the same scores
    compiled = {};
    Check(cyxwiz::CompileModelGraph(graph, compiled, error), "the graph compiles again");
    auto source = cyxwiz::BuildSequentialFromConfig(compiled);
    if (!Check(source.ok() && source.model, "the layer stack is built: " + source.error_message)) return;
    const std::filesystem::path package = std::filesystem::temp_directory_path() / "cyxwiz_rms_norm_node.cyxmodel";
    std::filesystem::remove(package);
    cyxwiz::ExportOptions options;
    options.format = cyxwiz::ModelFormat::CyxModel;
    options.include_graph = true;
    options.include_training_history = false;
    options.include_optimizer_state = false;
    const auto exported = cyxwiz::ModelExporter().ExportCyxModel(*source.model, nullptr, nullptr, graph, package.string(), options);
    cyxwiz::SequentialModel imported;
    cyxwiz::ImportOptions strict;
    strict.strict_mode = true;
    const auto result = cyxwiz::ModelImporter().ImportCyxModel(package.string(), imported, strict);
    if (Check(exported.success && result.success, "the package is written and read: " + exported.error_message + result.error_message)) {
        source.model->SetTraining(false);
        imported.SetTraining(false);
        Check(LargestGap(imported.Forward(input), Values(source.model->Forward(input))) == 0.0f,
              "the model read back gives the same scores");
    }
    std::filesystem::remove(package);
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
    std::ifstream config_file(std::filesystem::path(folder) / "config.json"), scores_file(scores);
    if (!Check(config_file.good() && scores_file.good(), "the downloaded model's config and scores are there")) return;
    const Json config = Json::parse(config_file), items = Json::parse(scores_file).at("items");
    size_t longest = 0;
    for (const auto& item : items) longest = std::max(longest, item.at("ids").size());

    std::string error;
    cyxwiz::TrainingConfiguration compiled;
    if (!Check(cyxwiz::CompileModelGraph(PublishedGraph(config, longest), compiled, error), "its graph compiles: " + error)) return;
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
    for (const auto& item : items) {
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

// The reinforcement learning trainers check the tensors their Adam step has.
void CheckTensorCount() {
    const auto count = [](const Parameters& parameters) {
        cyxwiz::CompiledLayer norm;
        norm.type = gui::NodeType::LayerNorm;
        norm.parameters = parameters;
        return cyxwiz::rl_placement_detail::ParameterTensors({norm});
    };
    Check(count({}) == 4 && count({{"norm_type", "rms_norm"}}) == 3 && count({{"elementwise_affine", "false"}}) == 2,
          "the head's two tensors, and a LayerNorm's two, an RMSNorm's one, none without a learned scale");
}

}  // namespace

int main() {
    if (!Check(cyxwiz::test::BeginOracleTest("test_rms_norm_node"), "requested test device")) return 1;
    CheckModule();
    CheckTensorCount();
    CheckPublishedModel(CYXWIZ_PUBLISHED_LM_FIXTURE);
    CheckDownloadedModel();
    if (failures) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "RMS normalization as a node: " << checks << " checks\n";
    return 0;
}
