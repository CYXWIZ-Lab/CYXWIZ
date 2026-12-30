#include "../src/core/transformer_configuration_policy.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_importer.h"
#include "../src/core/graph_compiler.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <map>
#include <string>

namespace cyxwiz {

std::string ReadTreeModelArtifactType(const std::string&, std::string*) {
    return {};
}

} // namespace cyxwiz

namespace cyxwiz::loaders {

DataLoader* GetByCategory(FileCategory) {
    return nullptr;
}

DataLoader* GetByRegisteredDataset(const std::string&) {
    return nullptr;
}

DataLoader* GetByBackendTag(int) {
    return nullptr;
}

const std::vector<DataLoader*>& All() {
    static const std::vector<DataLoader*> loaders;
    return loaders;
}

FileCategory FileCategoryFromString(const std::string&) {
    return FileCategory::Tabular;
}

} // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckNear(float actual,
               float expected,
               float tolerance,
               const std::string& message) {
    if (std::fabs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << message << ": expected=" << expected
                  << " actual=" << actual << "\n";
        std::exit(1);
    }
}

std::string BuildTransformerDecoderGraphJson(
    const std::map<std::string, std::string>& extra_decoder_parameters = {},
    gui::NodeType decoder_type = gui::NodeType::TransformerDecoder) {
    using json = nlohmann::json;
    json graph;
    graph["nodes"] = json::array();
    graph["links"] = json::array();

    graph["nodes"].push_back({
        {"id", 1},
        {"type", static_cast<int>(gui::NodeType::DataInput)},
        {"name", "Input"},
        {"parameters", {
            {"dataset_name", "transformer_decoder_roundtrip_dataset"},
            // A sequence of 4 steps of width 4, as the test feeds ([1, 4, 4]);
            // "[4]" compiled as one step and refused the saved 16-wide head
            // (TOFIX242 F5).
            {"shape", "[4, 4]"}
        }}
    });
    graph["nodes"].push_back({
        {"id", 2},
        {"type", static_cast<int>(decoder_type)},
        {"name", "Decoder"},
        {"parameters", {
            {"d_model", "4"},
            {"num_heads", "2"},
            {"dim_feedforward", "8"},
            {"dropout", "0"},
            {"norm_first", "false"}
        }}
    });
    for (const auto& [key, value] : extra_decoder_parameters) {
        graph["nodes"].back()["parameters"][key] = value;
    }
    graph["nodes"].push_back({
        {"id", 3},
        {"type", static_cast<int>(gui::NodeType::Flatten)},
        {"name", "Flatten"},
        {"parameters", nlohmann::json::object()}
    });
    graph["nodes"].push_back({
        {"id", 4},
        {"type", static_cast<int>(gui::NodeType::Dense)},
        {"name", "Head"},
        {"parameters", {{"units", "2"}}}
    });
    graph["nodes"].push_back({
        {"id", 5},
        {"type", static_cast<int>(gui::NodeType::Output)},
        {"name", "Output"},
        {"parameters", {{"num_classes", "2"}}}
    });
    graph["nodes"].push_back({
        {"id", 6},
        {"type", static_cast<int>(gui::NodeType::MSELoss)},
        {"name", "MSE"},
        {"parameters", json::object()}
    });
    graph["nodes"].push_back({
        {"id", 7},
        {"type", static_cast<int>(gui::NodeType::Adam)},
        {"name", "Adam"},
        {"parameters", {{"learning_rate", "0.001"}}}
    });

    graph["links"].push_back({{"id", 101}, {"from_node", 1}, {"to_node", 2}});
    graph["links"].push_back({{"id", 102}, {"from_node", 2}, {"to_node", 3}});
    graph["links"].push_back({{"id", 103}, {"from_node", 3}, {"to_node", 4}});
    graph["links"].push_back({{"id", 104}, {"from_node", 4}, {"to_node", 5}});
    graph["links"].push_back({{"id", 105}, {"from_node", 4}, {"to_node", 6}});
    graph["links"].push_back({{"id", 106}, {"from_node", 7}, {"to_node", 6}});

    return graph.dump();
}

void CheckTensorValues(const cyxwiz::Tensor& tensor,
                       const cyxwiz::Tensor& expected,
                       const std::string& name) {
    Check(tensor.Shape() == expected.Shape(), name + " shape mismatch");
    const float* actual_data = tensor.Data<float>();
    const float* expected_data = expected.Data<float>();
    for (size_t i = 0; i < tensor.NumElements(); ++i) {
        CheckNear(actual_data[i], expected_data[i], 1e-6f, name);
    }
}

void RunRoundTrip(const std::string& label,
                  const std::map<std::string, std::string>& decoder_parameters,
                  const cyxwiz::TransformerBlockOptions& options,
                  bool norm_first,
                  gui::NodeType decoder_type = gui::NodeType::TransformerDecoder) {
    namespace fs = std::filesystem;

    const fs::path root =
        fs::temp_directory_path() / ("cyxwiz_cyxmodel_transformer_decoder_roundtrip_" + label);
    const fs::path package_path = root / "transformer_decoder.cyxmodel";
    fs::remove_all(root);
    fs::create_directories(root);

    cyxwiz::SequentialModel source;
    const auto heads = decoder_parameters.find("num_heads");
    const int query_heads = heads == decoder_parameters.end() ? 2 : std::stoi(heads->second);
    source.Add<cyxwiz::TransformerDecoderModule>(4, query_heads, 8, 0.0f, norm_first, 0.0f, options);
    source.Add<cyxwiz::FlattenModule>();
    source.Add<cyxwiz::LinearModule>(16, 2, true);

    // A looped block's step embedding starts at zero; give it values so the
    // round trip proves they are saved and loaded (TOFIX124).
    {
        auto params = source.GetParameters();
        bool changed = false;
        for (auto& [name, tensor] : params) {
            if (name.size() < 14 || name.compare(name.size() - 14, 14, "step_embedding") != 0) continue;
            float* data = tensor.MutableData<float>();
            for (size_t i = 0; i < tensor.NumElements(); ++i) data[i] = 0.1f * std::sin(static_cast<float>(i + 1));
            changed = true;
        }
        Check(changed == (options.step_signal == cyxwiz::TransformerStepSignal::StepEmbedding),
              label + ": a step_embedding parameter exists exactly when the step signal is step_embedding");
        if (changed) source.SetParameters(params);
    }

    const auto source_params = source.GetParameters();
    Check(!source_params.empty(),
          "source TransformerDecoder model should expose parameters");

    cyxwiz::ExportOptions export_options;
    export_options.format = cyxwiz::ModelFormat::CyxModel;
    export_options.include_graph = true;
    export_options.include_training_history = false;
    export_options.include_optimizer_state = false;

    cyxwiz::ModelExporter exporter;
    const cyxwiz::ExportResult exported = exporter.ExportCyxModel(
        source,
        nullptr,
        nullptr,
        BuildTransformerDecoderGraphJson(decoder_parameters, decoder_type),
        package_path.string(),
        export_options);
    Check(exported.success,
          "TransformerDecoder .cyxmodel export failed: " +
              exported.error_message);

    cyxwiz::SequentialModel imported;
    cyxwiz::ImportOptions import_options;
    import_options.strict_mode = true;

    cyxwiz::ModelImporter importer;
    const cyxwiz::ImportResult imported_result = importer.ImportCyxModel(
        package_path.string(),
        imported,
        import_options);
    Check(imported_result.success,
          "TransformerDecoder .cyxmodel import failed: " +
              imported_result.error_message);
    Check(imported.Size() == 3,
          "TransformerDecoder .cyxmodel import should rebuild three modules");

    const auto imported_params = imported.GetParameters();
    Check(imported_params.size() == source_params.size(),
          "TransformerDecoder parameter count should round-trip");
    for (const auto& [name, tensor] : source_params) {
        Check(imported_params.count(name) == 1,
              "imported TransformerDecoder parameter missing: " + name);
        CheckTensorValues(imported_params.at(name), tensor, name);
    }

    const float input_values[] = {
        0.2f, -0.1f, 0.4f, 0.7f,
        -0.3f, 0.5f, 0.1f, -0.2f,
        0.6f, 0.2f, -0.4f, 0.3f,
        -0.5f, 0.8f, 0.2f, -0.1f,
    };
    const cyxwiz::Tensor input({1, 4, 4}, input_values,
                               cyxwiz::DataType::Float32);
    const cyxwiz::Tensor source_output = source.Forward(input);
    const cyxwiz::Tensor imported_output = imported.Forward(input);
    CheckTensorValues(imported_output,
                      source_output,
                      "TransformerDecoder imported inference output");

    fs::remove_all(root);
    std::cout << "CyxModel TransformerDecoder round-trip passed: " << label << "\n";
}

}  // namespace

int main() {
    RunRoundTrip("classic", {}, cyxwiz::TransformerBlockOptions{}, false);

    // LLaMA-style block (tofix112): pre-norm, RMSNorm, SwiGLU, no FFN bias.
    // The graph node carries the options; import must rebuild the same block.
    cyxwiz::TransformerBlockOptions llama;
    llama.norm_type = cyxwiz::TransformerNormType::RMSNorm;
    llama.ffn_type = cyxwiz::TransformerFeedForwardType::Gated;
    llama.ffn_activation = cyxwiz::ActivationType::SiLU;
    llama.ffn_bias = false;
    llama.position_encoding = cyxwiz::TransformerPositionEncoding::Rope;
    RunRoundTrip("llama_style",
                 {{"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"},
                  {"ffn_activation", "silu"}, {"ffn_bias", "false"}, {"position_encoding", "rope"}},
                 llama, true);

    // Preset llama_style plus QK-norm and squared ReLU (tofix112 group 1):
    // attention biases absent, q/k norm gammas present, both must round-trip.
    cyxwiz::TransformerBlockOptions modern = llama;
    modern.attention_bias = false;
    modern.qk_norm = true;
    modern.ffn_activation = cyxwiz::ActivationType::SquaredReLU;
    RunRoundTrip("qk_norm_no_attention_bias",
                 {{"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"},
                  {"ffn_activation", "squared_relu"}, {"ffn_bias", "false"}, {"position_encoding", "rope"},
                  {"attention_bias", "false"}, {"qk_norm", "true"}},
                 modern, true);

    // Groups 2-4: multi-query attention, ALiBi, sandwich norm, soft-cap,
    // sliding window, residual init scale; key/value weights are narrower.
    cyxwiz::TransformerBlockOptions gemma = modern;
    gemma.position_encoding = cyxwiz::TransformerPositionEncoding::Alibi;
    gemma.sandwich_norm = true;
    gemma.num_kv_heads = 1;
    gemma.attn_logit_softcap = 2.0f;
    gemma.sliding_window = 3;
    gemma.residual_init_scale = 0.5f;
    RunRoundTrip("mqa_alibi_sandwich",
                 {{"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"},
                  {"ffn_activation", "squared_relu"}, {"ffn_bias", "false"}, {"position_encoding", "alibi"},
                  {"attention_bias", "false"}, {"qk_norm", "true"}, {"sandwich_norm", "true"},
                  {"num_kv_heads", "1"}, {"attn_logit_softcap", "2"}, {"sliding_window", "3"},
                  {"residual_init_scale", "0.5"}},
                 gemma, true);
    cyxwiz::TransformerBlockOptions parallel = llama;
    parallel.block_layout = cyxwiz::TransformerBlockLayout::Parallel;
    RunRoundTrip("parallel",
                 {{"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"},
                  {"ffn_activation", "silu"}, {"ffn_bias", "false"}, {"position_encoding", "rope"},
                  {"block_layout", "parallel"}},
                 parallel, true);

    // Cyx Transformer Decoder (TOFIX124): the looped block and its step
    // signal are rebuilt from the graph node; the step embedding is a saved
    // parameter. Repeat 1 is the plain block.
    {
        const auto cyx = gui::NodeType::CyxTransformerDecoder;
        // Same model width, sequence and four query heads. Only K/V sharing
        // changes. Verify both serialized projections and loaded predictions.
        for (const int kv_heads : {0, 4, 2, 1}) {
            cyxwiz::TransformerBlockOptions grouped;
            grouped.repeat = 2;
            grouped.num_kv_heads = kv_heads;
            RunRoundTrip("cyx_repeat2_kv" + std::to_string(kv_heads),
                         {{"num_heads", "4"}, {"num_kv_heads", std::to_string(kv_heads)}, {"repeat", "2"}},
                         grouped, false, cyx);
        }
        cyxwiz::TransformerBlockOptions looped;
        looped.repeat = 3;
        looped.step_signal = cyxwiz::TransformerStepSignal::StepEmbedding;
        RunRoundTrip("cyx_repeat3_step_embedding",
                     {{"norm_first", "true"}, {"repeat", "3"}, {"step_signal", "step_embedding"}},
                     looped, true, cyx);
        cyxwiz::TransformerBlockOptions injected = llama;
        injected.repeat = 2;
        injected.step_signal = cyxwiz::TransformerStepSignal::InputInjection;
        RunRoundTrip("cyx_repeat2_input_injection",
                     {{"norm_first", "true"}, {"norm_type", "rms_norm"}, {"ffn_type", "gated"},
                      {"ffn_activation", "silu"}, {"ffn_bias", "false"}, {"position_encoding", "rope"},
                      {"repeat", "2"}, {"step_signal", "input_injection"}},
                     injected, true, cyx);
        RunRoundTrip("cyx_repeat1", {{"repeat", "1"}, {"step_signal", "none"}},
                     cyxwiz::TransformerBlockOptions{}, false, cyx);
    }

    // residual_init_scale scales only the residual output projections at
    // construction: with 0.001 every W_o and FFN-down weight lies within
    // 0.001 x its initialization bound while W_q keeps its full range.
    {
        cyxwiz::TransformerBlockOptions scaled;
        scaled.residual_init_scale = 0.001f;
        cyxwiz::TransformerDecoderLayer layer(16, 4, 32, 0.0f, true, 0.0f, scaled);
        const auto params = layer.GetParameters();
        const auto max_abs = [&](const std::string& name) {
            const cyxwiz::Tensor& t = params.at(name);
            const float* data = t.Data<float>();
            float m = 0.0f;
            for (size_t i = 0; i < t.NumElements(); ++i) m = std::max(m, std::fabs(data[i]));
            return m;
        };
        cyxwiz::TransformerDecoderLayer reference(16, 4, 32, 0.0f, true, 0.0f, cyxwiz::TransformerBlockOptions{});
        const auto reference_params = reference.GetParameters();
        const auto reference_max = [&](const std::string& name) {
            const cyxwiz::Tensor& t = reference_params.at(name);
            const float* data = t.Data<float>();
            float m = 0.0f;
            for (size_t i = 0; i < t.NumElements(); ++i) m = std::max(m, std::fabs(data[i]));
            return m;
        };
        Check(max_abs("self_attn.W_o") < 0.01f * reference_max("self_attn.W_o"), "residual_init_scale must scale W_o");
        Check(max_abs("linear2.weights") < 0.01f * reference_max("linear2.weights"),
              "residual_init_scale must scale the FFN down projection");
        Check(max_abs("self_attn.W_q") > 0.1f * reference_max("self_attn.W_q"), "residual_init_scale must not scale W_q");
        Check(max_abs("linear1.weights") > 0.1f * reference_max("linear1.weights"),
              "residual_init_scale must not scale the FFN up projection");
    }

    // Policy: invalid choices fail closed with the field named; the encoder
    // rejects block options it does not implement instead of ignoring them.
    using cyxwiz::ResolveInvalidTransformerConfigurationReason;
    const auto reason = [](gui::NodeType type, std::map<std::string, std::string> params) {
        params.emplace("d_model", "4");
        params.emplace("num_heads", "2");
        return ResolveInvalidTransformerConfigurationReason(type, params);
    };
    Check(!reason(gui::NodeType::TransformerDecoder, {{"ffn_activation", "swish"}, {"norm_type", "RMSNorm"}}),
          "aliases swish and RMSNorm are accepted");
    const auto bad_activation = reason(gui::NodeType::TransformerDecoder, {{"ffn_activation", "softmax"}});
    Check(bad_activation && bad_activation->find("ffn_activation") != std::string::npos,
          "softmax is rejected as a feed-forward activation");
    const auto bad_eps = reason(gui::NodeType::TransformerDecoder, {{"norm_eps", "0"}});
    Check(bad_eps && bad_eps->find("norm_eps") != std::string::npos, "norm_eps must be positive");
    const auto encoder = reason(gui::NodeType::TransformerEncoder, {{"ffn_type", "gated"}});
    Check(encoder && encoder->find("TransformerDecoder") != std::string::npos,
          "the encoder rejects block options it does not implement");
    Check(!reason(gui::NodeType::TransformerEncoder, {{"ffn_type", "mlp"}, {"norm_type", "layer_norm"}}),
          "the encoder accepts explicit classic values");
    const auto odd_rope = reason(gui::NodeType::TransformerDecoder,
                                 {{"position_encoding", "rope"}, {"d_model", "6"}, {"num_heads", "2"}});
    Check(odd_rope && odd_rope->find("even head width") != std::string::npos,
          "rope needs an even head width");
    const auto low_base = reason(gui::NodeType::TransformerDecoder, {{"position_encoding", "rope"}, {"rope_base", "1"}});
    Check(low_base && low_base->find("rope_base") != std::string::npos, "rope_base must exceed 1");

    // Cyx Transformer Decoder policy (TOFIX124): repeat 1-64, a known step
    // signal that needs repeat above 1; only the Cyx node loops.
    {
        const auto cyx = gui::NodeType::CyxTransformerDecoder;
        Check(!reason(cyx, {{"repeat", "4"}, {"step_signal", "step_embedding"}}), "Cyx repeat 4 + step_embedding");
        Check(!reason(cyx, {{"repeat", "64"}, {"step_signal", "input_injection"}}), "Cyx repeat 64 + input_injection");
        Check(!reason(cyx, {}), "Cyx defaults are the plain block");
        for (const std::string bad : {"0", "65", "-1", "two", "2.5"}) {
            const auto error = reason(cyx, {{"repeat", bad}});
            Check(error && error->find("repeat") != std::string::npos, "Cyx repeat " + bad + " is rejected");
        }
        const auto lone_signal = reason(cyx, {{"repeat", "1"}, {"step_signal", "step_embedding"}});
        Check(lone_signal && lone_signal->find("step_signal") != std::string::npos,
              "a step signal needs repeat above 1");
        const auto bad_signal = reason(cyx, {{"repeat", "2"}, {"step_signal", "learned"}});
        Check(bad_signal && bad_signal->find("step_signal") != std::string::npos, "unknown step_signal is rejected");
        for (const auto plain : {gui::NodeType::TransformerDecoder, gui::NodeType::TransformerEncoder}) {
            const auto error = reason(plain, {{"repeat", "2"}});
            Check(error && error->find("Cyx Transformer Decoder") != std::string::npos,
                  "a plain block refuses repeat and names the Cyx node");
            const auto signal = reason(plain, {{"step_signal", "step_embedding"}});
            Check(signal && signal->find("Cyx Transformer Decoder") != std::string::npos,
                  "a plain block refuses step_signal");
        }

        // Back to Repeat 1 clears the step signal (the panel's side effect).
        std::map<std::string, std::string> node = {{"repeat", "1"}, {"step_signal", "step_embedding"}};
        Check(cyxwiz::ApplyTransformerPresetEdit(cyx, node, "repeat") && node["step_signal"] == "none",
              "repeat back to 1 clears step_signal");
        node = {{"repeat", "3"}, {"step_signal", "step_embedding"}};
        Check(!cyxwiz::ApplyTransformerPresetEdit(cyx, node, "repeat") && node["step_signal"] == "step_embedding",
              "repeat above 1 keeps step_signal");
    }

    std::cout << "CyxModel TransformerDecoder round-trip test passed\n";
    return 0;
}
