// The weight matcher on a language model as published (TOFIX283 283.4):
// separate query, key and value projections, fewer key/value heads than query
// heads, a gated feed-forward and RMSNorm. Fixture: tests/computation_truth/
// reference/generate_published_lm_fixture.py.
#include "core/weight_match.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

namespace wm = cyxwiz::weight_match;
using Shape = std::vector<size_t>;

int checks = 0;
int failures = 0;

void Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

const std::filesystem::path kFixture = CYXWIZ_PUBLISHED_LM_FIXTURE;

// The parameters TransformerDecoderLayer reports for this block, by its own
// names (test_rms_norm_node.cpp matches the block itself): 16 wide, 4
// heads, `kv_width` for keys and values, a gated feed-forward 24 wide.
wm::LayerSlot Block(int index, size_t kv_width = 8) {
    wm::LayerSlot slot;
    slot.node_name = "model.layers." + std::to_string(index);
    slot.type = gui::NodeType::TransformerDecoder;
    slot.type_label = "Transformer Decoder";
    slot.key_prefix = "layer" + std::to_string(index + 1) + ".";
    slot.parameters = {{"ffn_gate.weights", Shape{24, 16}}, {"linear1.weights", Shape{24, 16}},
                       {"linear2.weights", Shape{16, 24}}, {"norm1.gamma", Shape{16}}, {"norm2.gamma", Shape{16}},
                       {"self_attn.W_k", Shape{kv_width, 16}}, {"self_attn.W_o", Shape{16, 16}},
                       {"self_attn.W_q", Shape{16, 16}}, {"self_attn.W_v", Shape{kv_width, 16}}};
    return slot;
}

std::vector<wm::LayerSlot> Model(size_t kv_width = 8) {
    wm::LayerSlot embedding{"model.embed_tokens", gui::NodeType::Embedding, "Embedding", "layer0.", {{"weight", Shape{64, 16}}}};
    wm::LayerSlot norm{"model.norm", gui::NodeType::LayerNorm, "LayerNorm", "layer3.", {{"gamma", Shape{16}}}};
    return {embedding, Block(0, kv_width), Block(1, kv_width), norm};
}

// A family the Engine does not know, from a layout alone: other names, and one
// entry for the three projections, stored [in, out].
void CheckLayouts() {
    namespace ml = cyxwiz::model_layout;
    const std::string json = R"({"format": "cyxwiz-model-layout-v1", "name": "Made up",
        "weights": {"self_attn.W_q": {"entry": "mix.qkv", "part": 0, "of": 3, "transpose": true},
                    "self_attn.W_k": {"entry": "mix.qkv", "part": 1, "of": 3, "transpose": true},
                    "self_attn.W_v": {"entry": "mix.qkv", "part": 2, "of": 3, "transpose": true},
                    "self_attn.W_o": {"entry": "mix.out", "transpose": true},
                    "norm1.gamma": "first.scale"}})";
    ml::Layout layout;
    std::string error;
    Check(ml::Read(json, layout, error) && layout.weights.size() == 5, "a layout is read: " + error);

    // qkv[in][out] = 100 in + out: 4 wide, so out 0..3 is the query, 4..7 the key, 8..11 the value
    cyxwiz::weight_file::WeightFile file;
    std::vector<float> packed, out;
    for (int in = 0; in < 4; ++in)
        for (int o = 0; o < 12; ++o) packed.push_back(float(100 * in + o));
    for (int in = 0; in < 4; ++in)
        for (int o = 0; o < 4; ++o) out.push_back(float(10 * in + o));
    file.entries.push_back({"blocks.7.mix.qkv", {4, 12}, "F32", packed, true});
    file.entries.push_back({"blocks.7.mix.out", {4, 4}, "F32", out, true});
    file.entries.push_back({"blocks.7.first.scale", {4}, "F32", {1, 2, 3, 4}, true});
    wm::LayerSlot block;
    block.node_name = "blocks.7";
    block.type = gui::NodeType::TransformerDecoder;
    block.key_prefix = "layer0.";
    block.parameters = {{"norm1.gamma", Shape{4}},       {"self_attn.W_k", Shape{4, 4}}, {"self_attn.W_o", Shape{4, 4}},
                        {"self_attn.W_q", Shape{4, 4}}, {"self_attn.W_v", Shape{4, 4}}};
    const wm::Report report = wm::Match(file, {block}, {layout});
    Check(report.loaded == 1 && report.unused.empty() && report.tensors.size() == 5,
          "a family known from its layout alone loads: " + report.Summary());
    for (const auto& tensor : report.tensors) {
        const int part = tensor.key == "layer0.self_attn.W_k" ? 4 : tensor.key == "layer0.self_attn.W_v" ? 8 : 0;
        if (tensor.key == "layer0.self_attn.W_o")
            Check(tensor.values[1] == 10.0f && tensor.values[4] == 1.0f, "the output projection is turned round");
        else if (tensor.values.size() == 16)
            Check(tensor.values[0] == float(part) && tensor.values[1] == float(100 + part) &&
                      tensor.values[4] == float(part + 1) && tensor.values[15] == float(300 + part + 3),
                  tensor.key + " is its part of the packed entry, turned round");
    }
    Check(wm::Match(file, {block}).loaded == 0, "without that layout the block starts fresh");

    const auto refused = [&](const std::string& text, const std::string& reason) {
        ml::Layout target;
        target.name = "kept";
        Check(!ml::Read(text, target, error) && error.find(reason) != std::string::npos && target.name == "kept",
              "refused with \"" + reason + "\": " + error);
    };
    const auto weights = [](const std::string& entries) {
        return R"({"format": "cyxwiz-model-layout-v1", "name": "x", "weights": )" + entries + "}";
    };
    refused("{", "parse error");
    refused(R"({"format": "cyxwiz-model-layout-v9", "name": "x", "weights": {"a": "b"}})", "v9");
    refused(R"({"format": "cyxwiz-model-layout-v1", "weights": {"a": "b"}})", "\"name\"");
    refused(R"({"format": "cyxwiz-model-layout-v1", "name": "x", "wieghts": {"a": "b"}})", "\"wieghts\"");
    refused(weights("{}"), "\"weights\"");
    refused(weights(R"({"W": {"entry": "b", "part": 3, "of": 3}})"), "\"of\"");
    refused(weights(R"({"W": {"entry": "b", "part": 1}})"), "\"of\"");
    refused(weights(R"({"W": {"entry": "b", "turn": true}})"), "\"turn\"");
    refused(weights(R"({"W": 3})"), "weights \"W\"");

    // The user's folder: read beside the shipped layouts, before one of the same name, a broken file left out
    const auto shipped = ml::All();
    Check(!shipped->empty() && shipped->front().source == "built in", "the Engine has layouts of its own");
    const auto folder = std::filesystem::temp_directory_path() / "cyxwiz_model_layouts_test";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::ofstream(folder / "a.json") << json;
    std::ofstream(folder / "b.json") << R"({"format": "cyxwiz-model-layout-v1", "name": ")" << shipped->front().name
                                     << R"(", "weights": {"W": "mine"}})";
    std::ofstream(folder / "c.json") << "not a layout";
    std::ofstream(folder / "notes.txt") << "no layout either";
    std::vector<std::string> problems;
    ml::SetUserFolder(folder, &problems);
    const auto all = ml::All();
    Check(all->size() == shipped->size() + 1 && (*all)[0].source == "a.json" && (*all)[1].source == "b.json" &&
              (*all)[1].weights.count("W"),
          "the user's layouts come first and replace a shipped one of the same name");
    Check(problems.size() == 1 && problems.front().rfind("c.json: ", 0) == 0, "a broken file is named");
    Check(wm::Match(file, {block}).loaded == 1, "a layout in the user's folder is used");
    std::filesystem::remove_all(folder);
    ml::SetUserFolder(folder);
    Check(ml::All()->size() == shipped->size(), "without the folder only the shipped ones");
}

}  // namespace

int main() {
    std::ifstream in(kFixture / "expected.json");
    if (!in) {
        std::cerr << "expected.json is missing\n";
        return 1;
    }
    const auto expected = nlohmann::json::parse(in).at("tensors");
    cyxwiz::weight_file::WeightFile file;
    std::string error;
    Check(cyxwiz::weight_file::Read(kFixture / "model.safetensors", file, error), "the model file is read: " + error);

    const wm::Report report = wm::Match(file, Model());
    Check(report.loaded == 4 && report.fresh == 0, "all four layers take their weights: " + report.Summary());
    Check(report.unused.empty(), "every tensor of the file is used");
    Check(report.tensors.size() == expected.size(), "as many tensors set as the file holds");

    // Each weight arrives where the block uses it
    const std::map<std::string, std::string> from = {
        {"self_attn.W_q", "self_attn.q_proj"}, {"self_attn.W_k", "self_attn.k_proj"}, {"self_attn.W_v", "self_attn.v_proj"},
        {"self_attn.W_o", "self_attn.o_proj"}, {"ffn_gate.weights", "mlp.gate_proj"}, {"linear1.weights", "mlp.up_proj"},
        {"linear2.weights", "mlp.down_proj"}, {"norm1.gamma", "input_layernorm"}, {"norm2.gamma", "post_attention_layernorm"}};
    for (int block = 0; block < 2; ++block) {
        for (const auto& [key, name] : from) {
            const std::string engine = "layer" + std::to_string(block + 1) + "." + key;
            const std::string published = "model.layers." + std::to_string(block) + "." + name + ".weight";
            const auto found = std::find_if(report.tensors.begin(), report.tensors.end(),
                                            [&](const wm::LoadedTensor& tensor) { return tensor.key == engine; });
            Check(found != report.tensors.end() && found->values == expected.at(published).at("values").get<std::vector<float>>(),
                  engine + " holds " + published);
        }
    }

    // A graph with as many key/value heads as query heads does not fit, and the report names the tensor
    const wm::Report wide = wm::Match(file, Model(16));
    Check(wide.loaded == 2 && wide.fresh == 2, "blocks with other key/value heads start fresh");
    const auto row = std::find_if(wide.layers.begin(), wide.layers.end(),
                                  [](const wm::LayerRow& r) { return r.node_name == "model.layers.0"; });
    Check(row != wide.layers.end() && row->reason == "shape differs: the file has [8, 16], the graph [16, 16]",
          "the reason has both shapes: " + (row == wide.layers.end() ? "no row" : row->reason));

    // A tensor the file lacks is named as the file would name it
    auto partial = file;
    std::erase_if(partial.entries, [](const auto& entry) { return entry.name == "model.layers.1.mlp.up_proj.weight"; });
    const wm::Report missing = wm::Match(partial, Model());
    const auto second = std::find_if(missing.layers.begin(), missing.layers.end(),
                                     [](const wm::LayerRow& r) { return r.node_name == "model.layers.1"; });
    Check(second != missing.layers.end() && second->reason == "the file has no model.layers.1.mlp.up_proj.weight",
          "the missing tensor is named: " + (second == missing.layers.end() ? "no row" : second->reason));

    // PyTorch's own decoder block, with the packed projections, matches as before
    cyxwiz::weight_file::WeightFile torch_file;
    auto add = [&](const std::string& name, Shape shape) {
        size_t count = 1;
        for (const size_t d : shape) count *= d;
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i);
        torch_file.entries.push_back({name, std::move(shape), "F32", std::move(values), true});
    };
    add("decoder.self_attn.in_proj_weight", {48, 16});
    add("decoder.self_attn.out_proj.weight", {16, 16});
    wm::LayerSlot packed;
    packed.node_name = "decoder";
    packed.type = gui::NodeType::TransformerDecoder;
    packed.key_prefix = "layer0.";
    packed.parameters = {{"self_attn.W_k", Shape{16, 16}}, {"self_attn.W_o", Shape{16, 16}},
                         {"self_attn.W_q", Shape{16, 16}}, {"self_attn.W_v", Shape{16, 16}}};
    const wm::Report torch_report = wm::Match(torch_file, {packed});
    Check(torch_report.loaded == 1 && torch_report.unused.empty(), "a packed in_proj_weight still loads");
    Check(!torch_report.tensors.empty() && torch_report.tensors.front().key == "layer0.self_attn.W_k" &&
              torch_report.tensors.front().values.front() == 256.0f,
          "the key projection is the second block of rows");

    CheckLayouts();

    if (failures) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "A published decoder's weights reach their places: " << checks << " checks\n";
    return 0;
}
