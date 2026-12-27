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

    if (failures) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "A published decoder's weights reach their places: " << checks << " checks\n";
    return 0;
}
