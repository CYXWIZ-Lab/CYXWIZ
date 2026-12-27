#pragma once

// Model layouts: how a family of published models names its weights, and the
// graph its settings (config.json) describe, as data. The Engine ships some (resources/model_layouts, also built into the program)
// and reads the user's own from their settings folder, so a new family needs a
// file and no code. A file:
//
//   {
//     "format": "cyxwiz-model-layout-v1",
//     "name": "Llama style decoder",
//     "reads": ["llama"],
//     "requires": {"rope_scaling": [null]},
//     "graph": [
//       {"node": "Embedding", "name": "model.embed_tokens", "settings": {"embedding_dim": {"config": "hidden_size"}}},
//       {"repeat": {"config": "num_hidden_layers"}, "nodes": [
//         {"node": "Transformer Decoder", "name": "model.layers.{block}", "settings": {
//           "ffn_type": "gated",
//           "rope_base": {"config": ["rope_theta", "rope_parameters.rope_theta"], "default": "10000"},
//           "ffn_activation": {"config": "hidden_act", "values": {"silu": "silu"}}}}]},
//       {"node": "LayerNorm", "name": "model.norm", "from": ["model.layers.0"]}
//     ],
//     "weights": {
//       "self_attn.W_q": "self_attn.q_proj.weight",
//       "self_attn.W_k": {"entry": "attn.c_attn.weight", "part": 1, "of": 3, "transpose": true},
//       "self_attn.b_o": {"entry": "self_attn.o_proj.bias", "missing": "zeros"}
//     }
//   }
//
// `reads`: the model_type values it is for. `requires`: settings that must have
// one of these values or be absent, for what the graph cannot express.
// `graph`: the nodes by their names in the Nodes panel. A setting is a value,
// or comes from the first of these config keys that is there ("a.b" is b inside
// a), through a table when there is one. A node follows the one before it, or
// the ones in `from`, one for each input; {"node": ..., "pin": ...} names the
// output. {block} is the number of the repeat.
//
// `weights`: the Engine's name of a layer's parameter, and the entry of the
// weight file that holds it, both without the layer's own name. An entry can be
// stored the other way round (`transpose`) and hold several parameters in equal
// blocks of rows (`part` of `of`, counted from 0, after the transpose).
// `missing`: "zeros" where a file without the entry means zeros (a bias).

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::model_layout {

struct Entry {
    std::string name;
    size_t part = 0;
    size_t parts = 1;
    bool transpose = false;
    bool zeros_when_missing = false;
};

struct Setting {
    std::vector<std::string> keys;              // of config.json, the first one there counts
    std::optional<std::string> value;           // without keys, or when none of them is there
    std::map<std::string, std::string> values;  // not empty: what a config value becomes; any other is refused
};

struct Source {
    std::string node;
    std::string pin;  // empty: its first output
};

struct Node {
    std::string type;  // its name in the Nodes panel
    std::string name;
    std::optional<std::vector<Source>> from;  // none: the node before it
    std::map<std::string, Setting> settings;
};

struct Part {
    std::optional<Setting> repeat;  // none: once
    std::vector<Node> nodes;
};

struct Layout {
    std::string name;
    std::string source;  // the file, or "built in"
    std::vector<std::string> reads;
    std::map<std::string, std::vector<std::string>> conditions;  // `requires`
    std::vector<Part> graph;
    std::map<std::string, Entry> weights;
};

// False with the reason, the place in it; `layout` is then left as it was.
bool Read(std::string_view json, Layout& layout, std::string& error);

// The graph, as Studio saves one, of the model `config_json` describes. False
// with the reason: a model this layout does not build is never half built.
bool BuildGraph(const Layout& layout, const std::string& config_json, std::string& graph_json, std::string& error);

// The first layout with a graph that reads this model's model_type; null: none does.
const Layout* ForModel(const std::vector<Layout>& layouts, const std::string& config_json);

// The user's layouts, then the shipped ones whose name none of the user's has.
std::shared_ptr<const std::vector<Layout>> All();

// Where the user's layouts are; reads them (again). A file that cannot be read
// is left out: `problems` and the log say which and why.
void SetUserFolder(const std::filesystem::path& folder, std::vector<std::string>* problems = nullptr);

}  // namespace cyxwiz::model_layout
