#pragma once

// Model layouts: how a family of published models names its weights, as data.
// The Engine ships some (resources/model_layouts, also built into the program)
// and reads the user's own from their settings folder, so a new family needs a
// file and no code. A file:
//
//   {
//     "format": "cyxwiz-model-layout-v1",
//     "name": "Llama style decoder",
//     "weights": {
//       "self_attn.W_q": "self_attn.q_proj.weight",
//       "self_attn.W_k": {"entry": "attn.c_attn.weight", "part": 1, "of": 3, "transpose": true}
//     }
//   }
//
// `weights`: the Engine's name of a layer's parameter, and the entry of the
// weight file that holds it, both without the layer's own name. An entry can be
// stored the other way round (`transpose`) and hold several parameters in equal
// blocks of rows (`part` of `of`, counted from 0, after the transpose).

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::model_layout {

struct Entry {
    std::string name;
    size_t part = 0;
    size_t parts = 1;
    bool transpose = false;
};

struct Layout {
    std::string name;
    std::string source;  // the file, or "built in"
    std::map<std::string, Entry> weights;
};

// False with the reason, the place in it; `layout` is then left as it was.
bool Read(std::string_view json, Layout& layout, std::string& error);

// The user's layouts, then the shipped ones whose name none of the user's has.
std::shared_ptr<const std::vector<Layout>> All();

// Where the user's layouts are; reads them (again). A file that cannot be read
// is left out: `problems` and the log say which and why.
void SetUserFolder(const std::filesystem::path& folder, std::vector<std::string>* problems = nullptr);

}  // namespace cyxwiz::model_layout
