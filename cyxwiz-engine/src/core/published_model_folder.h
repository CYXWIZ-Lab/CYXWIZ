#pragma once

// A published language model's folder (config.json, generation_config.json, tokenizer.json,
// tokenizer_config.json, chat_template.jinja), read into the one JSON text a model layout
// takes its settings from (model_layout.h):
//
//   the keys of config.json, as they are
//   "generation"            generation_config.json; a model that samples gets the values its
//                           own library uses for the ones it leaves out
//   "import.tokenizer"      the path of tokenizer.json
//   "import.chat_format"    the Engine's chat template with the markers of the model's own
//                           ("chatml", "llama3"), "none" when it has another or none
//   "import.system_prompt"  the one its chat template writes when a chat has none
//   "import.stop_texts"     a JSON list: its other end tokens, as text
//
// Nothing here is a model's name: a setting read wrongly is changed in the graph.

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz {

// False with the reason when a file cannot be read. `notes`: what the user should know, one sentence each.
bool ReadPublishedModelFolder(const std::filesystem::path& folder, std::string& settings_json,
                              std::vector<std::string>& notes, std::string& error);

}  // namespace cyxwiz
