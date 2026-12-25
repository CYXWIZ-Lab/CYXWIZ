#pragma once

// A model's own saved graph, compiled to rebuild its architecture without its
// data: Import reads it from a model file, a speech model from its checkpoint.

#include "graph_compiler.h"

#include <string>

namespace cyxwiz {

// Compiles `graph_json` (the editor's graph JSON) for its model alone
// (GraphCompiler::Purpose::ModelImport: a dataset that is not loaded is no
// error). False with the reason.
bool CompileModelGraph(const std::string& graph_json, TrainingConfiguration& config, std::string& error_message);

}  // namespace cyxwiz
