#pragma once

// A model's own saved graph, compiled to rebuild its architecture without its
// data: Import reads it from a model file, a speech model from its checkpoint.

#include "graph_compiler.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// Compiles `graph_json` (the editor's graph JSON) for its model alone
// (GraphCompiler::Purpose::ModelImport: a dataset that is not loaded is no
// error). False with the reason. A table says how wide it is only when it is
// loaded, and recordings how many frames they have: for such a graph
// `trained_shape` is what its training fed the model, as a package keeps it,
// and it is compiled as if typed into the Data Input.
bool CompileModelGraph(const std::string& graph_json, TrainingConfiguration& config, std::string& error_message,
                       const std::vector<int64_t>& trained_shape = {});

// The compile says every size of the model's input; false: none, or one is 0
// (the frames of recordings that are not loaded).
bool KnowsInputShape(const TrainingConfiguration& config);

// The stored graph without the names of its datasets: a set loaded under the
// same name in this Engine is another run's, and Compile would read it.
std::string WithoutDatasetNames(const std::string& graph_json);

// The graph with the number of Train classes a Cosine Dense counted from the
// data (Classes: One for each Train class) typed into it, for a model that is
// read back without that data. 0: not known, the graph as it is.
std::string WithCountedClasses(const std::string& graph_json, size_t train_classes);

}  // namespace cyxwiz
