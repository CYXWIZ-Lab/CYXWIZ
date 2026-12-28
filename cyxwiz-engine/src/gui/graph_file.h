#pragma once

// A .cyxgraph file as the Engine opens one, without the editor: a saved graph
// (graph_document.h), or a pattern template ("template"), which the pattern
// library makes into a graph with its parameters' default values. Used by
// headless tools and by pycyxwiz.rl; the editor also applies the user's node
// defaults to a template.

#include "../core/graph_document.h"

#include <filesystem>
#include <string>

namespace gui {

// False with the reason when the file cannot be read or is not a graph this
// Engine loads.
bool ReadGraphFile(const std::filesystem::path& file, cyxwiz::GraphDocument& out, std::string& error);

// The graph as text in the form the editor saves; a trained policy keeps it.
std::string GraphFileText(const cyxwiz::GraphDocument& graph);

}  // namespace gui
