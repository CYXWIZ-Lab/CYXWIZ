#pragma once

#include "graph_compiler_dataset_hooks.h"

#include <string>
#include <vector>

namespace cyxwiz {

// Which files of the loaded set `dataset` the Row Filters with these
// conditions leave out, by its index. Off the UI thread too.
GraphRowFilterResult FilterMediaRows(const std::string& dataset, const std::vector<std::string>& conditions);

// What a condition calls a file: its path inside the set's folder, with "/",
// so a graph finds it on another computer too. A recording's path is that
// already. A file outside the folder keeps its whole path.
std::string PathInsideFolder(const std::string& path, const std::string& folder);

}  // namespace cyxwiz
