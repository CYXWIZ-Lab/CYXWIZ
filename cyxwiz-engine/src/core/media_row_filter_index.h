#pragma once

#include "graph_compiler_dataset_hooks.h"

#include <string>
#include <vector>

namespace cyxwiz {

// Which files of the loaded set `dataset` the Row Filters with these
// conditions leave out, by its index. Off the UI thread too.
GraphRowFilterResult FilterMediaRows(const std::string& dataset, const std::vector<std::string>& conditions);

// The first of the pictures a run of `dataset` reads that its index does not
// have: it came after the set was loaded, so no Row Filter said anything of it.
// Empty: none, or there is no index.
std::string PictureWithoutIndex(const std::string& dataset, const std::vector<std::string>& files);

// What a condition calls a file: its path inside the set's folder, with "/",
// so a graph finds it on another computer too. A file outside the folder keeps
// its whole path.
std::string PathInsideFolder(const std::string& path, const std::string& folder);

}  // namespace cyxwiz
