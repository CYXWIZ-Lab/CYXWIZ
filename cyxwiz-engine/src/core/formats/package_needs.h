#pragma once

// What a package needs from the version that opens it.
//
// A package's graph can use a node, a setting or a choice that an older
// version does not have. That version would ignore what it does not know and
// build another model. So the writer lists what the package uses
// (manifest.json, "needs"), and a reader refuses a package that lists
// something it does not have, with the names a user knows.
//
// The list is made from the graph by the node registry of the version that
// writes it: nothing here names a node, a setting or a model.

#include "core/model_format.h"

#include <nlohmann/json.hpp>

#include <set>
#include <string>
#include <vector>

namespace cyxwiz::formats {

// The "needs" of a package with this graph and these weight types: every node
// type in the graph, every setting of it that the computation reads and that
// is not at its default (with its value, when it is a choice), and every type
// the weights are stored in. Each entry once.
nlohmann::json PackageNeeds(const std::string& graph_json, const std::set<TensorDType>& weight_types);

// The names of the entries this version does not have. An entry of a kind it
// has never seen is one of them. Empty: nothing is missing.
std::vector<std::string> MissingPackageNeeds(const nlohmann::json& needs);

// Throws std::runtime_error with words for a user when the package's manifest
// lists something this version does not have. A manifest without "needs" is
// one of an earlier version: nothing is checked.
void RequirePackageNeeds(const nlohmann::json& manifest_json);

// Whether this version reads weights stored in this type. Answered by the
// package reader's own rule (cyxmodel_format.cpp).
bool ReadsWeightType(int dtype);

}  // namespace cyxwiz::formats
