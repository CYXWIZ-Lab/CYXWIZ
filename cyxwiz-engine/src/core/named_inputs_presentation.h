#pragma once

// What Properties says about a node's named inputs (named_inputs.h): one row
// each, what is connected to it, and whether one can be added or removed.
// Pure data in, data out: no ImGui, no registry.

#include "named_inputs.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::named_inputs {

// The node whose link reaches an input.
struct Source {
    int input = 0;      // which input, in pin order
    std::string type;   // its pipeline type name, "DataInput"
    std::string name;
    int64_t rows = -1;  // of its latest run; -1: not known
};

struct Row {
    std::string name;
    // `from Data Input "Orders"  12,480 rows`, or what to do when nothing is
    // connected; "" when the graph could not be read.
    std::string source;
    bool connected = false;
    // Why a run would refuse this input: a list typed into the settings can
    // hold a name twice, or more names than the limit. "" when it is fine.
    std::string problem;
};

struct View {
    std::vector<Row> rows;
    std::string count;          // "2 of 8 inputs"
    std::string add_reason;     // why no input can be added; "" when one can
    std::string remove_reason;  // why none can be removed; "" when one can
    std::string note;           // under the Add button: what a name is, or add_reason
    std::string error;          // why the connections are not known, "" when they are
};

// `graph_error`: why the graph's connections could not be read, or "".
View BuildView(const NamedInputsDefinition& inputs, const std::vector<std::string>& names,
               const std::vector<Source>& sources, const std::string& graph_error);

// A step as the screens name it: `Data Input "Orders"`.
std::string SourceName(const std::string& type, const std::string& name);

}  // namespace cyxwiz::named_inputs
