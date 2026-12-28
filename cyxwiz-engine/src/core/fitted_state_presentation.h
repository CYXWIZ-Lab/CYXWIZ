#pragma once

// Properties' "Fitted state" section of a node that fits values (TOFIX253):
// where its values come from (a State link, or a state file), what they were
// fitted on, and which nodes use them. Pure: the renderer draws it, the
// caller supplies what the last run wrote or read.

#include "graph_model.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::fitted_state_view {

// What a saved fitted state holds, read from its file.
struct StateSummary {
    int64_t fit_rows = 0;
    std::vector<std::string> columns;  // the columns it was fitted on, or the terms of a vocabulary
    bool vocabulary = false;           // a vectorizer's terms, not columns
};

// The summary of a fitted-state file; nullopt when it cannot be read.
std::optional<StateSummary> ReadStateSummary(const std::string& path);

// "186 rows · 5 columns" (or "· 2,000 terms").
std::string FittedOnText(const StateSummary& summary);

// One row: Label, then text, a link to a node, and text after it.
struct Row {
    std::string label;
    std::string text;            // shown before the link, or alone
    int link_node = -1;          // a node to jump to, -1 for none
    std::string link_text{};
    std::string after{};         // shown after the link
};

struct View {
    bool applies = false;        // a node that fits values
    bool transform_only = false;
    bool state_linked = false;
    std::vector<Row> rows;
    std::string note;            // under the rows
    bool show_state_file = false;  // the state file field (Transform Only, no link)
    std::string not_ready;       // the warning card, "" when ready
};

struct Inputs {
    const gui::MLNode* node = nullptr;
    const std::vector<gui::MLNode>* nodes = nullptr;
    const std::vector<gui::NodeLink>* links = nullptr;
    // The fitted state a node's last run wrote or read, if any.
    std::function<std::optional<StateSummary>(int node_id)> last_state;
    // What a state file holds (Transform Only with a typed or picked file).
    std::function<std::optional<StateSummary>(const std::string& path)> state_file;
};

View Build(const Inputs& in);

}  // namespace cyxwiz::fitted_state_view
