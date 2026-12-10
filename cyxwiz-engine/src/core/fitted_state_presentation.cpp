#include "fitted_state_presentation.h"

#include "fitted_state_link.h"

#include <nlohmann/json.hpp>

#include <fstream>

namespace cyxwiz::fitted_state_view {

namespace {

const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& node : nodes)
        if (node.id == id) return &node;
    return nullptr;
}

bool IsStatePin(const std::vector<gui::NodePin>& pins, int id) {
    for (const auto& pin : pins)
        if (pin.id == id) return pin.type == gui::PinType::State;
    return false;
}

// 2000 -> "2,000".
std::string Grouped(int64_t value) {
    std::string digits = std::to_string(value < 0 ? -value : value);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) digits.insert(static_cast<size_t>(at), ",");
    return value < 0 ? "-" + digits : digits;
}

std::string Joined(const std::vector<std::string>& names) {
    std::string text;
    for (const auto& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

}  // namespace

std::optional<StateSummary> ReadStateSummary(const std::string& path) {
    if (path.empty()) return std::nullopt;
    std::ifstream input(path, std::ios::binary);
    if (!input) return std::nullopt;
    try {
        const nlohmann::json state = nlohmann::json::parse(input);
        StateSummary summary;
        summary.fit_rows = state.at("fit_rows").get<int64_t>();
        for (const auto& feature : state.at("features")) {
            summary.columns.push_back(feature.at("name").get<std::string>());
            if (feature.value("data_type", std::string()) == "text_token") summary.vocabulary = true;
        }
        return summary;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::string FittedOnText(const StateSummary& summary) {
    const size_t count = summary.columns.size();
    const char* unit = summary.vocabulary ? (count == 1 ? "term" : "terms") : (count == 1 ? "column" : "columns");
    return Grouped(summary.fit_rows) + (summary.fit_rows == 1 ? " row" : " rows") + " \xC2\xB7 " +
           Grouped(static_cast<int64_t>(count)) + " " + unit;
}

View Build(const Inputs& in) {
    View view;
    if (!in.node || !IsFitCapableNode(in.node->type)) return view;
    const gui::MLNode& node = *in.node;
    view.applies = true;
    view.transform_only = IsTransformOnly(node.parameters);
    const std::string kind = FittingNodeKind(node.type);
    static const std::vector<gui::MLNode> kNoNodes;
    static const std::vector<gui::NodeLink> kNoLinks;
    const auto& nodes = in.nodes ? *in.nodes : kNoNodes;
    const auto& links = in.links ? *in.links : kNoLinks;
    const auto last = [&](int id) { return in.last_state ? in.last_state(id) : std::nullopt; };
    const auto fitted_on = [&](const std::optional<StateSummary>& summary) {
        view.rows.push_back({"Fitted on", summary ? FittedOnText(*summary) : "not run yet"});
    };

    if (!view.transform_only) {
        // Fits on its rows; the State output hands the values on.
        fitted_on(last(node.id));
        view.rows.push_back({"Saved", "in the project, at each run"});
        bool first = true;
        for (const auto& link : links) {
            if (link.from_node != node.id || !IsStatePin(node.outputs, link.from_pin)) continue;
            const gui::MLNode* user = FindNode(nodes, link.to_node);
            if (!user) continue;
            view.rows.push_back({first ? "Used by" : "", "", user->id, user->name, ""});
            first = false;
        }
        view.note = "Link the State output to a " + kind +
                    " in Transform Only mode to apply these values to other rows.";
        return view;
    }

    // Transform Only: a linked State wins; otherwise a state file.
    for (const auto& link : links) {
        if (link.to_node != node.id || !IsStatePin(node.inputs, link.to_pin)) continue;
        const gui::MLNode* source = FindNode(nodes, link.from_node);
        if (!source) continue;
        view.state_linked = true;
        view.rows.push_back({"From", "", source->id, source->name, " (State link)"});
        const auto summary = last(source->id);
        fitted_on(summary);
        // A vocabulary is too long to list: its size is on Fitted on.
        if (summary && !summary->vocabulary && !summary->columns.empty())
            view.rows.push_back({"Columns", Joined(summary->columns)});
        view.note = "Applies the training rows' " + FittedValuesWords(node.type) +
                    "; this node never fits. Unlink the State to use a state file instead.";
        break;
    }
    if (view.state_linked) return view;

    view.show_state_file = true;
    view.note = "Link a State from a " + kind +
                " that fits, or pick a state saved by another project or an earlier run.";
    const auto path = node.parameters.find("state_path");
    const bool has_file = path != node.parameters.end() && path->second.find_first_not_of(" \t") != std::string::npos;
    if (!has_file) {
        view.not_ready = "Not ready: Transform Only needs fitted values. Link a State, or pick a state file.";
        return view;
    }
    if (const auto summary = last(node.id)) {
        fitted_on(summary);
        if (!summary->vocabulary && !summary->columns.empty()) view.rows.push_back({"Columns", Joined(summary->columns)});
    }
    return view;
}

}  // namespace cyxwiz::fitted_state_view
