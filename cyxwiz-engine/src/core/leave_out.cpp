#include "leave_out.h"

#include "filter_condition.h"
#include "recipe_presentation.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

std::optional<std::vector<std::string>> LeftOutNames(const std::string& condition) {
    auto rows = ParseFilterCondition(condition);
    if (!rows || rows->size() != 1) return std::nullopt;
    FilterRow& row = rows->front();
    if (row.column != "path" || row.kind != FilterValueKind::Text) return std::nullopt;
    if (row.op == FilterOp::NoneOf) return std::move(row.values);
    if (row.op == FilterOp::IsNot) return std::vector<std::string>{std::move(row.value)};
    return std::nullopt;
}

std::string LeaveOutCondition(const std::vector<std::string>& names) {
    if (names.empty()) return {};
    FilterRow row;
    row.column = "path";
    row.op = FilterOp::NoneOf;
    row.kind = FilterValueKind::Text;
    row.values = names;
    return BuildFilterCondition({row});
}

LeaveOutEdit PlanLeaveOut(const std::vector<std::string>& names, bool leave_out, int input_id,
                          const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    LeaveOutEdit edit;
    if (names.empty()) return edit;
    const auto filters = recipe::FiltersOf(input_id, nodes, links, nullptr);
    const recipe::Filter* named = nullptr;
    std::vector<std::string> out;
    for (const recipe::Filter& filter : filters)
        if (auto found = LeftOutNames(filter.condition)) {
            named = &filter;
            out = std::move(*found);
        }
    const std::unordered_set<std::string> had(out.begin(), out.end());
    if (leave_out) {
        std::unordered_set<std::string> seen = had;
        for (const std::string& name : names)
            if (seen.insert(name).second) out.push_back(name);
        if (out.size() == had.size()) return edit;
    } else {
        const std::unordered_set<std::string> back(names.begin(), names.end());
        std::erase_if(out, [&](const std::string& name) { return back.contains(name); });
        if (out.size() == had.size()) {
            edit.refusal = filters.empty() ? "The graph does not leave it out."
                                           : "The condition of '" + filters.back().name + "' leaves it out, not its name: "
                                             "change that step in Prepare.";
            return edit;
        }
    }
    if (named && out.empty()) {
        edit.what = LeaveOutEdit::What::Remove;
        edit.node_id = named->node_id;
        return edit;
    }
    edit.what = named ? LeaveOutEdit::What::Set : LeaveOutEdit::What::Add;
    edit.node_id = named ? named->node_id : input_id;
    edit.parameters = {{"condition", LeaveOutCondition(out)}};
    return edit;
}

}  // namespace cyxwiz
