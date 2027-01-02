#include "recipe_presentation.h"

#include "count_text.h"
#include "graph_compiler.h"
#include "graph_topology_utils.h"
#include "leave_out.h"
#include "media_row_filter.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace cyxwiz::recipe {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

std::string FilterText(const Filter& filter, const char* many) {
    const auto& names = filter.names;
    std::string text;
    if (names) {
        // As many names as a line takes.
        text = "Leaves out ";
        constexpr size_t kNamed = 3;
        for (size_t i = 0; i < std::min(names->size(), kNamed); ++i) text += (i ? ", " : "") + (*names)[i];
        if (names->size() > kNamed) text += " and " + CountText(names->size() - kNamed) + " more";
    } else {
        text = filter.condition.empty() ? "Keeps every file: it has no condition yet" : "Keeps " + filter.condition;
    }
    if (filter.read > 0)
        text += kDot + CountText(filter.left_out) + " of " + CountText(filter.read) + " " + many + " left out";
    return text;
}

// Dropped on itself, or after the row before it.
bool StaysThere(size_t from, long long after) {
    const auto row = static_cast<long long>(from);
    return after == row || after == row - 1;
}

}  // namespace

std::vector<Filter> FiltersOf(int input_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                              const TrainingConfiguration* config) {
    std::vector<Filter> filters;
    // Along the links from the Data Input while the steps leave files out: the
    // way what trains goes, or any in a graph that reads them nowhere yet.
    const int feeder = TrainingInputFeeder(nodes, links);
    const auto way = feeder < 0 ? std::unordered_set<int>{} : CollectAncestorNodeIds(feeder, links);
    int at = input_id;
    for (size_t steps = 0; steps < nodes.size(); ++steps) {
        const gui::MLNode* next = nullptr;
        for (const auto& link : links) {
            if (link.from_node != at || (way.contains(input_id) && !way.contains(link.to_node))) continue;
            const auto to = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& n) { return n.id == link.to_node; });
            if (to != nodes.end() && ReadsMediaFiles(*to, nodes, links)) next = &*to;
        }
        if (!next) break;
        at = next->id;
        if (next->type != gui::NodeType::FilterRows) continue;  // a Quality Analyzer says what it leaves out itself
        Filter filter;
        filter.node_id = next->id;
        filter.name = next->name;
        if (const auto condition = next->parameters.find("condition"); condition != next->parameters.end())
            filter.condition = condition->second;
        filter.names = LeftOutNames(filter.condition);
        if (config)
            for (const MediaRowFilterResult& result : config->row_filters)
                if (result.node_id == filter.node_id) {
                    filter.read = result.read;
                    filter.left_out = result.left_out;
                }
        filters.push_back(std::move(filter));
    }
    return filters;
}

Recipe::Recipe(int input_id, const std::vector<Filter>& filters, std::shared_ptr<const Steps> steps)
    : input_id_(input_id), filters_(filters.size()), steps_(std::move(steps)) {
    for (const Group group : {Group::First, Group::Once, Group::PerBatch, Group::Last})
        if (!steps_->GroupWords(group).title.empty()) {
            filter_group_ = group;
            break;
        }
    rows_.reserve(filters.size() + steps_->Rows().size());
    for (const Filter& filter : filters) {
        Row row;
        row.node_id = filter.node_id;
        row.name = filter.name;
        row.what = FilterText(filter, steps_->Many());
        row.group = filter_group_;
        row.can_move = row.can_remove = true;
        rows_.push_back(std::move(row));
    }
    rows_.insert(rows_.end(), steps_->Rows().begin(), steps_->Rows().end());
}

std::string Recipe::MoveRefusal(size_t from, long long after) const {
    if (from >= rows_.size() || after >= static_cast<long long>(rows_.size())) return "There is no such step.";
    if (StaysThere(from, after)) return {};
    const auto filters = static_cast<long long>(filters_);
    if (from < filters_)
        return after < filters ? std::string()
                               : "'" + rows_[from].name + "' says which " + steps_->Many() +
                                     " are used at all: it stays before the steps that change them.";
    if (after < filters - 1)
        return "'" + rows_[from].name + "' comes after the steps that leave " + steps_->Many() + " out.";
    return steps_->MoveRefusal(from - filters_, after - filters);
}

bool Recipe::MoveChangesNothing(size_t from, long long after) const {
    if (from >= rows_.size() || after >= static_cast<long long>(rows_.size())) return true;
    if (StaysThere(from, after)) return true;
    const int before = NodeBefore(from, after);
    return before == rows_[from].node_id || before == NodeBefore(from, static_cast<long long>(from) - 1);
}

int Recipe::NodeBefore(size_t from, long long after) const {
    if (from >= filters_) return steps_->NodeBefore(after - static_cast<long long>(filters_));
    return after < 0 ? input_id_ : rows_[static_cast<size_t>(after)].node_id;
}

std::vector<Addition> Recipe::Additions(Group group) const {
    std::vector<Addition> additions;
    if (group == filter_group_ && input_id_ >= 0) {
        additions = steps_->Filters();
        for (Addition& filter : additions) {
            filter.type = gui::NodeType::FilterRows;
            filter.after = filters_ > 0 ? rows_[filters_ - 1].node_id : input_id_;
            filter.heading = "Filter";
        }
    }
    auto steps = steps_->Additions(group);
    additions.insert(additions.end(), std::make_move_iterator(steps.begin()), std::make_move_iterator(steps.end()));
    return additions;
}

}  // namespace cyxwiz::recipe
