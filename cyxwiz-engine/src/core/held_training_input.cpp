#include "held_training_input.h"

#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_fingerprint.h"
#include "graph_topology_utils.h"
#include "normalize_from_training.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace cyxwiz {

namespace {

struct HeldTable {
    std::string dataset;
    std::weak_ptr<const void> table;
    // Each Data Input before the step: its dataset and the table it held.
    std::vector<std::pair<std::string, std::weak_ptr<const void>>> sources;
};

// By the settings of the step and every node before it: one graph's result
// per settings, a few graphs at most.
constexpr size_t kHeldTables = 8;
std::mutex g_held_mutex;
std::map<uint64_t, HeldTable> g_held;

// The settings key and the Data Inputs before the step feeding the Split;
// key 0 when there is no such step.
std::pair<uint64_t, std::vector<std::string>> StepsOf(const std::vector<gui::MLNode>& nodes,
                                                      const std::vector<gui::NodeLink>& links) {
    const int feeder = TrainingInputFeeder(nodes, links);
    if (feeder < 0) return {0, {}};
    std::vector<std::string> sources;
    const auto upstream = CollectAncestorNodeIds(feeder, links);
    for (const auto& node : nodes)
        if (upstream.count(node.id) > 0 && node.type == gui::NodeType::DataInput)
            sources.push_back(DatasetNameFromNode(node));
    return {NodeRunSettingsHash(nodes, links, feeder), std::move(sources)};
}

// A kept table whose own table or a Data Input's table is no longer held.
bool Gone(const HeldTable& held) {
    if (held.table.expired()) return true;
    for (const auto& source : held.sources)
        if (source.second.expired()) return true;
    return false;
}

bool SameHeld(const HeldTable& a, const HeldTable& b) {
    if (a.dataset != b.dataset || a.table.lock() != b.table.lock() || a.sources.size() != b.sources.size())
        return false;
    for (size_t i = 0; i < a.sources.size(); ++i)
        if (a.sources[i].first != b.sources[i].first || a.sources[i].second.lock() != b.sources[i].second.lock())
            return false;
    return true;
}

}  // namespace

TrainingInputRunStart TrainingInputRunStartOf(const std::vector<gui::MLNode>& nodes,
                                              const std::vector<gui::NodeLink>& links) {
    const auto [settings, sources] = StepsOf(nodes, links);
    TrainingInputRunStart start;
    start.settings = settings;
    for (const auto& source : sources) start.sources.emplace_back(source, GraphTableIdentity(source));
    return start;
}

void KeepTrainingInputTable(const TrainingInputRunStart& start, const std::string& dataset) {
    const auto table = GraphTableIdentity(dataset);
    if (start.settings == 0 || !table) return;
    HeldTable held{dataset, table, start.sources};
    if (Gone(held)) return;  // a Data Input before the step held no table: never current
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(g_held_mutex);
        changed = std::erase_if(g_held, [](const auto& entry) { return Gone(entry.second); }) > 0;
        const auto it = g_held.find(start.settings);
        if (it == g_held.end() || !SameHeld(it->second, held)) {
            if (g_held.size() >= kHeldTables && it == g_held.end()) g_held.clear();
            g_held[start.settings] = std::move(held);
            changed = true;
        }
    }
    if (changed) ColumnCheckSourcesChanged();
}

bool DropGoneTrainingInputTables() {
    std::lock_guard<std::mutex> lock(g_held_mutex);
    return std::erase_if(g_held, [](const auto& entry) { return Gone(entry.second); }) > 0;
}

std::string HeldTrainingInputTable(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const auto [settings, sources] = StepsOf(nodes, links);
    if (settings == 0) return {};
    HeldTable held;
    {
        std::lock_guard<std::mutex> lock(g_held_mutex);
        const auto it = g_held.find(settings);
        if (it == g_held.end()) return {};
        held = it->second;
    }
    // Still the table the run made, from the same tables at its Data Inputs.
    const auto table = held.table.lock();
    if (!table || GraphTableIdentity(held.dataset) != table || held.sources.size() != sources.size()) return {};
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& [name, source] = held.sources[i];
        const auto was = source.lock();
        if (name != sources[i] || !was || GraphTableIdentity(name) != was) return {};
    }
    return held.dataset;
}

}  // namespace cyxwiz
