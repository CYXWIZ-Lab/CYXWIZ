#include "studio_recording.h"
#include "graph_model.h"
#include "graph_fingerprint.h"
#include "graph_run_identity.h"
#include "sha256_digest.h"
#include <algorithm>
#include <cctype>
#include <iterator>
#include <set>
#include <nlohmann/json.hpp>

namespace cyxwiz {
void to_json(nlohmann::json& j, const RecordedNode& n) {
    j = {{"id", n.id}, {"type", n.type}, {"name", n.name}, {"pins", n.pins}, {"x", n.x}, {"y", n.y}};
    if (!n.pin_names.empty()) j["pin_names"] = n.pin_names;
}
void from_json(const nlohmann::json& j, RecordedNode& n) {
    j.at("id").get_to(n.id);
    j.at("type").get_to(n.type);
    j.at("name").get_to(n.name);
    j.at("pins").get_to(n.pins);
    j.at("x").get_to(n.x);
    j.at("y").get_to(n.y);
    if (j.contains("pin_names")) j.at("pin_names").get_to(n.pin_names);
}

std::string StudioProjectKey(const std::filesystem::path& root) {
    if (!root.is_absolute()) return {};
    auto path = root.lexically_normal();
    if (path.filename().empty() && path.has_parent_path()) path = path.parent_path();
    auto text = path.generic_string();
#ifdef _WIN32
    for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#endif
    Sha256Hasher hash;
    std::string result, error;
    return hash.Update(text, error) && hash.Finish(result, error) ? result : std::string{};
}

const RecordedNode* StudioRecording::Find(int id) const {
    const auto it = std::find_if(nodes.begin(), nodes.end(), [id](const auto& n) { return n.id == id; });
    return it == nodes.end() ? nullptr : &*it;
}

StudioRecording RecordStudioGraph(const std::filesystem::path& root, uint64_t revision,
                                  const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    StudioRecording graph;
    graph.project = StudioProjectKey(root);
    graph.revision = revision;
    const bool estimated = std::any_of(nodes.begin(), nodes.end(), [](const auto& n) {
        return n.type == gui::NodeType::DataInput && n.parameters.count("memory_bytes");
    });
    graph.replay_revision = estimated ? StudioReplayRevision(nodes, links) : revision;
    for (const auto& n : nodes) {
        RecordedNode r;
        r.id = n.id;
        r.type = static_cast<int>(n.type);
        r.name = n.name;
        r.x = n.initial_pos_x;
        r.y = n.initial_pos_y;
        for (const auto& p : n.inputs) r.pins.push_back({0, p.id, static_cast<int>(p.type)});
        for (const auto& p : n.outputs) r.pins.push_back({1, p.id, static_cast<int>(p.type)});
        for (const auto& p : n.inputs) if (!p.name.empty()) r.pin_names.emplace(p.id, p.name);
        for (const auto& p : n.outputs) if (!p.name.empty()) r.pin_names.emplace(p.id, p.name);
        std::sort(r.pins.begin(), r.pins.end());
        graph.nodes.push_back(std::move(r));
    }
    for (const auto& l : links)
        graph.edges.push_back({l.from_node, l.from_pin, l.to_node, l.to_pin, static_cast<int>(l.type)});
    std::sort(graph.edges.begin(), graph.edges.end());
    return graph;
}

std::string StudioRecording::Encode() const {
    if (nodes.empty()) return {};
    nlohmann::json j{{"version", 1}, {"project", project}, {"revision", revision},
                     {"nodes", nodes}, {"edges", edges}};
    if (replay_revision) j["replay_revision"] = replay_revision;
    return j.dump();
}

StudioRecording StudioRecording::Decode(const std::string& text) {
    if (text.empty()) return {};
    try {
        const auto j = nlohmann::json::parse(text);
        if (j.at("version") != 1) return {};
        StudioRecording graph;
        j.at("project").get_to(graph.project);
        j.at("revision").get_to(graph.revision);
        if (j.contains("replay_revision") && j.at("replay_revision").is_number_unsigned())
            j.at("replay_revision").get_to(graph.replay_revision);
        j.at("nodes").get_to(graph.nodes);
        j.at("edges").get_to(graph.edges);
        std::sort(graph.edges.begin(), graph.edges.end());
        return graph;
    } catch (const nlohmann::json::exception&) { return {}; }
}

namespace {
bool Valid(const StudioRecording& g) {
    std::set<int> ids;
    std::set<std::array<int, 3>> pins;
    for (const auto& node : g.nodes) {
        if (node.id < 0 || !ids.insert(node.id).second) return false;
        for (const auto& p : node.pins)
            if (!pins.insert({node.id, p[0], p[1]}).second) return false;
    }
    for (const auto& e : g.edges)
        if (!pins.count({e[0], 1, e[1]}) || !pins.count({e[2], 0, e[3]})) return false;
    return !ids.empty();
}
} // namespace

bool RestoreStudioReplayRevision(StudioRecording& saved, const std::string& checkpoint_graph) {
    if (saved.replay_revision || !saved.revision || checkpoint_graph.empty()) return false;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    // Never infer a match from similar topology or a checkpoint name.
    if (!ReadGraphSnapshot(checkpoint_graph, nodes, links) || nodes.empty() ||
        ModelGraphHash(nodes, links) != saved.revision) return false;
    saved.replay_revision = StudioReplayRevision(nodes, links);
    return saved.replay_revision != 0;
}

StudioMatch MatchStudioGraph(const StudioRecording& saved, const StudioRecording& current, int id) {
    StudioMatch out;
    if (saved.project.empty() || current.project.empty()) out.reason = "Project identity unavailable";
    else if (saved.project != current.project) out.reason = "Different project";
    else if (!Valid(saved) || !Valid(current)) out.reason = "Invalid or ambiguous node or pin identity";
    else if (!saved.Find(id) || !current.Find(id)) out.reason = "Node missing from this revision";
    else {
        std::set_symmetric_difference(saved.edges.begin(), saved.edges.end(), current.edges.begin(), current.edges.end(),
                                      std::back_inserter(out.changed));
        bool same = saved.nodes.size() == current.nodes.size();
        for (const auto& n : saved.nodes) {
            const auto* other = current.Find(n.id);
            if (!other || n.type != other->type || n.name != other->name || n.pins != other->pins) same = false;
        }
        out.route_checked = true;
        const bool same_replay = saved.replay_revision && saved.replay_revision == current.replay_revision;
        if (!out.changed.empty()) out.reason = "Connections changed";
        else if (!same || !saved.revision || !current.revision ||
                 (saved.revision != current.revision && !same_replay)) out.reason = "Graph revision changed";
        else {
            out.reason = saved.revision == current.revision ? "Project, revision and pins match"
                                                          : "Only input memory estimates differ";
            out.allowed = true;
        }
    }
    return out;
}
} // namespace cyxwiz
