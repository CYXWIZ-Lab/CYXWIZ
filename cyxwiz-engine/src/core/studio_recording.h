#pragma once

#include <array>
#include <map>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gui { struct MLNode; struct NodeLink; }

namespace cyxwiz {

struct RecordedNode {
    int id = -1;
    int type = -1;
    std::string name;
    std::vector<std::array<int, 3>> pins{}; // direction, pin ID, type
    float x = 0, y = 0;
    // Display metadata only. Graph identity uses the directed pin IDs above.
    std::map<int, std::string> pin_names{};
};
using RecordedEdge = std::array<int, 5>; // source, pin, destination, pin, type

struct StudioRecording {
    std::string project;
    uint64_t revision = 0;
    std::vector<RecordedNode> nodes;
    std::vector<RecordedEdge> edges;
    // Optional and separate from the revision used to locate recorded tensors.
    uint64_t replay_revision = 0;
    const RecordedNode* Find(int id) const;
    std::string Encode() const;
    static StudioRecording Decode(const std::string& text);
};

struct StudioMatch {
    std::string reason;
    bool allowed = false;
    bool route_checked = false;
    std::vector<RecordedEdge> changed;
};

std::string StudioProjectKey(const std::filesystem::path& root);
StudioRecording RecordStudioGraph(const std::filesystem::path& root, uint64_t revision,
                                  const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);
StudioMatch MatchStudioGraph(const StudioRecording& saved, const StudioRecording& current, int id);
bool RestoreStudioReplayRevision(StudioRecording& saved, const std::string& checkpoint_graph);

} // namespace cyxwiz
