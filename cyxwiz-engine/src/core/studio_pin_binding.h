#pragma once
#include "studio_recording.h"

namespace cyxwiz {
// Sequential modules expose one tensor on each side. Multiple declared pins
// are safe to label only when the recorded wires use just one of them.
inline int StudioBoundaryPin(const StudioRecording& graph, const RecordedNode& node, bool input) {
    int single = -1, count = 0;
    for (auto p : node.pins) {
        if (p[0] != !input) continue;
        single = p[1];
        ++count;
    }
    if (count <= 1) return single;
    int wired = -1;
    for (const auto& edge : graph.edges) {
        if (edge[input ? 2 : 0] != node.id) continue;
        const int id = edge[input ? 3 : 1];
        if (wired >= 0 && wired != id) return -1;
        wired = id;
    }
    for (auto p : node.pins) if (p[0] == !input && p[1] == wired) return wired;
    return -1;
}
} // namespace cyxwiz
