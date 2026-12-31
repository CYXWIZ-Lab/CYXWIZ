#pragma once

#include "studio_recording.h"
#include "studio_debugger_presentation.h"
#include <functional>
#include <optional>

namespace cyxwiz {
class LayerCapture;
namespace backward_history { struct Pass; }
namespace result_trace {
inline constexpr size_t none = size_t(-1);
struct Port {
    int node = -1, pin = -1;
    bool input = false;
    size_t call = 0, layer = none, tensor = none, event = none;
    size_t width = 0, saved = 0;
    std::string name, op, reason;
    std::vector<size_t> shape;
};
struct Point {
    size_t port = none, element = 0;
    int node = -1;
    bool operator==(const Point&) const = default;
};
struct Wire {
    RecordedEdge edge;
    size_t output = none, input = none;
    std::string reason;
    int lane = 0; // Long links use separate left (-) or right (+) lanes.
};
struct Step {
    size_t wire;
    bool previous;
    Point target;
    std::string reason;
};
struct Trace {
    std::vector<Port> ports;
    std::vector<Wire> wires;
    DebuggerGraphLayout layout;
    int lanes = 0;
    size_t slot = 0;
    Point start;
    std::string reason;
    bool backward = false;
};
Trace Training(const StudioRecording&, const backward_history::Pass&, size_t slot, size_t event, size_t element);
Trace Fixed(const StudioRecording&, const LayerCapture&, size_t rows, size_t item, size_t element,
            size_t layer = none, int pin = -1);
std::vector<Step> Steps(const Trace&, const backward_history::Pass*, Point);
std::vector<bool> Path(const Trace&, const backward_history::Pass*, Point);
struct Observation {
    Point output;
    std::vector<std::pair<Point, float>> inputs;
    bool complete = false, upstream = false;
};
using Read = std::function<std::optional<float>(Point)>;
std::optional<Observation> Observe(const Trace&, const backward_history::Pass*, Point, const Read&);
} // namespace result_trace
} // namespace cyxwiz
