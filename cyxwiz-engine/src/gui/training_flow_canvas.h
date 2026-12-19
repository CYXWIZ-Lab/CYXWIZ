#pragma once

// The node canvas while a graph trains, drawn (the owner's approved mockup,
// 2026-12-16; what moves where is core/training_flow_presentation). Lights
// run forward along the wires of the training path, then the gradients run
// back in amber where layers learn and the nodes they pass through glow;
// tags on the wires and one readout under the loss or the RL learner.
//
// The lights are drawn on each wire as ImNodes draws it (a link callback,
// under the nodes); the tags and the readout after the canvas, above the
// nodes, from this frame's curves. Per frame: one lookup per wire, and for
// a moving wire on screen a polyline of 12 to 48 points with a light every
// 30 units; nothing for a wire off the screen or off the path. No allocation
// once the vectors have grown; the flow itself is rebuilt only when the
// graph, its compile or the run's configuration changes.

#include "../core/training_flow_presentation.h"
#include "../core/studio_canvas_detail.h"
#include "studio_geometry.h"

#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace cyxwiz {
struct TrainingRunLive;
}

namespace gui {

class TrainingFlowCanvas {
public:
    // ----- The run, from what the Studio reads anyway

    // The model run's numbers, from the Studio bar's own copy of them.
    void TakeModelRun(bool active, bool paused, const cyxwiz::TrainingRunLive& live);
    bool ModelRunActive() const { return model_.active; }
    // `preparing`: the launch prepares the data, no run yet.
    cyxwiz::training_flow::RunSnapshot ModelSnapshot(bool preparing) const;

    // An RL run: its start, whether it waits for the GPU, its reports.
    void StartRLRun();
    void TakeRLWaiting(bool waiting) { rl_.waiting = waiting; }
    void TakeRLReport(bool learned, float mean_return);
    // `device_known`: the run's preflight is done and it steps.
    // `learning`: the run's own part now, where it says (PPO).
    cyxwiz::training_flow::RunSnapshot RLSnapshot(bool paused, bool device_known, std::optional<bool> learning) const;

    // ----- The graph

    struct GraphKey {
        uint64_t revision = 0;    // the live compile's graph hash
        uint64_t serial = 0;      // its latest result
        uint64_t generation = 0;  // the canvas's graph replacements
        size_t nodes = 0, links = 0, subgraphs = 0, expanded = 0;
        const void* config = nullptr;
        const void* rl = nullptr;
        bool operator==(const GraphKey&) const = default;
    };
    bool NeedsGraph(const GraphKey& key) const { return !has_graph_ || !(key == key_); }
    void SetGraph(const GraphKey& key, cyxwiz::training_flow::FlowGraph graph);

    // ----- Once a frame, before the canvas draws

    struct Settings {
        bool animate = true;      // lights and glow; off: the path's wires in the running colour, still
        bool show_values = true;
        int selected_node = -1;
    };
    // Returns whether the lights move this frame (the canvas then asks for
    // the full frame rate). Idle cards reuse the clean compile's shapes.
    bool Update(const cyxwiz::training_flow::RunSnapshot& run, const Settings& settings, float delta_seconds);
    // A run of the graph's kind shows on the canvas.
    bool Shows() const { return frame_.active; }
    bool IsLabelLink(int id) const {
        const auto* link = Find(id);
        return link && link->labels;
    }

    // A wire's colours this frame; nullopt: the canvas's own (no run, or off the path).
    struct LinkColours {
        ImU32 base = 0, hovered = 0, selected = 0;
    };
    std::optional<LinkColours> ColoursFor(int link_id) const;

    // From the node drawing: a node's box on the screen (for the glow and
    // the readout), and the bottom of a badge drawn under it.
    void NoteNodeBox(int node_id, const ImVec2& min, const ImVec2& max);
    void ReserveBelow(int node_id, float screen_y);

    // Around ImNodes::EndNodeEditor: the glow under the nodes and the link
    // callback, then the tags and the readout above them.
    void BeforeEndNodeEditor(float zoom, cyxwiz::studio_canvas::Detail level,
                             const ImVec2& canvas_min, const ImVec2& canvas_max);
    void AfterEndNodeEditor(const ImVec2& map_min, const ImVec2& map_max);

    // The one line on what moves on a hovered wire (beside the canvas's own hover).
    void LinkHoverTooltip(int link_id) const;
    std::string CompiledTag(int link_id) const {
        const auto* link = Find(link_id);
        return link ? link->tag : std::string{};
    }
    const std::vector<studio::Rect>& MetricBounds() const { return metric_bounds_; }

private:
    static void DrawAlongLink(int link_id, const ImVec2* curve, ImDrawList* draw_list, void* self);
    void DrawLink(size_t index, const ImVec2* curve, ImDrawList* draw_list);
    const cyxwiz::training_flow::LinkFlow* Find(int link_id) const;
    bool Glows(int node_id) const;
    // The wire as a polyline with the length along it (points_, lengths_)
    void Flatten(const ImVec2* curve);
    ImVec2 PointAt(float distance) const;

    struct ModelLive {
        bool active = false, paused = false, waiting = false, started = false, reported = false;
        cyxwiz::training_flow::Pass pass = cyxwiz::training_flow::Pass::Train;
        float loss = 0.0f, accuracy = 0.0f, mean_absolute_error = 0.0f;
    } model_;
    struct RLLive {
        bool waiting = false, learned = false;
        std::optional<float> mean_return;
    } rl_;

    bool has_graph_ = false;
    GraphKey key_;
    cyxwiz::training_flow::FlowGraph graph_;
    std::unordered_map<int, size_t> link_index_;

    Settings settings_;
    cyxwiz::training_flow::Frame frame_;
    cyxwiz::training_flow::Moment moment_;
    cyxwiz::training_flow::PhaseFollower follower_;  // an RL run's own parts
    double clock_ = 0.0;  // the cycle's seconds; stops while the run holds still

    // This frame
    float zoom_ = 1.0f;
    cyxwiz::studio_canvas::Detail level_ = cyxwiz::studio_canvas::Detail::Full;
    ImVec2 canvas_min_{0, 0}, canvas_max_{0, 0};
    ImDrawList* canvas_draw_list_ = nullptr;
    struct NodeBox {
        int node_id;
        ImVec2 min, max;
    };
    std::vector<NodeBox> boxes_;
    int reserved_node_ = -1;
    float reserved_y_ = 0.0f;
    struct PlacedTag {
        size_t index;
        ImVec2 at;
        bool backward;
    };
    std::vector<PlacedTag> tags_;
    std::vector<studio::Rect> metric_bounds_;
    std::vector<ImVec2> points_;
    std::vector<float> lengths_;
    std::vector<ImVec2> dash_;
};

}  // namespace gui
