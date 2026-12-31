#pragma once

// The five task nodes on the canvas (Observations, Rewards, Ends, Start,
// Actions): a box with the node's name and its group's line in the header,
// one row per term (name, what it is, its value) and "+ Add a term". The rows
// come from the presentation model (core/rl_task_presentation.h); this file
// only measures and draws them.

#include "../core/graph_model.h"
#include "../core/rl_task_presentation.h"

#include <imgui.h>

#include <cstddef>
#include <vector>

namespace gui::task_node_canvas {

// What RowAt answers for the "+ Add a term" row and for no row
inline constexpr int kAddRow = -2;
inline constexpr int kNoRow = -1;

// The box at zoom 1, as the approved mockup has it
inline constexpr float kWidth = 300.0f;
inline constexpr float kHeaderHeight = 30.0f;
inline constexpr float kRowHeight = 24.0f;
// How tall a node with this many terms is at zoom 1 (its rows and "+ Add a term")
inline constexpr float HeightOf(size_t terms) { return kHeaderHeight + kRowHeight * static_cast<float>(terms + 1); }

struct Body {
    cyxwiz::rl_task::NodeBody rows;
    ImVec2 size{};  // the whole box, at the canvas zoom
    float header_height = 0.0f;
    float row_height = 0.0f;
};

// The node's rows as the graph has them now, and the box they need
Body Measure(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node, float zoom);

// Draws the box with its top left corner at `pos`. `colour`: the node's own
// colour (its type's, or its run state's); `selected_term`: the row marked as
// the one Properties shows, kNoRow for none.
void Draw(ImDrawList* draw_list, const ImVec2& pos, const Body& body, const MLNode& node, ImU32 colour,
          int selected_term, bool node_selected, float zoom, ImFont* icons, const char* glyph);

// The row under `mouse`: a term's place in the list, kAddRow, or kNoRow (the
// header, or outside the box)
int RowAt(const ImVec2& pos, const Body& body, const ImVec2& mouse);

}  // namespace gui::task_node_canvas
