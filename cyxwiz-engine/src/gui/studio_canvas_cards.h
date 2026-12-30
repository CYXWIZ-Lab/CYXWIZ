#pragma once

#include "../core/audio_input_presentation.h"
#include "../core/graph_model.h"
#include "../core/studio_canvas_detail.h"
#include <array>
#include <imgui.h>
#include <unordered_map>

namespace gui::studio_cards {

struct Sample {
    std::array<float, 192> pixels{};
    std::array<int, 17> histogram{};
};
using Samples = std::unordered_map<int, Sample>;
Samples CollectSamples(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links);

// The names of a node's output pins (none: empty) and their rows, from the card's top
struct PinNames {
    const std::vector<cyxwiz::audio_input_view::CanvasPinLabel>& labels;
    float offset, pitch;
};

void Draw(ImDrawList& draw, const MLNode& node, const ImVec2& min, const ImVec2& max, float zoom,
          cyxwiz::studio_canvas::Detail level, ImU32 colour,
          ImFont* icons, const char* glyph, bool selected, bool show_name, int ordinal, const Samples& samples, float footer,
          const PinNames& names);
} // namespace gui::studio_cards
