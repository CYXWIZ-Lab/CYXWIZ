#pragma once

// "How it works" in the node Info panel (TOFIX249): draws an explainer's
// steps (core/node_explainer_*.h) with its own clock, the Training |
// Generating tabs and restart / pause / next step. First explainer: the Cyx
// Transformer Decoder (mock approved 2026-12-06).

#include "../../core/node_explainer.h"
#include "../../core/node_metadata.h"

#include <map>
#include <string>

namespace cyxwiz {

class NodeInfoExplainer {
public:
    // Whether the node type has a "How it works" section.
    static bool Has(NodeType type);

    // Draws the section body for `type`. `parameters`: the node's values over
    // its defaults. `example`: no node yet (a hover in the node browser).
    void Render(NodeType type, const std::map<std::string, std::string>& parameters, bool example);

private:
    node_explainer::Mode mode_ = node_explainer::Mode::Training;
    bool playing_ = true;
    size_t step_ = 0;
    float phase_ = 0.0f;     // 0..1 inside the current step
    std::string shown_key_;  // settings + mode the animation started with
};

}  // namespace cyxwiz
