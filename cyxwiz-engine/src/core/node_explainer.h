#pragma once

// "How it works" in the node Info panel (TOFIX249): what a node does inside
// the Engine, with that node's own settings, as a short animation of steps.
// An explainer turns a node's settings into the steps, captions and facts
// below; the Info panel draws any explainer's steps. Pure data: no ImGui, no
// registry, no backend calls.

#include <string>
#include <vector>

namespace cyxwiz::node_explainer {

// The tabs above the drawing.
enum class Mode { Training, Generating };

enum class StepKind {
    Input,     // the node's input arrives
    Signal,    // something is added before a pass (step embedding, input injection)
    Pass,      // a block pass in training
    Cache,     // a block pass when generating: it reads and extends its cache
    Output,    // the result leaves the node
    Gradient,  // backward through one pass
    Update     // the optimizer step
};

struct Step {
    StepKind kind = StepKind::Input;
    int pass = 0;        // 1-based pass the step belongs to; 0 = none
    std::string title;   // drawn bright: "Pass 2 of 4."
    std::string text;    // the rest of the caption
};

struct Fact {
    std::string label;
    std::string value;
};

}  // namespace cyxwiz::node_explainer
