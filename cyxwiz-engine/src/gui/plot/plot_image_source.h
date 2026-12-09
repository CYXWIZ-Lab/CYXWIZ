#pragma once

// What a Plot node on images shows (TOFIX137): kept light, so the Plot
// window's header does not bring in the image pipeline.

#include "../../core/plot/plot_model.h"

#include <string>

namespace cyxwiz::plot {

// Where a Plot node's images come from (the node result plan's Images state).
struct ImageSource {
    bool gallery = false;     // the image-folder Data Input itself; else an image step (before and after)
    int node_id = -1;         // the plotted node
    std::string node_name;
    int input_id = -1;        // the image Data Input
    std::string input_name;
    std::string dataset;      // its images when loaded; "" while not
    std::string reason;       // not loaded: what to do
    bool operator==(const ImageSource&) const = default;
};

// The user's defaults for a Plot node's pictures (Preferences > Studio).
ImageDefaults UserImageDefaults();

}  // namespace cyxwiz::plot
