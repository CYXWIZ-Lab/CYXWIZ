#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Forward declarations for transform configs
#include "morphology_transform.h"
#include "blur_transform.h"
#include "perspective_transform.h"
#include "pyramid_transform.h"

namespace cyxwiz {

/**
 * Resize modes for image preprocessing
 */
enum class ResizeMode {
    None,           // No resizing
    Exact,          // Resize to exact dimensions (may distort aspect ratio)
    AspectFit,      // Fit inside dimensions (preserve aspect ratio, pad)
    AspectFill,     // Fill dimensions (preserve aspect ratio, crop)
    Center          // Center crop to dimensions
};

/**
 * Image preprocessing configuration
 */
struct ImagePreprocessingConfig {
    // The Resize node's size and mode: training decodes every image once at
    // it (PrepareImageSet, TOFIX178 1.3).
    ResizeMode resize_mode = ResizeMode::None;
    int target_width = 0;
    int target_height = 0;
};

} // namespace cyxwiz
