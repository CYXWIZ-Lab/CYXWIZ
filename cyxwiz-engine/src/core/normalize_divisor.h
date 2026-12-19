#pragma once

// Normalize's one rule for a std it cannot divide by (0, below 0, not a
// number): divide by 1, still subtracting the mean. A feature whose std is 0
// holds one value, so it becomes 0 like every centred feature (scikit-learn's
// StandardScaler treats a constant column so) instead of passing through raw,
// possibly far from 0, beside features scaled to about 1. Every batcher and
// the helper that scales raw rows outside training
// (model_input_normalization.h) take their divisor from here, so a row is
// scaled alike in training, Run Test and the plots. A typed std of 0 or below
// is refused at Compile, and a measured std of 0 before the run
// (normalize_from_training.h): this covers what reaches a batcher otherwise
// (a model saved before those checks, a direct caller).

#include <cmath>

namespace cyxwiz {

inline float NormalizeDivisor(float std_dev) {
    return std::isfinite(std_dev) && std_dev > 0.0f ? std_dev : 1.0f;
}

}  // namespace cyxwiz
