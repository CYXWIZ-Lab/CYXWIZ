#pragma once

#include <cstddef>

namespace cyxwiz::rl {

// One actor update's replay batch, before exploration or environment scaling.
// Q values refer to the stored replay actions, not the new policy's actions.
struct PolicyHealth {
    std::size_t rows = 0;
    std::size_t dimensions = 0;
    float near_limit = 0;  // fraction of all components with |action| >= 0.99
    float lower = 0;       // largest per-dimension fraction at the lower bound
    float upper = 0;       // likewise for the upper bound
    float q1 = 0;
    float q2 = 0;
    float critic_gap = 0;  // mean |Q1 - Q2|, not |mean Q1 - mean Q2|

    // A screening rule, not a judgment of task success. Opposite actions on
    // different observations need not indicate a stuck controller.
    bool Concentrated() const { return rows >= 16 && (lower >= 0.95f || upper >= 0.95f); }
};

}  // namespace cyxwiz::rl
