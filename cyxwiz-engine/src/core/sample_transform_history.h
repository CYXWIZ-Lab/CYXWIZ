#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::backward_history {
struct TransformStep {
    std::string name, before, after;
    std::vector<std::string> decisions;
};
// Filled once while producing the first batch, before the queue publishes it.
struct ImageReceipt {
    std::vector<int64_t> rows;
    std::vector<TransformStep> steps;
};
} // namespace cyxwiz::backward_history
