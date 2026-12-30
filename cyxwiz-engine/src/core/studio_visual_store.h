#pragma once

#include <cstdint>
#include <string>
#include <optional>
#include <vector>

namespace cyxwiz::studio_visuals {
struct Output {
    std::string project, port;
    uint64_t revision = 0;
    int node = -1;
    size_t module = 0, call = 0, rows = 0, classes = 0;
    std::vector<float> scores;
};
// Read only the final class scores, on a worker, without loading model weights.
std::optional<Output> ReadOutput(const std::string& run, int epoch);
}
