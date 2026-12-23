#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::sample_trace {
// Small, optional run facts. No source content or local paths.
struct Facts {
    bool available = false, stratified = false, shuffled = false;
    int seed = 0;
    std::string policy, membership, objective;
    std::vector<int64_t> counts, assigned, evaluation_rows;
    std::vector<int> evaluation_parts;
    std::vector<std::vector<int64_t>> classes;
};
struct Prediction {
    int target = -1, best = -1;
    std::vector<double> probabilities;
    double surprise = -1.;
};
struct Slice {
    std::vector<float> values;
    size_t width = 0;
    float peak = 0;
    bool complete() const { return width && width == values.size(); }
};
Slice Gradient(const std::vector<float>& saved, const std::vector<size_t>& shape,
               size_t rows, size_t slot);
int Target(const std::vector<float>& labels, size_t rows, size_t slot, size_t classes);
Prediction Predict(const std::vector<float>& output, const std::string& rule, int target);
float Scale(const std::vector<float>& saved);
enum class Hit { Training, Validation, Choose };
Hit Point(float mouse, float train, float validation, float threshold);
} // namespace cyxwiz::sample_trace
