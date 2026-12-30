#include "sample_trace_presentation.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz::sample_trace {
Comparison Compare(const Facts& active, const Facts& reference) {
    if (!active.available || !reference.available)
        return {"Split capture unavailable", "Choose two runs with saved split evidence."};
    const bool missing = active.membership.empty() || reference.membership.empty();
    const bool same = active.membership == reference.membership;
    if (active.dataset.empty() || reference.dataset.empty() || active.dataset != reference.dataset) {
        std::string why = active.dataset.empty() || reference.dataset.empty() ?
            "A dataset key is missing. " : "Dataset keys differ. ";
        why += missing ? "A full assignment key is missing. " :
            same ? "Ordered roles match by position only. " : "The role sequences differ. ";
        return {"Rows cannot be aligned", why + "A row number alone cannot identify the same sample."};
    }
    if (missing) return {"Full split unverified",
        "An assignment key is missing. Check individual saved roles in the sample inspector."};
    if (!same) return {"Assignments differ", "The keys cannot identify which individual items moved."};
    return {"Recorded split matches", "Dataset and ordered role keys match. Compare batch order separately.", true};
}

std::string Coverage(const Facts& f) {
    const auto n = std::min(f.evaluation_rows.size(), f.evaluation_parts.size());
    const auto saved = std::count_if(f.evaluation_parts.begin(), f.evaluation_parts.begin()+n,
                                    [](int role) { return role >= 0 && role < 3; });
    return std::to_string(saved) + " of " + std::to_string(f.evaluation_rows.size());
}

float Scale(const std::vector<float>& saved) {
    float peak = 0;
    for (const float x : saved) if (std::isfinite(x)) peak = std::max(peak, std::abs(x));
    return peak;
}

Slice Gradient(const std::vector<float>& saved, const std::vector<size_t>& shape, size_t rows, size_t slot) {
    Slice result;
    if (!rows || slot >= rows || shape.empty() || shape.front() != rows) return result;
    size_t width = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        if (!shape[i] || width > std::numeric_limits<size_t>::max() / shape[i]) return {};
        width *= shape[i];
    }
    if (width > std::numeric_limits<size_t>::max() / rows || saved.size() > rows * width) return {};
    result.width = width;
    const size_t start = slot * width;
    if (start < saved.size()) {
        result.values.assign(saved.begin() + start, saved.begin() + std::min(start + width, saved.size()));
        result.peak = Scale(result.values);
    }
    return result;
}

int Target(const std::vector<float>& labels, size_t rows, size_t slot, size_t classes) {
    if (slot >= rows || !classes || classes > 65536) return -1;
    if (labels.size() == rows) {
        const float v = labels[slot];
        return v >= 0 && v < static_cast<float>(classes) && std::floor(v) == v ? static_cast<int>(v) : -1;
    }
    if (labels.size() / rows != classes || labels.size() % rows) return -1;
    int found = -1;
    for (size_t i = 0; i < classes; ++i) {
        const float v = labels[slot * classes + i];
        if (v == 0) continue;
        if (v != 1 || found != -1) return -1;
        found = static_cast<int>(i);
    }
    return found;
}

Prediction Predict(const std::vector<float>& output, const std::string& rule, int target) {
    Prediction result;
    if (output.size() < 2 || output.size() > 4096 || (rule != "softmax" && rule != "probabilities")) return {};
    for (float v : output) if (!std::isfinite(v)) return {};
    const auto best = std::max_element(output.begin(), output.end());
    result.best = static_cast<int>(best - output.begin());
    double sum = 0;
    for (double v : output) {
        const double p = rule == "softmax" ? std::exp(v - *best) : v;
        if (p < 0 || p > 1) return {};
        result.probabilities.push_back(p);
        sum += p;
    }
    if (rule == "probabilities" && std::abs(sum - 1.) > .001) return {};
    for (double& p : result.probabilities) p /= sum;
    if (target >= 0 && static_cast<size_t>(target) < output.size()) {
        result.target = target;
        result.surprise = rule == "softmax" ? std::log(sum) + (double(*best) - output[target])
                                             : -std::log(result.probabilities[target]);
    }
    return result;
}

Hit Point(float mouse, float train, float validation, float threshold) {
    if (!std::isfinite(validation)) return Hit::Training;
    if (!std::isfinite(train)) return Hit::Validation;
    if (std::abs(train-validation) <= threshold) return Hit::Choose;
    return std::abs(mouse-train) <= std::abs(mouse-validation) ? Hit::Training : Hit::Validation;
}
} // namespace cyxwiz::sample_trace
