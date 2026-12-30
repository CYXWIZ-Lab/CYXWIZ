#pragma once
#include "update_history.h"
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::studio_update {
using namespace update_history;
using Value = std::optional<double>;
struct Term {
    std::string title, detail;
    double value;
};
struct Explanation {
    std::vector<Term> terms;
    std::string reason, coverage;
    Value sum, cancellation, predicted, residual, tolerance;
    Value moment, variance, corrected, corrected_variance;
    double penalty = 0;
    bool matches = false;
};
size_t Elements(const Parameter& p);
bool Matches(const Step& s, const Parameter& p, const std::string& run, int epoch,
             const std::vector<int>& module_nodes);
const Attribution* Heads(const Step& s, const Parameter& p);
Value Cosine(const Branch& a, const Branch& b, size_t elements);
Explanation Explain(const Step& s, const Parameter& p, size_t index);
struct Scan {
    size_t checked = 0;
    std::optional<size_t> mismatch;
};
Scan Compare(const Step& s, const Parameter& p);
} // namespace cyxwiz::studio_update
