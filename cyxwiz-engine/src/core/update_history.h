#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::update_history {
inline constexpr size_t kValues = 128, kParameters = 16, kHeads = 8, kBatches = 8;
inline constexpr int kEpochs = 8;

struct Branch {
    int node = -1, pin = -1, source = -1, output = -1, loss = -1;
    std::string label;
    double weight = 1;
    std::vector<float> gradient;
    double reduced = 0;
    bool has_reduced = false, mean = false;
};

struct Attribution {
    int module = -1, node = -1, call = 1;
    std::vector<size_t> shape;
    std::vector<Branch> heads;
};

struct Batch {
    int batch = 0; // One-based, as in backward history.
    double weight = 1; // Mean denominator or 1 for a sum.
    std::vector<float> gradient;
};

struct Parameter {
    std::string name, note;
    int module = -1, node = -1, call = 1, step = -1; // Parameter step AFTER, when known.
    std::vector<size_t> shape;
    // Row-major prefix. First and second are pre-step moments, first is velocity for SGD.
    std::vector<float> before, after, gradient, first, second, applied;
    bool frozen = false, no_decay = false;
    std::vector<Batch> batches;
};

struct Step {
    int epoch = 0, batch = 0, last_batch = 0, before_step = 0, after_step = 0;
    int total_batches = 0, accumulated = 0;
    std::string run, optimizer, note;
    double lr = 0, l1 = 0, l2 = 0, clip = 0, norm = -1, beta1 = 0, beta2 = 0, epsilon = 0,
           momentum = 0, weight_decay = 0, capture_ms = 0;
    size_t bytes = 0, omitted = 0;
    bool mean = false, joint = false, nesterov = false;
    uint64_t revision = 0;
    std::vector<Parameter> parameters;
    std::map<std::string, Attribution> branches;
    std::string branch_note;
};

bool Save(const Step& step);
std::optional<Step> Load(const std::string& run, int epoch);
}  // namespace cyxwiz::update_history
