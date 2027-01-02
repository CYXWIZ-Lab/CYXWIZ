#pragma once
#include "language_rollout.h"

namespace cyxwiz::grpo {
struct Plan {
    int batches = 1, passes = 4, microbatch = 4;
    float clip = .2f, beta = .04f, rate = .0001f;
    bool per_token = false;
};
struct Metrics {
    size_t clipped = 0, actions = 0, chunks = 0, peak_logits = 0;
    float loss = 0, kl = 0, low = 1, high = 1, reward = 0;
    int batch = 0, pass = 0;
};
struct Report {
    Metrics metrics;
    rollout::Result batch;
    // Group-major, then answer-major. Only the most recent evaluated pass is retained.
    std::vector<float> advantages, logp;
    std::vector<size_t> offsets;
};
using Trace = std::shared_ptr<const Report>;
struct Result {
    Trace last;
    int updates = 0;
    std::string candidate;
};
std::string Problem(const Plan&, const rollout::Batch&);
Result Train(const rollout::Request&, rollout::Result, const Plan&, const std::string& parent,
             const rollout::Hooks& hooks = {}, const std::function<void(Trace)>& report = {});
} // namespace cyxwiz::grpo