#pragma once
#include "language_rollout.h"

namespace cyxwiz::lmppo {
struct Plan {
    int passes = 4, microbatch = 4;
    float clip = .2f, value_clip = .02f, gamma = 1.f, lambda = .95f, beta = .04f, value_weight = .5f,
          rate = .0001f;
    bool normalize = true, bootstrap_limit = false, context_terminal = false;
};
struct Metrics {
    int pass = 0;
    size_t actions = 0, clipped = 0, outside = 0, value_clipped = 0, chunks = 0, peak_logits = 0;
    float loss = 0, policy = 0, value = 0, drift = 0, low = 1, high = 1;
};
struct Targets {
    std::vector<size_t> offsets;
    std::vector<float> reward, old_value, returns, advantage;
};
struct Report {
    Metrics metrics;
    std::shared_ptr<const Targets> targets;
    std::vector<float> logp, value;
};
using Trace = std::shared_ptr<const Report>;
struct Result {
    Trace last;
    int updates = 0;
    std::string candidate, restart;
};
struct Hooks {
    rollout::Hooks worker;
    std::function<void(Trace)> report;
    // End at the next completed optimizer step and publish a restart instead of a candidate.
    std::function<bool()> save;
};
std::string Problem(const Plan &, const rollout::Batch &);
Result Train(const rollout::Request &, rollout::Result, const Plan &, const std::string &parent,
             const Hooks &hooks = {}, const std::string &restart = {});
} // namespace cyxwiz::lmppo
