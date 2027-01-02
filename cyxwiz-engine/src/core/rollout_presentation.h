#pragma once
#include "language_rollout.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz::rollout::presentation {
inline bool Ready(const feedback::Decoder& d) {
    return !d.package.empty() || (!d.graph.empty() && !d.checkpoint.empty());
}
inline const char* Blocker(const Request& q) {
    if (!Ready(q.policy)) return "Choose a policy graph and its checkpoint or a model package.";
    if (!Ready(q.reference)) return "Choose a frozen reference.";
    if (!Ready(q.reward)) return "Choose the decoder used to fit the scorer.";
    if (q.scorer.empty()) return "Choose an exported reward scorer.";
    if (q.prompts.empty()) return "Open a JSONL prompt set.";
    if (q.per_group < 1 || q.per_group > 64 || q.max_tokens < 1 || q.max_tokens > 8192)
        return "Review the batch limits.";
    return "";
}
// Exercise the same handoff checks on one trace, never mutating or copying the full batch.
inline std::string FailurePreview(const Batch& source, int scenario) {
    if (!scenario || source.groups.empty() || source.groups.front().answers.empty()) return {};
    Batch probe;
    probe.snapshot = source.snapshot;
    probe.snapshot.per_group = 1;
    const auto& g = source.groups.front();
    const auto& sample = g.answers.front();
    if (sample.actions.empty()) return {};
    probe.groups.push_back({g.id,
                            {},
                            g.prompt_ids,
                            {{sample.seed,
                              sample.stop,
                              sample.reward,
                              sample.replay_kl,
                              sample.reference_kl,
                              sample.actions,
                              {}}}});
    auto& group = probe.groups.front();
    auto& a = group.answers.front();
    auto policy = probe.snapshot.policy;
    switch (scenario) {
    case 1:
        policy.clear();
        break;
    case 2:
        group.answers.clear();
        break;
    case 3:
        a.actions.front().id = static_cast<uint32_t>(probe.snapshot.eos);
        break;
    case 4:
        a.actions.front().old_logp -= 0.25f;
        break;
    case 5:
        a.actions.front().reference_logp = 1.f;
        break;
    case 6:
        a.reward = std::numeric_limits<float>::quiet_NaN();
        break;
    case 7:
        ++a.seed;
        break;
    default:
        return {};
    }
    try {
        Validate(probe, policy);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "Unexpected acceptance";
}
inline std::string Preview(const std::string& text, size_t limit = 512) {
    if (text.size() <= limit) return text;
    while (limit && (static_cast<unsigned char>(text[limit]) & 0xc0) == 0x80)
        --limit;
    return text.substr(0, limit) + "…";
}

struct Range {
    double mean = 0;
    size_t eos = 0;
};
inline Range Summary(const Group& g) {
    Range r;
    for (const auto& a : g.answers) {
        r.mean += a.reward;
        r.eos += a.stop == Stop::Eos;
    }
    if (!g.answers.empty()) r.mean /= g.answers.size();
    return r;
}
inline float Coordinate(float value, const Metrics& m) {
    if (m.lowest >= m.highest) return 0.5f;
    return static_cast<float>(
        std::clamp((double(value) - m.lowest) / (double(m.highest) - m.lowest), 0., 1.));
}
inline double Ratio(const Action& a) {
    return std::exp(double(a.replay_logp) - a.old_logp);
}
} // namespace cyxwiz::rollout::presentation
