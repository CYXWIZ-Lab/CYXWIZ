#pragma once
#include "language_ppo.h"
namespace cyxwiz::lmppo {
inline bool UsesBootstrap(const rollout::Answer &a, const Plan &plan) {
    return plan.bootstrap_limit && a.stop == rollout::Stop::Limit;
}
struct TokenCredit {
    float score, adjustment;
};
inline TokenCredit Credit(const rollout::Answer &answer, size_t index, const Plan &plan) {
    const auto &t = answer.actions.at(index);
    return {index + 1 == answer.actions.size() && !UsesBootstrap(answer, plan) ? answer.reward : 0.f,
            plan.beta * (t.reference_logp - t.old_logp)};
}
} // namespace cyxwiz::lmppo
