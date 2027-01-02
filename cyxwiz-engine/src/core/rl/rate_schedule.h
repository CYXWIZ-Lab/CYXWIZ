#pragma once

// How a learner's learning rate moves while it trains: the schedules a
// learner node (PPO, SAC, TD3, DQN) can name, their settings' names and
// limits, and the rules themselves as plain functions. The trainers give
// what a rule returns to their optimizers, which are the only place the rate
// is kept. GUI-free.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace cyxwiz::rl {

enum class RateSchedule {
    Constant,  // the learning rate as it is set
    Linear,    // from the learning rate down to the final rate at the run's end
};

// The learner node's settings
inline constexpr const char* kRateSchedule = "rate_schedule";
inline constexpr const char* kFinalRate = "final_rate";

// A schedule as the node's setting and a saved run's plan write it
inline const char* RateScheduleName(RateSchedule schedule) {
    return schedule == RateSchedule::Linear ? "linear" : "constant";
}

inline std::optional<RateSchedule> RateScheduleNamed(std::string_view name) {
    for (const RateSchedule schedule : {RateSchedule::Constant, RateSchedule::Linear})
        if (name == RateScheduleName(schedule)) return schedule;
    return std::nullopt;
}

// Why a learning rate cannot move from learning_rate to final_rate; empty:
// it can, or nothing moves it. (That learning_rate is above 0 is each
// learner's own check.)
inline std::string RateScheduleProblem(RateSchedule schedule, float learning_rate, float final_rate) {
    if (schedule == RateSchedule::Constant) return {};
    if (!(final_rate >= 0.0f)) return "The final rate must be at least 0";
    if (learning_rate > 0.0f && final_rate > learning_rate)
        return "The final rate must not be above the learning rate: a linear schedule goes down to it";
    return {};
}

// The share of the run that is left after `steps` of its `total` environment
// steps, every copy's counted (Stable-Baselines3's progress_remaining). Below
// 0 when the last steps passed the total.
inline double ProgressLeft(int64_t steps, int64_t total) {
    return 1.0 - static_cast<double>(steps) / static_cast<double>(std::max<int64_t>(total, 1));
}

// The rate of a linear schedule: `first` at the start, `final` at the end and
// after it. A final of 0 is Stable-Baselines3's usual one, the progress left
// times the learning rate.
inline double LinearRate(double first, double final, double progress_left) {
    if (progress_left >= 1.0) return first;
    if (progress_left <= 0.0) return final;
    return final + (first - final) * progress_left;
}

// The rate that follows the KL between the policy before and after a step, as
// the legged-robot PPO (rsl_rl) has it: a KL above twice the wanted one
// divides the rate by 1.5, down to `lowest`; one below half of it (and above
// 0: a KL of 0 says nothing) multiplies it by 1.5, up to `highest`.
inline double KlFollowedRate(double rate, double kl, double wanted, double lowest, double highest) {
    if (kl > wanted * 2.0) return std::max(lowest, rate / 1.5);
    if (kl < wanted / 2.0 && kl > 0.0) return std::min(highest, rate * 1.5);
    return rate;
}

}  // namespace cyxwiz::rl
