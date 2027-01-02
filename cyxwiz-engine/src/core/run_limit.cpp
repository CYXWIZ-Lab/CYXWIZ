#include "run_limit.h"

#include <cstdlib>

namespace cyxwiz {
namespace {

constexpr char kStepsCode[] = "stop_after_steps_";
constexpr char kMinutesCode[] = "stop_after_minutes_";

// The number behind `prefix`, 0 for another code.
int CountOf(const std::string& code, const std::string& prefix) {
    return code.rfind(prefix, 0) == 0 ? std::atoi(code.c_str() + prefix.size()) : 0;
}

}  // namespace

void RunClock::Start(double seconds_before) {
    before_ = seconds_before;
    start_ = Now();
    started_ = true;
}

double RunClock::Seconds() const {
    return started_ ? before_ + std::chrono::duration<double>(Now() - start_).count() : before_;
}

RunLimit ReachedRunLimit(const LoaderSettings& settings, long long optimizer_steps, double trained_seconds) {
    if (settings.stop_after_steps > 0 && optimizer_steps >= settings.stop_after_steps) return RunLimit::Steps;
    if (settings.stop_after_minutes > 0 && trained_seconds >= 60.0 * settings.stop_after_minutes) return RunLimit::Minutes;
    return RunLimit::None;
}

std::string RunLimitCode(RunLimit limit, const LoaderSettings& settings) {
    if (limit == RunLimit::Steps) return kStepsCode + std::to_string(settings.stop_after_steps);
    if (limit == RunLimit::Minutes) return kMinutesCode + std::to_string(settings.stop_after_minutes);
    return {};
}

std::string RunLimitWords(const std::string& code) {
    if (const int steps = CountOf(code, kStepsCode))
        return "it trained the " + (steps == 1 ? std::string("one optimizer step") : std::to_string(steps) + " optimizer steps") +
               " of Stop after steps";
    if (const int minutes = CountOf(code, kMinutesCode))
        return "it trained for the " + (minutes == 1 ? std::string("one minute") : std::to_string(minutes) + " minutes") +
               " of Stop after minutes";
    return {};
}

}  // namespace cyxwiz
