// The learning rate's rules alone (core/rl/rate_schedule.h): the progress
// left, the linear rate, the rate that follows the KL, a schedule's name and
// what a schedule's settings refuse. Header only: no device, no networks.

#include "core/rl/rate_schedule.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace {

using namespace cyxwiz::rl;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

void CheckProgress() {
    Check(ProgressLeft(0, 1000) == 1.0, "a run that starts has all of itself left");
    Check(ProgressLeft(250, 1000) == 0.75, "a quarter of the steps leaves three quarters");
    Check(ProgressLeft(1000, 1000) == 0.0, "the last step leaves nothing");
    Check(ProgressLeft(1500, 1000) == -0.5, "steps past the total leave less than nothing");
    Check(std::isfinite(ProgressLeft(10, 0)), "a total of 0 divides by nothing");
}

void CheckLinear() {
    Check(LinearRate(3e-4, 0.0, 1.0) == 3e-4, "linear: the first rate at the start");
    Check(LinearRate(3e-4, 0.0, 0.0) == 0.0, "linear: a final rate of 0 at the end");
    Check(LinearRate(3e-4, 1e-5, 0.0) == 1e-5, "linear: the final rate itself at the end");
    Check(LinearRate(3e-4, 0.0, 0.3) == 3e-4 * 0.3, "linear: to 0 it is the progress left times the first rate");
    Check(LinearRate(1.0, 0.5, 0.5) == 0.75, "linear: half way between the first and the final rate");
    Check(LinearRate(3e-4, 1e-5, 1.5) == 3e-4, "linear: no higher than the first rate before the start");
    Check(LinearRate(3e-4, 1e-5, -0.2) == 1e-5, "linear: no lower than the final rate after the end");
    Check(LinearRate(3e-4, 3e-4, 0.37) == 3e-4, "linear: a final rate equal to the first stays there");
    // It never goes up, and never leaves the two rates
    double before = 1e-3;
    for (int step = 0; step <= 1000; ++step) {
        const double rate = LinearRate(1e-3, 1e-4, ProgressLeft(step, 1000));
        Check(rate <= before && rate >= 1e-4, "linear: goes down at step " + std::to_string(step));
        before = rate;
    }
}

void CheckKl() {
    constexpr double wanted = 0.01, lowest = 1e-5, highest = 1e-2;
    const auto next = [&](double rate, double kl) { return KlFollowedRate(rate, kl, wanted, lowest, highest); };
    Check(next(1e-3, 0.05) == 1e-3 / 1.5, "KL: far above the wanted one, the rate goes down by 1.5");
    Check(next(1e-3, 0.001) == 1e-3 * 1.5, "KL: far below the wanted one, the rate goes up by 1.5");
    Check(next(1e-3, 0.01) == 1e-3, "KL: as wanted, the rate stays");
    // At the thresholds themselves nothing moves; just past them it does
    Check(next(1e-3, wanted * 2.0) == 1e-3, "KL: at twice the wanted one the rate stays");
    Check(next(1e-3, std::nextafter(wanted * 2.0, 1.0)) == 1e-3 / 1.5, "KL: just above twice the wanted one it goes down");
    Check(next(1e-3, wanted / 2.0) == 1e-3, "KL: at half the wanted one the rate stays");
    Check(next(1e-3, std::nextafter(wanted / 2.0, 0.0)) == 1e-3 * 1.5, "KL: just below half the wanted one it goes up");
    Check(next(1e-3, 0.0) == 1e-3, "KL: of 0 says nothing, the rate stays");
    Check(next(1e-3, -1e-9) == 1e-3, "KL: a rounding below 0 says nothing either");
    Check(next(1e-3, std::numeric_limits<double>::quiet_NaN()) == 1e-3, "KL: that is no number leaves the rate");
    // The bounds
    Check(next(1.2e-5, 0.05) == lowest, "KL: the rate goes no lower than the lowest");
    Check(next(lowest, 0.05) == lowest, "KL: the lowest rate stays at the lowest");
    Check(next(9e-3, 0.001) == highest, "KL: the rate goes no higher than the highest");
    Check(next(highest, 0.001) == highest, "KL: the highest rate stays at the highest");
}

void CheckNames() {
    for (const RateSchedule schedule : {RateSchedule::Constant, RateSchedule::Linear})
        Check(RateScheduleNamed(RateScheduleName(schedule)) == schedule,
              std::string("the schedule ") + RateScheduleName(schedule) + " reads back from its name");
    Check(!RateScheduleNamed("cosine") && !RateScheduleNamed("") && !RateScheduleNamed("Linear"),
          "a word that names no schedule is none");
}

void CheckProblems() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Check(RateScheduleProblem(RateSchedule::Linear, 3e-4f, 0.0f).empty(), "a linear schedule to 0 is sound");
    Check(RateScheduleProblem(RateSchedule::Linear, 3e-4f, 3e-4f).empty(), "a final rate equal to the learning rate is sound");
    Check(!RateScheduleProblem(RateSchedule::Linear, 3e-4f, -1e-5f).empty(), "a final rate below 0 is refused");
    Check(!RateScheduleProblem(RateSchedule::Linear, 3e-4f, nan).empty(), "a final rate that is no number is refused");
    Check(!RateScheduleProblem(RateSchedule::Linear, 3e-4f, 1e-3f).empty(), "a final rate above the learning rate is refused");
    Check(RateScheduleProblem(RateSchedule::Constant, 3e-4f, -1.0f).empty(), "a constant rate has no final rate to refuse");
}

}  // namespace

int main() {
    CheckProgress();
    CheckLinear();
    CheckKl();
    CheckNames();
    CheckProblems();
    if (failures > 0) {
        std::printf("test_rl_rate_schedule: %d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_rl_rate_schedule: all checks passed\n");
    return EXIT_SUCCESS;
}
