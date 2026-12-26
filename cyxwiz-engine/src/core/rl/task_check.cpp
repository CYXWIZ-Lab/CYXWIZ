#include "task_check.h"

#include "../../plugin/registries/plugin_environment_registry.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <utility>

namespace cyxwiz::rl {

namespace {

// How many different values of an action the check tries: each choice; the middle, the low and the high bound
int Patterns(const plugin::PluginEnvironmentAction& action) { return action.choices > 0 ? action.choices : 3; }

using Clock = std::chrono::steady_clock;

constexpr int kEnoughSteps = 100;
constexpr int kHold = 8;  // steps an action is held, so that it moves something before the next one
constexpr size_t kRuns = 2;
constexpr size_t kCopies = static_cast<size_t>(kTaskCheckCopies);

// The buffers hold these before each call: what still does afterwards was not written. The number is
// a NaN with bits of its own, so no value an environment works out is taken for it.
constexpr uint32_t kUnwrittenBits = 0x7FC5A5A5u;
constexpr uint8_t kUnwrittenFlag = 0xA5;
constexpr int32_t kUnwrittenEnding = std::numeric_limits<int32_t>::min();

bool Unwritten(float value) { return std::bit_cast<uint32_t>(value) == kUnwrittenBits; }
void Clear(std::vector<float>& values) { std::fill(values.begin(), values.end(), std::bit_cast<float>(kUnwrittenBits)); }

// How far two runs of one seed may be apart. The contract says the same run, and on one machine a
// simulation repeats bit for bit; one that adds up on a GPU or on several threads may round the last
// digits otherwise. 1e-6 of a number (of 1, for smaller ones) is some eight roundings of a float, and
// nothing to a policy. Another start, or other random draws, are far beyond it.
double Tolerance(double a, double b) { return 1e-6 * std::max({1.0, std::abs(a), std::abs(b)}); }

std::string Count(int n, const char* one, const char* many) { return std::to_string(n) + " " + (n == 1 ? one : many); }

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", value);
    return text;
}

std::string CopyName(size_t copy) { return "copy " + std::to_string(copy); }

// "At step 12, ", "At the start, "
std::string At(int step) { return step == 0 ? "At the start, " : "At step " + std::to_string(step) + ", "; }

std::string Reason(const std::string& error) { return error.empty() ? "it gave no reason." : error; }

const char* CheckedWords(TaskCheckId id) {
    switch (id) {
        case TaskCheckId::Starts: return "Starts";
        case TaskCheckId::Steps: return "Steps";
        case TaskCheckId::Finite: return "Finite numbers";
        case TaskCheckId::SameSeed: return "Same seed, same run";
        case TaskCheckId::Actions: return "Range of actions";
        case TaskCheckId::Ends: return "Episode ends";
        case TaskCheckId::RewardTerms: return "Reward terms";
    }
    return "";
}
constexpr size_t kChecks = static_cast<size_t>(TaskCheckId::RewardTerms) + 1;

// What is wrong with a row of numbers; empty: nothing
std::string BadNumber(const float* row, size_t width, const std::string& what) {
    for (size_t k = 0; k < width; ++k) {
        if (std::isfinite(row[k])) continue;
        return what + (width > 1 ? "[" + std::to_string(k) + "]" : std::string()) +
               (Unwritten(row[k])    ? " was not written"
                : std::isnan(row[k]) ? " is not a number"
                                     : " is infinite");
    }
    return {};
}

class Checker {
public:
    Checker(const TaskCheckSpec& spec, std::stop_token stop, std::function<void(int)> on_step)
        : spec_(spec), stop_(std::move(stop)), on_step_(std::move(on_step)), began_(Clock::now()) {}

    TaskCheckResult Check() {
        try {
            if (Start()) Trace();
        } catch (const std::exception& e) {  // not every platform's crash isolation catches one
            End(phase_, std::string("It threw an exception: ") + e.what());
        } catch (...) {
            End(phase_, "It threw something that is not a std::exception.");
        }
        for (auto& run : runs_) run.batch.reset();
        return Report();
    }

private:
    struct Run {
        std::unique_ptr<plugin::EnvironmentBatch> batch;
        std::vector<float> observations, final_observations, rewards, terms;
        std::vector<uint8_t> terminated, truncated;
        std::vector<int32_t> ended_by;
        std::array<int, kCopies> length{};  // steps of each copy's episode so far
        bool Ended(size_t copy) const { return terminated[copy] != 0 || truncated[copy] != 0; }
    };

    // Where two runs differ
    struct Difference {
        double size = 0.0;  // infinite: a number in one run only
        int step = 0;
        size_t copy = 0;
        std::string what;
        std::string Place() const {
            return what + " of " + CopyName(copy) + (step == 0 ? " at the start" : " at step " + std::to_string(step));
        }
        std::string Size() const { return std::isfinite(size) ? Number(size) : "between a number and none"; }
    };

    // The first problem of a check is the one to tell
    void Fail(TaskCheckId id, const std::string& text) {
        auto& problem = problems_[static_cast<size_t>(id)];
        if (problem.empty()) problem = text;
    }
    // Always false: the check cannot go on
    bool End(TaskCheckId id, const std::string& text) {
        Fail(id, text);
        stopped_ = TaskCheckStop::Failed;
        return false;
    }

    bool Interrupted() {
        if (stop_.stop_requested()) stopped_ = TaskCheckStop::Cancelled;
        else if (Clock::now() - began_ >= spec_.time) stopped_ = TaskCheckStop::OutOfTime;
        else return false;
        return true;
    }

    // Two batches, not one reset twice: a curriculum may go on over a batch's Resets, and two trainings
    // of one seed start from new copies too.
    bool Start() {
        phase_ = TaskCheckId::Starts;
        std::string error;
        for (auto& run : runs_) {
            if (Interrupted()) return false;
            run.batch = plugin::PluginEnvironmentRegistry::Instance().Create(spec_.environment_key, spec_.settings,
                                                                             kTaskCheckCopies, error);
            if (!run.batch) return End(TaskCheckId::Starts, "Its copies could not be made: " + Reason(error));
        }
        info_ = runs_[0].batch->Info();
        const auto& again = runs_[1].batch->Info();
        if (again.ObservationSize() != info_.ObservationSize() || again.ActionSize() != info_.ActionSize() ||
            again.OneChoice() != info_.OneChoice() || again.ChoiceCount() != info_.ChoiceCount() ||
            again.reward_terms.size() != info_.reward_terms.size() || again.endings.size() != info_.endings.size())
            return End(TaskCheckId::Starts, "Made a second time with the same settings, it is described with other sizes.");
        observation_size_ = static_cast<size_t>(info_.ObservationSize());
        for (auto& run : runs_) {
            if (Interrupted()) return false;
            run.observations.resize(kCopies * observation_size_);
            run.final_observations.resize(kCopies * observation_size_);
            run.rewards.resize(kCopies);
            run.terms.resize(kCopies * info_.reward_terms.size());
            run.terminated.resize(kCopies);
            run.truncated.resize(kCopies);
            run.ended_by.resize(info_.endings.empty() ? 0 : kCopies);
            Clear(run.observations);
            if (!run.batch->Reset(spec_.seed, run.observations.data(), error))
                return End(TaskCheckId::Starts, "Reset failed: " + Reason(error));
        }
        ready_ = true;
        bool finite = true;
        for (const auto& run : runs_) finite = FiniteObservations(run) && finite;
        CompareNumbers(&Run::observations, observation_size_, "observation");
        if (!finite) stopped_ = TaskCheckStop::Failed;
        return finite && BoundsMakeSense();
    }

    bool BoundsMakeSense() {
        constexpr float kInfinity = std::numeric_limits<float>::infinity();
        for (size_t k = 0; k < info_.actions.size(); ++k) {
            if (info_.actions[k].choices > 0) continue;
            const float low = info_.actions[k].low, high = info_.actions[k].high;
            if (low <= high && low < kInfinity && high > -kInfinity) {
                unbounded_ += FiniteActionRange(low, high).stands_in ? 1 : 0;
                continue;
            }
            return End(TaskCheckId::Actions, "action[" + std::to_string(k) + "] has no values: its bounds are " +
                                                 Number(low) + " to " + Number(high) + ".");
        }
        return true;
    }

    void Trace() {
        phase_ = TaskCheckId::Steps;
        const int budget = std::max(spec_.steps, 1);
        patterns_ = 1;
        for (const auto& action : info_.actions) patterns_ = std::max(patterns_, Patterns(action));
        const int hold = std::clamp(budget / patterns_, 1, kHold);
        std::vector<float> actions;
        int which = -1;
        while (steps_ < budget) {
            if (const int next = steps_ / hold % patterns_; next != which) {
                which = next;
                actions = TaskCheckActions(info_, kTaskCheckCopies, which);
            }
            for (auto& run : runs_) {
                if (Interrupted() || !Step(run, actions)) return;
            }
            ++steps_;
            if (on_step_) on_step_(steps_);
            tried_ = std::max(tried_, which + 1);
            bool go_on = true;
            for (auto& run : runs_) go_on = Examine(run) && go_on;
            CompareStep();
            if (!go_on) {
                stopped_ = TaskCheckStop::Failed;
                return;
            }
            if (steps_ >= kEnoughSteps && steps_ / hold >= patterns_ && episodes_ > 0) return;
        }
    }

    bool Step(Run& run, const std::vector<float>& actions) {
        Clear(run.observations);
        Clear(run.final_observations);
        Clear(run.rewards);
        Clear(run.terms);
        std::fill(run.terminated.begin(), run.terminated.end(), kUnwrittenFlag);
        std::fill(run.truncated.begin(), run.truncated.end(), kUnwrittenFlag);
        std::fill(run.ended_by.begin(), run.ended_by.end(), kUnwrittenEnding);
        const plugin::PluginEnvironmentStepBuffers out{run.observations.data(),
                                                       run.rewards.data(),
                                                       run.terminated.data(),
                                                       run.truncated.data(),
                                                       run.final_observations.data(),
                                                       run.terms.empty() ? nullptr : run.terms.data(),
                                                       run.ended_by.empty() ? nullptr : run.ended_by.data()};
        std::string error;
        if (run.batch->Step(actions.data(), out, error)) return true;
        return End(TaskCheckId::Steps, "Step " + std::to_string(steps_ + 1) + " failed: " + Reason(error));
    }

    bool FiniteObservations(const Run& run) {
        for (size_t c = 0; c < kCopies; ++c) {
            const std::string bad =
                BadNumber(run.observations.data() + c * observation_size_, observation_size_, "observation");
            if (bad.empty()) continue;
            Fail(TaskCheckId::Finite, At(steps_) + CopyName(c) + "'s " + bad + ".");
            return false;
        }
        return true;
    }

    // What a run's last step gave. False: there is no going on from it
    bool Examine(Run& run) {
        for (size_t c = 0; c < kCopies; ++c) {
            if (run.terminated[c] != kUnwrittenFlag && run.truncated[c] != kUnwrittenFlag) continue;
            Fail(TaskCheckId::Ends, At(steps_) + "Step did not write whether " + CopyName(c) + "'s episode " +
                                        (run.terminated[c] == kUnwrittenFlag ? "terminated." : "was cut."));
            // Not an end: what follows would only repeat this
            return false;
        }
        ++numbers_seen_;
        bool finite = FiniteObservations(run);
        for (size_t c = 0; c < kCopies; ++c) finite = ExamineEnd(run, c) && finite;
        ExamineEndedBy(run);

        bool rewarded = true;
        for (size_t c = 0; c < kCopies; ++c) {
            const std::string bad = BadNumber(&run.rewards[c], 1, "reward");
            if (bad.empty()) continue;
            Fail(TaskCheckId::Finite, At(steps_) + CopyName(c) + "'s " + bad + ".");
            rewarded = false;
        }
        if (rewarded) ExamineTerms(run);  // no sum can match a reward that is no number
        return finite && rewarded;
    }

    // One copy's flags and final observation, and its episode's length. False: a final number is not finite
    bool ExamineEnd(Run& run, size_t c) {
        const int limit = info_.max_episode_steps;
        const int length = ++run.length[c];
        const std::string who = At(steps_) + CopyName(c);
        if (!run.Ended(c)) {
            if (limit > 0 && length >= limit)
                Fail(TaskCheckId::Ends, who + " goes on, but its episode has taken " + Count(length, "step", "steps") +
                                            " and the step limit is " + std::to_string(limit) + ".");
            return true;
        }
        run.length[c] = 0;
        const bool cut = run.terminated[c] == 0;  // an episode that ends both ways terminated
        if (cut && limit <= 0)
            Fail(TaskCheckId::Ends, who + " was cut, but the environment has no step limit.");
        else if (cut && length < limit)
            Fail(TaskCheckId::Ends, who + " was cut after " + Count(length, "step", "steps") + ", but the step limit is " +
                                        std::to_string(limit) + ".");
        if (&run == &runs_[0]) NoteEnd(run, c, cut);

        const float* last = run.final_observations.data() + c * observation_size_;
        const auto written = std::count_if(last, last + observation_size_, [](float v) { return !Unwritten(v); });
        if (static_cast<size_t>(written) < observation_size_) {
            finals_written_ = false;
            Fail(TaskCheckId::Ends, who + " ended and got " + std::to_string(written) + " of the " +
                                        std::to_string(observation_size_) + " numbers of its final observation.");
            return true;
        }
        const std::string bad = BadNumber(last, observation_size_, "final observation");
        if (!bad.empty()) Fail(TaskCheckId::Finite, who + "'s " + bad + ".");
        return bad.empty();
    }

    void NoteEnd(const Run& run, size_t c, bool cut) {
        ++episodes_;
        limit_reached_ = limit_reached_ || cut;
        if (first_end_) return;
        first_end_ = TaskCheckEnd{static_cast<int>(c), steps_, cut, {}};
        if (cut || run.ended_by.empty()) return;
        const int32_t by = run.ended_by[c];
        if (by >= 0 && static_cast<size_t>(by) < info_.endings.size())
            first_end_->ending = info_.endings[static_cast<size_t>(by)];
    }

    void ExamineEndedBy(const Run& run) {
        if (run.ended_by.empty()) return;
        for (size_t c = 0; c < kCopies; ++c) {
            if (run.ended_by[c] != kUnwrittenEnding) continue;
            Fail(TaskCheckId::Ends, At(steps_) + "Step did not write what ended " + CopyName(c) +
                                        " (-1 for a copy that goes on).");
            return;
        }
        const std::string problem =
            plugin::EnvironmentStepProblem(kTaskCheckCopies, 0, static_cast<int>(info_.endings.size()), run.rewards.data(),
                                           run.terminated.data(), nullptr, run.ended_by.data());
        if (!problem.empty()) Fail(TaskCheckId::Ends, At(steps_) + problem + ".");
    }

    void ExamineTerms(const Run& run) {
        const size_t count = info_.reward_terms.size();
        if (count == 0) return;
        ++terms_seen_;
        for (size_t i = 0; i < run.terms.size(); ++i) {
            const std::string bad = BadNumber(&run.terms[i], 1, "reward term '" + info_.reward_terms[i % count].name + "'");
            if (bad.empty()) continue;
            Fail(TaskCheckId::RewardTerms, At(steps_) + CopyName(i / count) + "'s " + bad + ".");
            return;
        }
        const std::string problem =
            plugin::EnvironmentStepProblem(kTaskCheckCopies, static_cast<int>(count), 0, run.rewards.data(),
                                           run.terminated.data(), run.terms.data(), nullptr);
        if (!problem.empty()) Fail(TaskCheckId::RewardTerms, At(steps_) + problem + ".");
    }

    void CompareNumbers(std::vector<float> Run::*numbers, size_t width, const char* what, bool ended_only = false) {
        const auto& first = runs_[0].*numbers;
        const auto& second = runs_[1].*numbers;
        for (size_t i = 0; i < first.size(); ++i) {
            const size_t copy = i / width;
            if (ended_only && !runs_[0].Ended(copy)) continue;
            const double a = first[i], b = second[i];
            if (a == b || (!std::isfinite(a) && !std::isfinite(b))) continue;
            const bool numbers_both = std::isfinite(a) && std::isfinite(b);
            const double size = numbers_both ? std::abs(a - b) : std::numeric_limits<double>::infinity();
            const bool beyond = !numbers_both || size > Tolerance(a, b);
            if (size <= largest_.size && !(beyond && !first_beyond_)) continue;
            const Difference here{size, steps_, copy,
                                  what + (width > 1 ? "[" + std::to_string(i % width) + "]" : std::string())};
            if (size > largest_.size) largest_ = here;
            if (beyond && !first_beyond_) first_beyond_ = here;
        }
    }

    // Until an episode ends in one run only: from there on the copies are at other places of their episodes
    void CompareStep() {
        if (!parted_.empty()) return;
        CompareNumbers(&Run::rewards, 1, "reward");
        if (!info_.reward_terms.empty()) CompareNumbers(&Run::terms, info_.reward_terms.size(), "reward terms");
        for (size_t c = 0; c < kCopies; ++c) {
            const bool same_flags = (runs_[0].terminated[c] != 0) == (runs_[1].terminated[c] != 0) &&
                                    (runs_[0].truncated[c] != 0) == (runs_[1].truncated[c] != 0);
            if (!same_flags) parted_ = At(steps_) + CopyName(c) + "'s episode did not end the same way in both runs.";
            else if (!info_.endings.empty() && runs_[0].ended_by[c] != runs_[1].ended_by[c])
                parted_ = At(steps_) + CopyName(c) + "'s episode has another reason in each run.";
            if (!parted_.empty()) return;
        }
        CompareNumbers(&Run::observations, observation_size_, "observation");
        CompareNumbers(&Run::final_observations, observation_size_, "final observation", /*ended_only=*/true);
    }

    // ---- The words

    // Why what was not reached was not
    std::string WhyNot() const {
        switch (stopped_) {
            case TaskCheckStop::Cancelled: return "the check was cancelled first.";
            case TaskCheckStop::OutOfTime:
                return "the time ran out first (" + Number(std::chrono::duration<double>(spec_.time).count()) + " s).";
            case TaskCheckStop::Failed: return "the check ended early, at another problem.";
            case TaskCheckStop::Finished: break;
        }
        return "the check took no more than " + Count(steps_, "step", "steps") + ".";
    }
    static int InBoth(int seen) { return seen / static_cast<int>(kRuns); }
    std::string StepsText() const { return Count(steps_, "step", "steps"); }

    std::string FirstEndText() const {
        if (!first_end_) return {};
        std::string text = "Copy " + std::to_string(first_end_->copy) + " ended first, at step " +
                           std::to_string(first_end_->step) + ": ";
        if (first_end_->cut) return text + "cut at the step limit.";
        if (!first_end_->ending.empty()) {
            std::string ending = first_end_->ending;  // "pole_fell" reads "pole fell"
            std::replace(ending.begin(), ending.end(), '_', ' ');
            return text + ending + ".";
        }
        return text + "a terminal state, which the environment does not name.";
    }

    std::string SameSeedProblem() const {
        std::string text;
        if (first_beyond_) {
            text = "Two runs of seed " + std::to_string(spec_.seed) + " with the same actions differ, first in the " +
                   first_beyond_->Place() + " (" + first_beyond_->Size() + ").";
            if (largest_.size > first_beyond_->size)
                text += " The largest difference is " + largest_.Size() + ", in the " + largest_.Place() + ".";
        }
        if (!parted_.empty()) text += (text.empty() ? "" : " ") + parted_;
        return text;
    }

    using Told = std::pair<TaskCheckOutcome, std::string>;

    // A check with no problem, on what was seen
    Told Tell(TaskCheckId id) const {
        const Told not_reached{TaskCheckOutcome::NotChecked, "Not checked: " + WhyNot()};
        if (!ready_) return not_reached;
        if (id == TaskCheckId::Starts)
            return {TaskCheckOutcome::Passed, Count(kTaskCheckCopies, "copy", "copies") + " of " + info_.name +
                                                  " were made and reset with seed " + std::to_string(spec_.seed) +
                                                  ", twice."};
        if (id == TaskCheckId::RewardTerms && info_.reward_terms.empty())
            return {TaskCheckOutcome::NotNeeded, "The environment names no reward terms: its reward is one number."};
        if (steps_ == 0) return not_reached;
        switch (id) {
            case TaskCheckId::Starts: break;
            case TaskCheckId::Steps:
                return {TaskCheckOutcome::Passed, StepsText() + " of " + Count(kTaskCheckCopies, "copy", "copies") +
                                                      " succeeded, in two runs."};
            case TaskCheckId::Finite:
                if (InBoth(numbers_seen_) == 0) return not_reached;
                return {TaskCheckOutcome::Passed, (episodes_ > 0 && finals_written_
                                                       ? "Every observation, reward and final observation of "
                                                       : "Every observation and reward of ") +
                                                      Count(InBoth(numbers_seen_), "step", "steps") + " is a finite number."};
            case TaskCheckId::SameSeed: {
                const std::string runs = "Two runs of seed " + std::to_string(spec_.seed) + " with the same actions ";
                if (largest_.size == 0.0) return {TaskCheckOutcome::Passed, runs + "are identical over " + StepsText() + "."};
                return {TaskCheckOutcome::Passed, runs + "agree over " + StepsText() + ": the largest difference is " +
                                                      largest_.Size() + ", in the " + largest_.Place() + "."};
            }
            case TaskCheckId::Actions: return TellActions();
            case TaskCheckId::Ends: return TellEnds();
            case TaskCheckId::RewardTerms:
                if (InBoth(terms_seen_) == 0) return not_reached;
                return {TaskCheckOutcome::Passed,
                        (info_.reward_terms.size() == 1 ? std::string("The one reward term is")
                                                        : "The " + std::to_string(info_.reward_terms.size()) +
                                                              " reward terms add up to") +
                            " the reward in each of " + Count(InBoth(terms_seen_), "step", "steps") + "."};
        }
        return not_reached;
    }

    Told TellActions() const {
        const bool all = tried_ == patterns_;
        std::string text;
        if (info_.OneChoice()) {
            text = all ? "Tried each of the " + std::to_string(patterns_) + " choices."
                       : "Tried " + std::to_string(tried_) + " of the " + std::to_string(patterns_) + " choices: " + WhyNot();
        } else {
            const bool choices = std::any_of(info_.actions.begin(), info_.actions.end(),
                                             [](const auto& action) { return action.choices > 0; });
            const std::string of = (choices ? ", and the choices," : "") + std::string(" of ") +
                                   Count(info_.ActionSize(), "action", "actions");
            text = all          ? "Tried the middle, the low and the high bound" + of + "."
                   : tried_ > 1 ? "Tried the middle and the low bound" + of + ", not the high one: " + WhyNot()
                                : "Tried only the middle" + of + ": " + WhyNot();
            if (unbounded_ > 0)
                text += " " + std::to_string(unbounded_) + (unbounded_ == 1 ? " has" : " have") +
                        " no finite range: values near 0, or near the one bound, stood in.";
        }
        return {all ? TaskCheckOutcome::Passed : TaskCheckOutcome::NotChecked, text};
    }

    Told TellEnds() const {
        const int limit = info_.max_episode_steps;
        if (episodes_ == 0)
            return {TaskCheckOutcome::NotChecked,
                    "No episode ended in " + StepsText() +
                        (limit > 0 ? ", and the step limit is " + std::to_string(limit) + ": " + WhyNot()
                                   : ", and the environment has no step limit: " + WhyNot())};
        std::string text = FirstEndText() + " " + Count(episodes_, "episode", "episodes") + " ended in " + StepsText() +
                           ", each with its final observation.";
        if (limit > 0 && !limit_reached_) text += " None reached the step limit of " + std::to_string(limit) + ".";
        return {TaskCheckOutcome::Passed, text};
    }

    TaskCheckResult Report() {
        if (std::string differ = SameSeedProblem(); !differ.empty()) Fail(TaskCheckId::SameSeed, differ);
        TaskCheckResult result;
        for (size_t i = 0; i < kChecks; ++i) {
            const auto id = static_cast<TaskCheckId>(i);
            const Told told = problems_[i].empty() ? Tell(id) : Told{TaskCheckOutcome::Failed, problems_[i]};
            result.findings.push_back({id, CheckedWords(id), told.first, told.second});
        }
        result.stopped = stopped_;
        result.steps = steps_;
        result.episodes = episodes_;
        result.first_end = first_end_;
        result.first_end_text = FirstEndText();
        result.seconds = std::chrono::duration<double>(Clock::now() - began_).count();
        return result;
    }

    const TaskCheckSpec& spec_;
    std::stop_token stop_;
    std::function<void(int)> on_step_;
    Clock::time_point began_;
    TaskCheckId phase_ = TaskCheckId::Starts;  // what an exception is about
    std::array<Run, kRuns> runs_;
    plugin::PluginEnvironmentInfo info_;
    size_t observation_size_ = 0;
    bool ready_ = false;  // both runs were made and reset
    TaskCheckStop stopped_ = TaskCheckStop::Finished;
    std::array<std::string, kChecks> problems_;

    int steps_ = 0;
    int patterns_ = 0;  // different actions there are to try
    int tried_ = 0;
    int unbounded_ = 0;  // actions without a finite range
    int episodes_ = 0;
    int numbers_seen_ = 0, terms_seen_ = 0;  // steps whose numbers, whose reward terms were looked at, over both runs
    bool finals_written_ = true;
    bool limit_reached_ = false;
    std::optional<TaskCheckEnd> first_end_;

    Difference largest_;
    std::optional<Difference> first_beyond_;  // the first one beyond the tolerance
    std::string parted_;                      // where an episode ended in one run and not in the other
};

}  // namespace

TaskCheckVerdict TaskCheckResult::Verdict() const {
    const auto any = [this](TaskCheckOutcome outcome) {
        return std::any_of(findings.begin(), findings.end(), [outcome](const auto& f) { return f.outcome == outcome; });
    };
    if (any(TaskCheckOutcome::Failed)) return TaskCheckVerdict::Failed;
    return any(TaskCheckOutcome::NotChecked) || stopped != TaskCheckStop::Finished ? TaskCheckVerdict::Partly
                                                                                   : TaskCheckVerdict::Passed;
}

ActionRange FiniteActionRange(float low, float high) {
    const auto bounds = [](float value) { return std::abs(value) < std::numeric_limits<float>::max(); };
    if (bounds(low) && bounds(high)) return {low, high, false};
    if (bounds(low)) return {low, std::max(1.0, low + 1.0), true};
    if (bounds(high)) return {std::min(-1.0, high - 1.0), high, true};
    return {-1.0, 1.0, true};
}

std::vector<float> TaskCheckActions(const plugin::PluginEnvironmentInfo& info, int copies, int which) {
    std::vector<float> one;
    for (const auto& action : info.actions) {
        const int at = which % Patterns(action);  // the longest of them sets how many there are: the others go round
        const ActionRange range = FiniteActionRange(action.low, action.high);
        one.push_back(static_cast<float>(action.choices > 0 ? at
                                         : at == 1          ? range.low
                                         : at == 2          ? range.high
                                                            : 0.5 * (range.low + range.high)));
    }
    std::vector<float> actions;
    actions.reserve(static_cast<size_t>(copies) * one.size());
    for (int c = 0; c < copies; ++c) actions.insert(actions.end(), one.begin(), one.end());
    return actions;
}

TaskCheckResult RunTaskCheck(const TaskCheckSpec& spec, std::stop_token stop, std::function<void(int)> on_step) {
    return Checker(spec, std::move(stop), std::move(on_step)).Check();
}

}  // namespace cyxwiz::rl
