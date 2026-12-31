// Check task: an environment stepped with a short fixed trace of actions and
// held against its contract (core/rl/task_check.h), on a scripted environment
// that keeps it and on the same one breaking one rule at a time, on the
// Engine's own Cart Pole, and with a task's Python term.

#include "../src/core/rl/engine_terms.h"
#include "../src/core/rl/task_check.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/plugin/registries/plugin_environment_registry.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace cyxwiz;
using rl::TaskCheckId;
using rl::TaskCheckOutcome;
using rl::TaskCheckResult;
using rl::TaskCheckSpec;
using rl::TaskCheckStop;
using rl::TaskCheckVerdict;

constexpr const char* kLine = "com.example.fake:Line-v0";
constexpr const char* kCartPole = "cyxwiz.builtin:CartPole-v1";

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

enum class Fault {
    None,
    NanAtReset,
    NanObservation,
    InfiniteReward,
    NanFinal,
    UnwrittenObservation,
    OtherStart,      // the second batch starts elsewhere
    OtherRun,        // the second batch is moved at step 5
    LastDigits,      // the second batch is off by a rounding
    OtherEnd,        // copy 0 of the second batch ends a step later
    TermsOff,
    NanTerm,
    TermUnwritten,
    EndingBeyond,
    EndingWhileRunning,
    EndingUnwritten,
    NoFinal,
    FlagsUnwritten,
    LimitPassed,
    CutEarly,
    RefusesCopies,
    ThrowsAtCreate,
    RefusesReset,
    FailsStep,
    FailsSilently,
    ThrowsAtStep,
};

// What the scripted environment is now, and what was done with it
struct Script {
    Fault fault = Fault::None;
    int limit = 50;
    int ends_at = 35;  // copy 0 reaches a terminal state at this step of each episode; 0: never
    bool named = true;  // its reward terms and endings
    int choices = 0;    // discrete actions; 0: continuous ones
    std::vector<float> low = {-2.0f}, high = {4.0f};
    std::chrono::milliseconds create_takes{0}, step_takes{0};
    std::function<void(int made, int step)> on_step{};

    int made = 0;
    int alive = 0;
    std::vector<std::vector<float>> actions{};  // of the first batch, by step
};
Script g_script;

// Two copies on a line: an action moves a copy, being there pays 1 less the effort
class LineBatch final : public plugin::IEnvironmentBatch {
public:
    LineBatch(int count, int number) : count_(count), number_(number), copies_(static_cast<size_t>(count)) {
        ++g_script.alive;
    }
    int Count() const override { return count_; }
    int ObservationSize() const override { return 2; }
    int ActionSize() const override { return static_cast<int>(Actions()); }
    int RewardTermCount() const override { return g_script.named ? 2 : 0; }
    int EndingCount() const override { return g_script.named ? 2 : 0; }
    std::string LastError() const override { return error_; }
    void Release() override {
        --g_script.alive;
        delete this;
    }

    bool Reset(uint64_t seed, float* observations) override {
        if (g_script.fault == Fault::RefusesReset) return Refuse("The rail is blocked.");
        for (size_t c = 0; c < copies_.size(); ++c) {
            copies_[c] = {0.001 * static_cast<double>(seed) + 0.01 * static_cast<double>(c), 0};
            if (g_script.fault == Fault::OtherStart && number_ == 2) copies_[c].place += 0.5;
            Observe(c, observations);
        }
        if (g_script.fault == Fault::NanAtReset) observations[3] = kNan;
        return true;
    }

    bool Step(const float* actions, const plugin::PluginEnvironmentStepBuffers& out) override {
        const Fault fault = g_script.fault;
        const bool second = number_ == 2;
        ++step_;
        if (g_script.on_step) g_script.on_step(number_, step_);
        std::this_thread::sleep_for(g_script.step_takes);
        if (fault == Fault::FailsStep && step_ == 3) return Refuse("The motor is off.");
        if (fault == Fault::FailsSilently) return Refuse("");
        if (fault == Fault::ThrowsAtStep && step_ == 3) throw std::runtime_error("the rail broke");
        if (!second) g_script.actions.emplace_back(actions, actions + copies_.size() * Actions());
        for (size_t c = 0; c < copies_.size(); ++c) {
            Copy& copy = copies_[c];
            const double push = actions[c * Actions()];
            copy.place += 0.001 * push;
            if (fault == Fault::OtherRun && second && step_ == 5 && c == 1) copy.place += 0.25;
            ++copy.steps;
            const int ends_at = g_script.ends_at + (fault == Fault::OtherEnd && second ? 1 : 0);
            const bool terminated = g_script.ends_at > 0 && c == 0 && copy.steps == ends_at;
            const int limit = g_script.limit - (fault == Fault::CutEarly ? 10 : 0) + (fault == Fault::LimitPassed ? 10 : 0);
            const bool cut = !terminated && g_script.limit > 0 && copy.steps >= limit;
            out.rewards[c] = static_cast<float>(1.0 - 0.01 * std::abs(push));
            if (fault != Fault::FlagsUnwritten || c == 0) out.truncated[c] = cut ? 1 : 0;
            out.terminated[c] = terminated ? 1 : 0;
            if (out.reward_terms) {
                if (fault != Fault::TermUnwritten || step_ < 4) out.reward_terms[2 * c] = 1.0f;
                out.reward_terms[2 * c + 1] = static_cast<float>(-0.01 * std::abs(push));
                if (fault == Fault::TermsOff && step_ == 4) out.reward_terms[2 * c] = 2.0f;
                if (fault == Fault::NanTerm && step_ == 4) out.reward_terms[2 * c] = kNan;
            }
            if (out.ended_by && fault != Fault::EndingUnwritten) {
                out.ended_by[c] = terminated ? 1 : -1;
                if (fault == Fault::EndingBeyond && terminated) out.ended_by[c] = 2;
                if (fault == Fault::EndingWhileRunning && step_ == 4) out.ended_by[c] = 0;
            }
            if (terminated || cut) {
                if (fault != Fault::NoFinal) Observe(c, out.final_observations);
                if (fault == Fault::NanFinal) out.final_observations[2 * c] = kNan;
                copy = {0.02, 0};
            }
            if (fault != Fault::UnwrittenObservation || step_ < 4) Observe(c, out.observations);
        }
        if (fault == Fault::NanObservation && step_ == 6) out.observations[1] = kNan;
        if (fault == Fault::InfiniteReward && step_ == 6) out.rewards[1] = std::numeric_limits<float>::infinity();
        if (fault == Fault::LastDigits && second) out.observations[0] += 2e-7f;
        return true;
    }

private:
    static constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    struct Copy {
        double place = 0.0;
        int steps = 0;
    };
    static size_t Actions() { return g_script.choices > 0 ? 1 : g_script.low.size(); }
    bool Refuse(const std::string& why) {
        error_ = why;
        return false;
    }
    void Observe(size_t c, float* rows) const {
        rows[2 * c] = static_cast<float>(copies_[c].place);
        rows[2 * c + 1] = static_cast<float>(copies_[c].steps);
    }

    int count_;
    int number_;  // the batches are made one after the other: 1, 2
    int step_ = 0;
    std::vector<Copy> copies_;
    std::string error_;
};

class LineProvider final : public plugin::IEnvironmentProvider {
public:
    std::vector<plugin::PluginEnvironmentInfo> GetEnvironments() override {
        plugin::PluginEnvironmentInfo info;
        info.id = "Line-v0";
        info.name = "Line";
        info.observation = {{"State", 2}};
        info.max_episode_steps = g_script.limit;
        if (g_script.choices > 0) info.actions = {{.choices = g_script.choices}};
        else
            for (size_t k = 0; k < g_script.low.size(); ++k)
                info.actions.push_back({.low = g_script.low[k], .high = g_script.high[k]});
        if (g_script.named) {
            info.reward_terms = {{"there", ""}, {"effort", ""}};
            info.endings = {"left", "tipped_over"};
        }
        return {info};
    }
    plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string&, const std::map<std::string, std::string>&,
                                                             int count) override {
        std::this_thread::sleep_for(g_script.create_takes);
        if (g_script.fault == Fault::RefusesCopies) return {nullptr, "No rail to stand on."};
        if (g_script.fault == Fault::ThrowsAtCreate) throw std::runtime_error("no memory for a rail");
        return {new LineBatch(count, ++g_script.made), {}};
    }
};

// Runs the check on the line as `script` makes it. However it ends, no copy is left.
TaskCheckResult Run(const std::string& name, Script script, TaskCheckSpec spec = {}, std::stop_token stop = {}) {
    g_script = std::move(script);
    spec.environment_key = kLine;
    int told = 0;
    bool in_order = true;
    auto result = rl::RunTaskCheck(spec, std::move(stop), [&](int steps) { in_order = in_order && steps == ++told; });
    Check(in_order && told == result.steps, name + ": each step is told as it is done");
    Check(g_script.alive == 0 && result.findings.size() == 7, name + ": every copy is released, every check is told");
    return result;
}

TaskCheckResult Run(const std::string& name, Fault fault) {
    Script script;
    script.fault = fault;
    return Run(name, std::move(script));
}

// The check `id` failed with these words, and no other did
void ExpectOnly(const std::string& name, const TaskCheckResult& result, TaskCheckId id, const std::vector<std::string>& words) {
    const auto& finding = result.Of(id);
    bool ok = finding.outcome == TaskCheckOutcome::Failed && result.Verdict() == TaskCheckVerdict::Failed;
    for (const auto& word : words) ok = ok && Has(finding.text, word);
    Check(ok, name + ": " + finding.text);
    for (const auto& other : result.findings)
        if (other.id != id && other.outcome == TaskCheckOutcome::Failed)
            Check(false, name + ": also failed " + other.checked + ": " + other.text);
}

// What a check says it saw, or that it did not look
void ExpectSeen(const std::string& name, const TaskCheckResult& result, TaskCheckId id, TaskCheckOutcome outcome,
                const std::string& words) {
    const auto& finding = result.Of(id);
    Check(finding.outcome == outcome && Has(finding.text, words), name + ": " + finding.checked + ": " + finding.text);
}

void CheckGood() {
    const auto result = Run("a good environment", Fault::None);
    for (const auto& finding : result.findings)
        Check(finding.outcome == TaskCheckOutcome::Passed, "passed: " + finding.checked + ": " + finding.text);
    Check(result.Verdict() == TaskCheckVerdict::Passed && result.stopped == TaskCheckStop::Finished && result.steps == 100,
          "it is done after 100 steps: " + std::to_string(result.steps));
    // Copy 0 ends at 35 and 70, copy 1 is cut at 50 and 100
    Check(result.episodes == 4 && result.first_end && result.first_end->copy == 0 && result.first_end->step == 35 &&
              !result.first_end->cut && result.first_end->ending == "tipped_over" &&
              result.first_end_text == "Copy 0 ended first, at step 35: tipped over.",
          "how the first episode ended: " + result.first_end_text);
    Check(Has(result.Of(TaskCheckId::SameSeed).text, "identical over 100 steps"), "two runs are the same");
    Check(g_script.made == 2, "two batches of its own");
    bool same = true;
    for (const auto& step : g_script.actions) same = same && step[0] == step[1];
    Check(same && g_script.actions[0][0] == 1.0f && g_script.actions[8][0] == -2.0f && g_script.actions[16][0] == 4.0f &&
              g_script.actions[24][0] == 1.0f,
          "both copies get the middle, the low and the high bound, 8 steps each");

    Script limit;
    limit.ends_at = 0;
    const auto cut = Run("one that only runs into its limit", limit);
    Check(cut.Verdict() == TaskCheckVerdict::Passed && cut.first_end && cut.first_end->cut && cut.first_end->step == 50 &&
              cut.first_end_text == "Copy 0 ended first, at step 50: cut at the step limit.",
          "the step limit ends the first episode: " + cut.first_end_text);

    Script plain;
    plain.named = false;
    const auto unnamed = Run("one that names no terms and endings", plain);
    Check(unnamed.Of(TaskCheckId::RewardTerms).outcome == TaskCheckOutcome::NotNeeded &&
              unnamed.Verdict() == TaskCheckVerdict::Passed,
          "without reward terms there is nothing to add up: " + unnamed.Of(TaskCheckId::RewardTerms).text);
    Check(unnamed.first_end && unnamed.first_end->ending.empty() && Has(unnamed.first_end_text, "does not name"),
          "an ending without a name: " + unnamed.first_end_text);
}

void CheckNumbers() {
    ExpectOnly("NaN in the first observation", Run("NaN at reset", Fault::NanAtReset), TaskCheckId::Finite,
               {"At the start, copy 1's observation[1] is not a number"});
    const auto nan = Run("NaN in an observation", Fault::NanObservation);
    ExpectOnly("NaN in an observation", nan, TaskCheckId::Finite, {"At step 6, copy 0's observation[1] is not a number"});
    Check(nan.steps == 6 && nan.stopped == TaskCheckStop::Failed &&
              nan.Of(TaskCheckId::Actions).outcome == TaskCheckOutcome::NotChecked &&
              nan.Of(TaskCheckId::Ends).outcome == TaskCheckOutcome::NotChecked,
          "nothing goes on from it: " + nan.Of(TaskCheckId::Actions).text);
    const auto infinite = Run("infinite reward", Fault::InfiniteReward);
    ExpectOnly("an infinite reward", infinite, TaskCheckId::Finite, {"At step 6, copy 1's reward is infinite"});
    ExpectSeen("an infinite reward", infinite, TaskCheckId::RewardTerms, TaskCheckOutcome::Passed, "in each of 5 steps");
    ExpectOnly("NaN in a final observation", Run("NaN final", Fault::NanFinal), TaskCheckId::Finite,
               {"At step 35, copy 0's final observation[0] is not a number"});
    ExpectOnly("an observation that is not written", Run("unwritten", Fault::UnwrittenObservation), TaskCheckId::Finite,
               {"At step 4, copy 0's observation[0] was not written"});
}

void CheckSameSeed() {
    ExpectOnly("another start", Run("another start", Fault::OtherStart), TaskCheckId::SameSeed,
               {"observation[0] of copy 0 at the start (0.5)"});
    ExpectOnly("another run", Run("another run", Fault::OtherRun), TaskCheckId::SameSeed,
               {"observation[0] of copy 1 at step 5 (0.25)"});
    ExpectOnly("an episode that ends later", Run("another end", Fault::OtherEnd), TaskCheckId::SameSeed,
               {"At step 35, copy 0's episode did not end the same way in both runs"});
    const auto digits = Run("a rounding", Fault::LastDigits);
    Check(digits.Verdict() == TaskCheckVerdict::Passed &&
              Has(digits.Of(TaskCheckId::SameSeed).text, "the largest difference is") &&
              Has(digits.Of(TaskCheckId::SameSeed).text, "observation[0] of copy 0"),
          "the last digits may differ, and it is said: " + digits.Of(TaskCheckId::SameSeed).text);
}

void CheckTermsAndEnds() {
    ExpectOnly("reward terms that do not add up", Run("terms", Fault::TermsOff), TaskCheckId::RewardTerms,
               {"At step 4, copy 0's reward terms add up to"});
    ExpectOnly("a reward term that is no number", Run("NaN term", Fault::NanTerm), TaskCheckId::RewardTerms,
               {"At step 4, copy 0's reward term 'there' is not a number"});
    ExpectOnly("an ending out of range", Run("ending beyond", Fault::EndingBeyond), TaskCheckId::Ends,
               {"At step 35, copy 0 was ended by number 2, but the environment names 2 endings"});
    ExpectOnly("an ending of a copy that goes on", Run("ending while running", Fault::EndingWhileRunning),
               TaskCheckId::Ends, {"At step 4, copy 0 names an ending but did not terminate"});
    ExpectOnly("an ending that is not written", Run("ending unwritten", Fault::EndingUnwritten), TaskCheckId::Ends,
               {"At step 1, Step did not write what ended copy 0"});
    const auto no_final = Run("no final", Fault::NoFinal);
    ExpectOnly("no final observation", no_final, TaskCheckId::Ends,
               {"At step 35, copy 0 ended and got 0 of the 2 numbers of its final observation"});
    ExpectSeen("no final observation", no_final, TaskCheckId::Finite, TaskCheckOutcome::Passed,
               "Every observation and reward of 100 steps");
    ExpectOnly("a reward term that is not written", Run("term unwritten", Fault::TermUnwritten), TaskCheckId::RewardTerms,
               {"At step 4, copy 0's reward term 'there' was not written"});
    const auto flags = Run("flags", Fault::FlagsUnwritten);
    ExpectOnly("flags that are not written", flags, TaskCheckId::Ends,
               {"At step 1, Step did not write whether copy 1's episode was cut"});
    for (const auto id : {TaskCheckId::Finite, TaskCheckId::RewardTerms})
        ExpectSeen("flags that are not written", flags, id, TaskCheckOutcome::NotChecked, "Not checked: ");
    ExpectOnly("a step limit that is passed", Run("limit passed", Fault::LimitPassed), TaskCheckId::Ends,
               {"At step 50, copy 1 goes on", "the step limit is 50"});
    ExpectOnly("an episode cut before the limit", Run("cut early", Fault::CutEarly), TaskCheckId::Ends,
               {"At step 40, copy 1 was cut after 40 steps, but the step limit is 50"});
}

void CheckRefusals() {
    const auto none = Run("no copies", Fault::RefusesCopies);
    ExpectOnly("copies that cannot be made", none, TaskCheckId::Starts, {"No rail to stand on."});
    Check(none.Of(TaskCheckId::Finite).outcome == TaskCheckOutcome::NotChecked && none.steps == 0,
          "the rest is not checked: " + none.Of(TaskCheckId::Finite).text);
    ExpectOnly("a reset that fails", Run("reset", Fault::RefusesReset), TaskCheckId::Starts,
               {"Reset failed: The rail is blocked."});
    const auto step = Run("step", Fault::FailsStep);
    ExpectOnly("a step that fails", step, TaskCheckId::Steps, {"Step 3 failed: The motor is off."});
    Check(step.steps == 2 && step.stopped == TaskCheckStop::Failed, "two steps were good");
    ExpectOnly("a step that fails without a reason", Run("silent step", Fault::FailsSilently), TaskCheckId::Steps,
               {"Step 1 failed: The plugin com.example.fake did not step Line."});
    // The words are the platform's crash isolation's, or the exception's
    ExpectOnly("a step that throws", Run("throwing step", Fault::ThrowsAtStep), TaskCheckId::Steps, {});
    ExpectOnly("making copies throws", Run("throwing create", Fault::ThrowsAtCreate), TaskCheckId::Starts, {});

    TaskCheckSpec unknown;
    unknown.environment_key = "com.example.fake:Nowhere-v0";
    const auto missing = rl::RunTaskCheck(unknown);
    ExpectOnly("an environment that is not here", missing, TaskCheckId::Starts, {"com.example.fake:Nowhere-v0"});
}

void CheckCutShort() {
    std::stop_source before;
    before.request_stop();
    const auto never = Run("cancelled before it starts", Script{}, {}, before.get_token());
    bool none = true;
    for (const auto& finding : never.findings) none = none && finding.outcome == TaskCheckOutcome::NotChecked;
    Check(none && never.stopped == TaskCheckStop::Cancelled && never.Verdict() == TaskCheckVerdict::Partly && g_script.made == 0,
          "nothing is made: " + never.Of(TaskCheckId::Starts).text);

    std::stop_source during;
    int second_steps = 0;
    Script script;
    script.on_step = [&](int made, int step) {
        if (made == 1 && step == 4) during.request_stop();
        if (made == 2) second_steps = step;
    };
    const auto cancelled = Run("cancelled between steps", script, {}, during.get_token());
    Check(cancelled.stopped == TaskCheckStop::Cancelled && cancelled.steps == 3 && second_steps == 3 &&
              cancelled.Verdict() == TaskCheckVerdict::Partly,
          "it stops before the next step of either run: " + cancelled.Of(TaskCheckId::Actions).text);

    TaskCheckSpec brief;
    brief.time = std::chrono::milliseconds(60);
    Script slow;
    slow.step_takes = std::chrono::milliseconds(5);
    const auto timed = Run("a slow environment", slow, brief);
    Check(timed.stopped == TaskCheckStop::OutOfTime && timed.steps < 100 && timed.Verdict() == TaskCheckVerdict::Partly &&
              timed.Of(TaskCheckId::Ends).outcome == TaskCheckOutcome::NotChecked &&
              Has(timed.Of(TaskCheckId::Ends).text, "the time ran out first (0.06 s)"),
          "it stops at its time and says what it did not see: " + timed.Of(TaskCheckId::Ends).text);
    Script slow_start;
    slow_start.create_takes = std::chrono::milliseconds(80);
    const auto late = Run("copies that take long to make", slow_start, brief);
    Check(late.stopped == TaskCheckStop::OutOfTime && late.steps == 0 && g_script.made == 1,
          "making the copies counts: " + late.Of(TaskCheckId::Starts).text);

    Script endless;
    endless.ends_at = 0;
    endless.limit = 5000;
    const auto open = Run("a long episode", endless);
    Check(open.steps == rl::kTaskCheckSteps && open.stopped == TaskCheckStop::Finished &&
              open.Verdict() == TaskCheckVerdict::Partly && !open.first_end &&
              Has(open.Of(TaskCheckId::Ends).text, "No episode ended in 1100 steps, and the step limit is 5000"),
          "the step budget ends it: " + open.Of(TaskCheckId::Ends).text);
    TaskCheckSpec few;
    few.steps = 12;
    const auto twelve = Run("twelve steps", endless, few);
    Check(twelve.steps == 12 && twelve.Of(TaskCheckId::Actions).outcome == TaskCheckOutcome::Passed,
          "a short trace still tries every bound: " + twelve.Of(TaskCheckId::Actions).text);
}

void CheckActions() {
    Script choices;
    choices.choices = 3;
    const auto discrete = Run("three choices", choices);
    Check(discrete.Verdict() == TaskCheckVerdict::Passed && Has(discrete.Of(TaskCheckId::Actions).text, "each of the 3 choices"),
          "each choice is tried: " + discrete.Of(TaskCheckId::Actions).text);
    Check(g_script.actions[0] == std::vector<float>({0, 0}) && g_script.actions[8] == std::vector<float>({1, 1}) &&
              g_script.actions[16] == std::vector<float>({2, 2}) && g_script.actions[24] == std::vector<float>({0, 0}),
          "the first, the second, the third, and the first again");
    choices.choices = 50;
    TaskCheckSpec ten;
    ten.steps = 10;
    const auto many = Run("more choices than steps", choices, ten);
    Check(many.Of(TaskCheckId::Actions).outcome == TaskCheckOutcome::NotChecked &&
              Has(many.Of(TaskCheckId::Actions).text, "Tried 10 of the 50 choices"),
          "the ones not tried are said: " + many.Of(TaskCheckId::Actions).text);

    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float largest = std::numeric_limits<float>::max();
    Script open;
    open.low = {-inf, 0.0f, -inf, -largest, 5.0f};
    open.high = {inf, inf, 3.0f, largest, 6.0f};
    const auto unbounded = Run("actions without bounds", open);
    Check(unbounded.Verdict() == TaskCheckVerdict::Passed && Has(unbounded.Of(TaskCheckId::Actions).text, "4 have no finite range"),
          "finite values stand in: " + unbounded.Of(TaskCheckId::Actions).text);
    const auto first = [](int step) {  // the first copy's
        const auto& both = g_script.actions[static_cast<size_t>(step)];
        return std::vector<float>(both.begin(), both.begin() + 5);
    };
    Check(first(0) == std::vector<float>({0, 0.5f, 1, 0, 5.5f}) && first(8) == std::vector<float>({-1, 0, -1, -1, 5}) &&
              first(16) == std::vector<float>({1, 1, 3, 1, 6}),
          "around 0, or beside the one bound there is");

    // Limits that make no sense are refused where the environment is described, before a copy is made
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const std::tuple<const char*, float, float, const char*> senseless[] = {
        {"bounds the wrong way round", 1.0f, -1.0f, "action 0 has its low limit above its high one"},
        {"a bound that is no number", nan, 1.0f, "action 0 has a limit that is not a number"},
        {"no value below the low bound", inf, inf, "action 0 has its low limit at +infinity"},
        {"no value above the high bound", -inf, -inf, "action 0 has its high limit at -infinity"},
    };
    for (const auto& [name, low, high, words] : senseless) {
        Script script;
        script.low = {low};
        script.high = {high};
        const auto none = Run(name, script);
        ExpectOnly(name, none, TaskCheckId::Starts, {"Its copies could not be made", words});
        Check(none.steps == 0, std::string(name) + ": it is not stepped");
    }
}

// The Engine's own environment, alone and with a reward term in Python
void CheckCartPole() {
    TaskCheckSpec spec;
    spec.environment_key = kCartPole;
    const auto plain = rl::RunTaskCheck(spec);
    std::string told;
    for (const auto& finding : plain.findings)
        if (finding.outcome == TaskCheckOutcome::Failed || finding.outcome == TaskCheckOutcome::NotChecked) told += finding.text;
    Check(plain.Verdict() == TaskCheckVerdict::Passed && plain.first_end && !plain.first_end->cut,
          "Cart Pole keeps its contract. " + plain.first_end_text + told);

    class Scripted final : public rl::IEngineTerms {
    public:
        explicit Scripted(bool forgets) : forgets_(forgets) {}
        bool Answer(const rl::EngineTermStep& step, int, float* answers, std::string&) override {
            for (int c = 0; c < step.copies; ++c) answers[c] = forgets_ ? 0.5f : static_cast<float>(++asked_);
            return true;
        }

    private:
        bool forgets_;
        int asked_ = 0;
    };
    rl::EngineTermKind kind;
    kind.id = "py:com.example.terms/Bonus";
    kind.label = "Bonus";
    kind.provider = "com.example.terms";
    kind.version = "1.0.0";
    kind.content_hash = "sha256:one";
    kind.code_path = "terms.cyxnode/node.py";
    kind.entry = "Bonus";
    kind.approved = true;
    const auto install = [&kind](bool forgets) {
        rl::EngineTermRegistry::Instance().Set({kind}, [forgets](const std::vector<rl::EngineTerm>&, std::string&) {
            return std::make_unique<Scripted>(forgets);
        });
    };
    rl::TaskTerm term;
    term.kind = kind.id;
    term.name = "bonus";
    rl::TaskDocument document;
    document.groups[1] = {term};
    spec.settings = {{rl::kEngineTermsSetting, rl::SplitTaskDocument(document).engine_terms}};
    install(true);
    const auto with = rl::RunTaskCheck(spec);
    Check(with.Verdict() == TaskCheckVerdict::Passed && Has(with.Of(TaskCheckId::RewardTerms).text, "The 2 reward terms add up"),
          "its reward and a Python term's add up: " + with.Of(TaskCheckId::RewardTerms).text);
    install(false);
    ExpectOnly("a Python term that remembers", rl::RunTaskCheck(spec), TaskCheckId::Steps,
               {"Step 1 failed: Reward 'bonus' failed: it gave two answers"});

    // What an environment does not write is seen beside Python terms too
    const auto faulty = [&spec](const std::string& name, Fault fault) {
        Script script;
        script.fault = fault;
        return Run(name, std::move(script), spec);
    };
    install(true);
    ExpectOnly("a reward term not written beside a Python one", faulty("term unwritten, Python", Fault::TermUnwritten),
               TaskCheckId::RewardTerms, {"At step 4, copy 0's reward term 'there' was not written"});
    kind.group = 0;
    install(true);
    document.groups[1].clear();
    document.groups[0] = {term};
    spec.settings = {{rl::kEngineTermsSetting, rl::SplitTaskDocument(document).engine_terms}};
    const auto observing = faulty("a Python observation", Fault::None);
    Check(observing.Verdict() == TaskCheckVerdict::Passed, "a good environment passes with a Python observation");
    ExpectOnly("no final observation beside a Python one", faulty("no final, Python", Fault::NoFinal), TaskCheckId::Ends,
               {"At step 35, copy 0 ended and got 1 of the 3 numbers of its final observation"});
    ExpectOnly("an observation not written beside a Python one", faulty("unwritten, Python", Fault::UnwrittenObservation),
               TaskCheckId::Finite, {"At step 4, copy 0's observation[0] was not written"});
    rl::EngineTermRegistry::Instance().Set({}, {});
}

}  // namespace

int main() {
    LineProvider provider;
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    const plugin::PluginEnvironments offered(provider);
    Check(registry.Register("com.example.fake", offered.Api(), nullptr).listed == 1, "the line's environment is there");
    CheckGood();
    CheckNumbers();
    CheckSameSeed();
    CheckTermsAndEnds();
    CheckRefusals();
    CheckCutShort();
    CheckActions();
    CheckCartPole();
    registry.RemoveByPlugin("com.example.fake");
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_rl_task_check: all checks passed\n");
    return 0;
}
