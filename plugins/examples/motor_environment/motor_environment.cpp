// SPDX-License-Identifier: Apache-2.0
// From the CyxWiz plugin SDK (examples/plugins/motor-environment): replace
// this licence with your own when you make it yours.
//
// Example plugin that is only an environment for reinforcement learning
// (plugin API 1.9): a geared DC motor turns a load to an angle. The policy
// gives the motor its voltage 50 times a second. How heavy the load is differs
// from episode to episode, and the policy is not told.
//
// Nothing here is a simulator the Engine knows: the motor is two equations in
// Motors::Step. Put your own machine, or your own simulator, in its place.
//
// The order the Engine calls this file in:
//   1. Loading: the function CYXWIZ_ENVIRONMENT_PLUGIN makes (last line)
//      creates MotorPlugin; GetEnvironments, once.
//   2. The Environment node: DescribeEnvironment and DescribeRules with the
//      node's settings, whenever they change.
//   3. A run: CreateEnvironments, then the batch's Reset once and Step for
//      every step of all copies, on the run's thread. Release ends it.
//   4. The Evaluate tab: DescribeEvaluation, CompareWithTraining, and a batch
//      for each condition.
// An exception thrown here becomes the reason the Engine shows.

#include "plugin/environment_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz::plugin;
using Settings = std::map<std::string, std::string>;

constexpr double kStep = 0.02;             // s between two voltages
constexpr float kVolts = 12.0f;            // the most the driver gives, either way
constexpr double kSpeedPerVolt = 10.0 / kVolts;    // rad/s the motor settles at, per volt
constexpr double kEmptyLag = 0.1;          // s to 63 % of that speed with no load
constexpr double kHeaviest = 20.0;         // the settings' largest load, in times the motor's own inertia
constexpr double kFarthest = 3.14159265358979;     // rad, the most it has to turn
constexpr double kOnTarget = 0.02, kStill = 0.05;  // rad and rad/s: it is there
constexpr int32_t kOnTargetEnding = 0;     // its place in the description's `endings`

// What the settings of the Environment node say
struct Task {
    double load_min = 0.0, load_max = 2.0;  // times the motor's own inertia
    int max_steps = 200;

    explicit Task(const Settings& settings) {
        for (const auto& [key, text] : settings) {
            double value = -1.0;
            std::istringstream in(text);
            in.imbue(std::locale::classic());  // "0.5" on every computer
            if (!(in >> value) || !(in >> std::ws).eof() || !(value >= 0.0 && value <= 1e6))
                throw std::invalid_argument("'" + text + "' is not a number of 0 or more (" + key + ").");
            if (key == "load_min") load_min = value;
            else if (key == "load_max") load_max = value;
            else if (key == "max_episode_steps") max_steps = static_cast<int>(value);
            else throw std::invalid_argument("The motor has no setting '" + key + "'.");
        }
        if (load_max < load_min) throw std::invalid_argument("The heaviest load is below the lightest.");
        if (max_steps < 1) throw std::invalid_argument("An episode needs 1 step or more.");
    }
};

std::string Text(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << value;
    return out.str();
}

// Copies of the motor, stepped together
class Motors final : public IEnvironmentBatch {
public:
    Motors(int count, const Task& task) : task_(task), motors_(static_cast<size_t>(count)) {}

    int Count() const override { return static_cast<int>(motors_.size()); }
    int ObservationSize() const override { return 2; }
    int ActionSize() const override { return 1; }
    int RewardTermCount() const override { return 2; }
    int EndingCount() const override { return 1; }

    // One seed gives one run: copy i draws from a generator of its own, made
    // from the seed and i alone
    bool Reset(uint64_t seed, float* observations) override {
        for (size_t i = 0; i < motors_.size(); ++i) {
            motors_[i].random = seed * 0x9E3779B97F4A7C15ull + (i + 1) * 0xD1B54A32D192ED03ull;
            Start(motors_[i], observations + 2 * i);
        }
        return true;
    }

    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        for (size_t i = 0; i < motors_.size(); ++i) {
            Motor& motor = motors_[i];
            const double volts = std::clamp(actions[i], -kVolts, kVolts);

            // The speed nears the one the voltage gives, slower with a heavy load; this is its exact solution
            const double lag = kEmptyLag * (1.0 + motor.load);
            const double settled = kSpeedPerVolt * volts;
            const double left = std::exp(-kStep / lag);
            motor.to_turn -= settled * kStep + (motor.speed - settled) * lag * (1.0 - left);
            motor.speed = settled + (motor.speed - settled) * left;
            ++motor.steps;

            const float away = static_cast<float>(-0.1 * motor.to_turn * motor.to_turn);
            const float power = static_cast<float>(-0.01 * (volts / kVolts) * (volts / kVolts));
            out.rewards[i] = away + power;
            if (out.reward_terms) {  // null when nobody asked
                out.reward_terms[2 * i] = away;
                out.reward_terms[2 * i + 1] = power;
            }

            const bool there = std::abs(motor.to_turn) < kOnTarget && std::abs(motor.speed) < kStill;
            const bool cut = !there && motor.steps >= task_.max_steps;
            out.terminated[i] = there;
            out.truncated[i] = cut;
            if (out.ended_by) out.ended_by[i] = there ? kOnTargetEnding : -1;

            // An episode that ended says what it ended on, and the next one starts in the same step
            motor.ended = there || cut;
            if (motor.ended) {
                motor.last = {motor.to_turn, motor.speed, motor.load};
                Observe(motor, out.final_observations + 2 * i);
                Start(motor, out.observations + 2 * i);
            } else {
                Observe(motor, out.observations + 2 * i);
            }
        }
        return true;
    }

    // For endings a user writes in Python: the Engine ends an episode itself
    bool RestartCopies(const uint8_t* which, float* observations) override {
        for (size_t i = 0; i < motors_.size(); ++i) {
            if (!which[i]) continue;
            motors_[i].ended = true;
            motors_[i].last = {motors_[i].to_turn, motors_[i].speed, motors_[i].load};
            Start(motors_[i], observations + 2 * i);
        }
        return true;
    }

    // For terms a user writes in Python: what can be measured, by name
    bool SelectQuantities(const std::vector<std::string>& names) override {
        for (const auto& name : names)
            selected_.push_back(name == "motor.to_turn" ? 0 : name == "motor.speed" ? 1 : 2);  // only names it listed
        return true;
    }
    int QuantityWidth() const override { return static_cast<int>(selected_.size()); }
    bool ReadQuantities(float* values, float* final_values) override {
        const size_t width = selected_.size();
        for (size_t i = 0; i < motors_.size(); ++i) {
            const Motor& motor = motors_[i];
            const double now[3] = {motor.to_turn, motor.speed, motor.load};
            const double last[3] = {motor.last.to_turn, motor.last.speed, motor.last.load};
            for (size_t k = 0; k < width; ++k) {
                values[i * width + k] = static_cast<float>(now[selected_[k]]);
                if (final_values && motor.ended) final_values[i * width + k] = static_cast<float>(last[selected_[k]]);
            }
        }
        return true;
    }

    std::string LastError() const override { return {}; }  // this one throws instead
    void Release() override { delete this; }

private:
    struct Motor {
        double to_turn = 0.0, speed = 0.0, load = 0.0;
        int steps = 0;
        uint64_t random = 0;
        bool ended = false;  // in the last Step
        struct { double to_turn = 0.0, speed = 0.0, load = 0.0; } last{};  // what that episode ended on
    };

    // SplitMix64: the same numbers with every compiler, which std's distributions are not
    static double Uniform(Motor& motor, double low, double high) {
        uint64_t z = motor.random += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return low + (high - low) * static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    }
    void Start(Motor& motor, float* observation) const {
        motor.to_turn = Uniform(motor, -kFarthest, kFarthest);
        motor.load = Uniform(motor, task_.load_min, task_.load_max);
        motor.speed = 0.0;
        motor.steps = 0;
        Observe(motor, observation);
    }
    static void Observe(const Motor& motor, float* observation) {
        observation[0] = static_cast<float>(motor.to_turn);
        observation[1] = static_cast<float>(motor.speed);
    }

    Task task_;
    std::vector<Motor> motors_;
    std::vector<int> selected_;
};

class MotorPlugin final : public IEnvironmentProvider,
                          public IEnvironmentRulesProvider,          // optional: the Task rules tab
                          public IEnvironmentEvaluationProvider {    // optional: the Evaluate tab
public:
    std::vector<PluginEnvironmentInfo> GetEnvironments() override {
        const Task task{{}};  // the settings' defaults
        PluginEnvironmentInfo motor;
        motor.id = "MotorTurn-v0";
        motor.name = "Motor turn";
        motor.description = "Turn a load to an angle with a geared DC motor and hold still there, without knowing how "
                            "heavy the load is.";
        motor.category = "Machines";
        motor.observation = {{"Angle left to turn", 1, "rad"}, {"Speed", 1, "rad/s"}};
        motor.actions = {{.name = "Voltage", .unit = "V", .low = -kVolts, .high = kVolts}};
        motor.max_episode_steps = task.max_steps;
        motor.step_seconds = kStep;
        motor.settings = {
            {.key = "load_min", .label = "Lightest load", .default_value = Text(task.load_min),
             .description = "Each episode draws its load between the lightest and the heaviest, in times the motor's "
                            "own inertia",
             .min = 0.0, .max = kHeaviest, .unit = "x"},
            {.key = "load_max", .label = "Heaviest load", .default_value = Text(task.load_max),
             .description = "The same as the lightest load: every episode has that one",
             .min = 0.0, .max = kHeaviest, .unit = "x"},
            {.key = "max_episode_steps", .label = "Episode steps", .default_value = Text(task.max_steps),
             .description = "Steps before an episode is cut; 50 are one second", .min = 1.0, .max = 100000.0}};
        motor.reward_terms = {{"Distance", "-0.1 x angle left²"}, {"Power", "-0.01 x (voltage / 12)²"}};
        motor.endings = {"On target"};
        motor.quantities = {
            {"motor.to_turn", "Angle left to turn", "Motor", "How far the load still has to turn", 1, "rad"},
            {"motor.speed", "Speed", "Motor", "How fast the load turns", 1, "rad/s"},
            {"motor.load", "Load", "Motor", "The load's inertia, in times the motor's own", 1, "1"}};
        motor.restarts_copies = true;
        return {motor};
    }

    // What the settings change in the description
    bool DescribeEnvironment(const std::string& id, const Settings& settings, PluginEnvironmentInfo& info,
                             std::string& error) override {
        if (!IEnvironmentProvider::DescribeEnvironment(id, settings, info, error)) return false;
        info.max_episode_steps = Task(settings).max_steps;
        return true;
    }

    PluginEnvironmentCreateResult CreateEnvironments(const std::string& id, const Settings& settings,
                                                     int count) override {
        if (id != "MotorTurn-v0") throw std::invalid_argument("There is no environment '" + id + "' here.");
        return {new Motors(count, Task(settings)), {}};
    }

    bool DescribeRules(const std::string&, const Settings& settings, PluginEnvironmentRules& rules,
                       std::string&) override {
        const Task task(settings);
        rules.physics = "A first-order DC motor, solved exactly";
        rules.source = "motor_environment.cpp";
        rules.rules = {
            {PluginRuleKind::Start, "At rest", "The angle to turn is drawn from -180 to 180 degrees"},
            {PluginRuleKind::Start, "Load", "Drawn from " + Text(task.load_min) + " to " + Text(task.load_max) +
                                                " times the motor's own inertia; the policy is not told"},
            {PluginRuleKind::Observation, "Angle left to turn", "How far the load still has to turn", "rad"},
            {PluginRuleKind::Observation, "Speed", "How fast it turns", "rad/s"},
            {PluginRuleKind::Action, "Voltage", "What the motor gets for the next 20 ms", "V"},
            {PluginRuleKind::Reward, "Distance", "-0.1 x the square of the angle left"},
            {PluginRuleKind::Reward, "Power", "-0.01 x the square of the part of the full voltage used"},
            {PluginRuleKind::Ending, "On target", "Less than 0.02 rad away and slower than 0.05 rad/s"}};
        return true;
    }

    // Loads the training never met tell whether the policy copes with a machine that differs from its model
    bool DescribeEvaluation(const std::string&, const Settings& settings, PluginEnvironmentEvaluation& evaluation,
                            std::string&) override {
        evaluation.conditions = {{"As trained", "The training's loads, from new starts", {}}};
        const double heavier = 2.0 * Task(settings).load_max + 1.0;
        if (heavier <= kHeaviest)
            evaluation.conditions.push_back({"Load of " + Text(heavier), "Heavier than any load of the training",
                                             {{"load_min", Text(heavier)}, {"load_max", Text(heavier)}}});
        evaluation.goals = {"On target"};
        return true;
    }
    bool CompareWithTraining(const std::string&, const Settings& trained, const Settings& played,
                             PluginTrainingCoverage& coverage, std::string&) override {
        const Task before(trained), now(played);
        // Past the training's step limit is time it never met
        coverage.covered = now.load_min <= before.load_max && now.load_max >= before.load_min &&
                           now.max_steps <= before.max_steps;
        coverage.trained_on = "loads of " + Text(before.load_min) + " to " + Text(before.load_max) + ", " +
                              std::to_string(before.max_steps) + " steps";
        return true;
    }
};

}  // namespace

CYXWIZ_ENVIRONMENT_PLUGIN(MotorPlugin)
