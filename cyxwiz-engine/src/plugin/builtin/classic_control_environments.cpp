#include "classic_control_environments.h"

#include "../environment_plugin.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace cyxwiz::plugin {

namespace {

// SplitMix64, the same on every compiler (the MuJoCo plugin uses the same
// generator for its copies).
class Random {
public:
    explicit Random(uint64_t seed = 0) : state_(seed) {}
    uint64_t Next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double Uniform(double low, double high) {
        return low + (high - low) * (static_cast<double>(Next() >> 11) * 0x1.0p-53);
    }
    static uint64_t CopySeed(uint64_t seed, int copy) {
        Random mix(seed ^ (0xD1B54A32D192ED03ull * (static_cast<uint64_t>(copy) + 1)));
        return mix.Next();
    }
    // Where the stream is: Random(State()) goes on with the same numbers
    uint64_t State() const { return state_; }

private:
    uint64_t state_;
};

// Plain values to bytes and back, for a batch's saved copies
template <class T> void Put(std::vector<uint8_t>& bytes, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* from = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), from, from + sizeof(T));
}
template <class T> bool Take(const uint8_t*& at, const uint8_t* end, T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (static_cast<size_t>(end - at) < sizeof(T)) return false;
    std::memcpy(&value, at, sizeof(T));
    at += sizeof(T);
    return true;
}

constexpr const char* kCartPoleId = "CartPole-v1";
constexpr int kCartPoleSteps = 500;
constexpr int kLongestCartPoleCondition = 50000;  // steps; within what an evaluation plays (kMaxEvaluationSteps)
// The quantities by name: the state's four numbers in the observation's order, then the steps
constexpr int kCartPoleObservation = 4;
constexpr int kCartPoleQuantityCount = 5;
constexpr const char* kCartPoleQuantities[kCartPoleQuantityCount] = {"cart.position", "cart.speed", "pole.angle",
                                                                    "pole.speed", "episode.steps"};
// What its saved copies start with: "CPB" and the number of their layout
constexpr uint32_t kCartPoleSaved = 0x01425043u;

// Gymnasium 1.2.3 classic_control/cartpole.py: Euler steps of 0.02 s; +1
// every step, the last included; ends when the cart leaves [-2.4, 2.4] or
// the pole leans past 12 degrees.
class CartPoleBatch final : public IEnvironmentBatch, public IEnvironmentBatchState {
public:
    CartPoleBatch(int count, int max_steps)
        : count_(count),
          max_steps_(max_steps),
          state_(count),
          random_(count),
          steps_(count),
          ended_state_(count),
          ended_steps_(count),
          ended_last_(count) {}

    int Count() const override { return count_; }
    int ObservationSize() const override { return kCartPoleObservation; }
    int ActionSize() const override { return 1; }

    bool Reset(uint64_t seed, float* observations) override {
        for (int i = 0; i < count_; ++i) {
            random_[i] = Random(Random::CopySeed(seed, i));
            Start(i, observations + 4 * i);
            ended_last_[i] = 0;
        }
        started_ = true;
        return true;
    }

    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        if (!started_) {
            error_ = "Reset the environments before stepping them.";
            return false;
        }
        for (int i = 0; i < count_; ++i) {
            if (actions[i] != 0.0f && actions[i] != 1.0f) {
                error_ = "Copy " + std::to_string(i) + " was given the action " + std::to_string(actions[i]) +
                         "; CartPole takes 0 (push left) or 1 (push right).";
                return false;
            }
        }
        constexpr double gravity = 9.8, masscart = 1.0, masspole = 0.1, total_mass = masspole + masscart;
        constexpr double length = 0.5, polemass_length = masspole * length, force_mag = 10.0, tau = 0.02;
        const double theta_threshold = 12 * 2 * 3.14159265358979323846 / 360;
        for (int i = 0; i < count_; ++i) {
            auto& s = state_[i];
            const double x = s[0], x_dot = s[1], theta = s[2], theta_dot = s[3];
            const double force = actions[i] == 1.0f ? force_mag : -force_mag;
            const double costheta = std::cos(theta), sintheta = std::sin(theta);
            const double temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
            const double thetaacc = (gravity * sintheta - costheta * temp) /
                                    (length * (4.0 / 3.0 - masspole * costheta * costheta / total_mass));
            const double xacc = temp - polemass_length * thetaacc * costheta / total_mass;
            s = {x + tau * x_dot, x_dot + tau * xacc, theta + tau * theta_dot, theta_dot + tau * thetaacc};
            ++steps_[i];
            const bool terminated = s[0] < -2.4 || s[0] > 2.4 || s[2] < -theta_threshold || s[2] > theta_threshold;
            const bool truncated = !terminated && steps_[i] >= max_steps_;
            float* observation = out.observations + 4 * i;
            Observe(i, observation);
            out.rewards[i] = 1.0f;
            out.terminated[i] = terminated ? 1 : 0;
            out.truncated[i] = truncated ? 1 : 0;
            ended_last_[i] = terminated || truncated ? 1 : 0;
            if (terminated || truncated) {
                for (int k = 0; k < 4; ++k) out.final_observations[4 * i + k] = observation[k];
                ended_state_[i] = s;  // what the episode ended on, for ReadQuantities
                ended_steps_[i] = steps_[i];
                Start(i, observation);
            }
        }
        error_.clear();
        return true;
    }

    std::string LastError() const override { return error_; }
    void Release() override { delete this; }

    // Named quantities: the four numbers of the state, and the episode's steps
    bool SelectQuantities(const std::vector<std::string>& names) override {
        std::vector<int> selected;
        for (const auto& name : names) {
            int found = -1;
            for (int k = 0; k < kCartPoleQuantityCount; ++k)
                if (name == kCartPoleQuantities[k]) found = k;
            if (found < 0) {
                error_ = "Cart Pole has no quantity named '" + name + "'.";
                return false;
            }
            selected.push_back(found);
        }
        selected_ = std::move(selected);
        error_.clear();
        return true;
    }
    int QuantityWidth() const override { return static_cast<int>(selected_.size()); }
    bool ReadQuantities(float* values, float* final_values) override {
        const size_t width = selected_.size();
        for (int i = 0; i < count_; ++i) {
            const size_t row = static_cast<size_t>(i) * width;
            for (size_t k = 0; k < width; ++k) values[row + k] = Quantity(selected_[k], state_[i], steps_[i]);
            if (!final_values || !ended_last_[i]) continue;
            for (size_t k = 0; k < width; ++k)
                final_values[row + k] = Quantity(selected_[k], ended_state_[i], ended_steps_[i]);
        }
        return true;
    }

    bool RestartCopies(const uint8_t* which, float* observations) override {
        for (int i = 0; i < count_; ++i) {
            if (!which[i]) continue;
            ended_last_[i] = 1;
            ended_state_[i] = state_[i];
            ended_steps_[i] = steps_[i];
            Start(i, observations + 4 * i);
        }
        error_.clear();
        return true;
    }

    // The copies in the middle of their episodes (IEnvironmentBatchState): each one's four numbers, its
    // random stream and its steps, and what ReadQuantities says of the last Step
    bool SaveState(std::vector<uint8_t>& state) override {
        state.clear();
        if (!started_) {
            error_ = "Reset the environments before their copies are saved.";
            return false;
        }
        Put(state, kCartPoleSaved);
        Put(state, static_cast<int32_t>(count_));
        Put(state, static_cast<int32_t>(max_steps_));
        for (int i = 0; i < count_; ++i) {
            Put(state, state_[i]);
            Put(state, random_[i].State());
            Put(state, static_cast<int32_t>(steps_[i]));
            Put(state, ended_state_[i]);
            Put(state, static_cast<int32_t>(ended_steps_[i]));
            Put(state, ended_last_[i]);
        }
        error_.clear();
        return true;
    }
    // A refusal leaves the batch as it was
    bool RestoreState(const uint8_t* state, size_t size) override {
        const uint8_t* at = state;
        const uint8_t* const end = state + size;
        uint32_t saved = 0;
        int32_t count = 0, max_steps = 0;
        if (!state || !Take(at, end, saved) || saved != kCartPoleSaved || !Take(at, end, count) || !Take(at, end, max_steps)) {
            error_ = "These are not the saved copies of a Cart Pole of this Engine.";
            return false;
        }
        if (count != count_ || max_steps != max_steps_) {
            error_ = "The saved copies are " + std::to_string(count) + " of episodes of " + std::to_string(max_steps) +
                     " steps; these are " + std::to_string(count_) + " of " + std::to_string(max_steps_) + ".";
            return false;
        }
        auto states = state_, ended_states = ended_state_;
        auto steps = steps_, ended_steps = ended_steps_;
        auto ended_last = ended_last_;
        std::vector<uint64_t> streams(static_cast<size_t>(count_));
        const auto finite = [](const std::array<double, 4>& numbers) {
            for (const double number : numbers)
                if (!std::isfinite(number)) return false;
            return true;
        };
        bool whole = true;
        for (int i = 0; i < count_ && whole; ++i) {
            int32_t copy_steps = 0, copy_ended_steps = 0;
            whole = Take(at, end, states[i]) && Take(at, end, streams[i]) && Take(at, end, copy_steps) &&
                    Take(at, end, ended_states[i]) && Take(at, end, copy_ended_steps) && Take(at, end, ended_last[i]) &&
                    copy_steps >= 0 && copy_steps < max_steps_ && copy_ended_steps >= 0 && copy_ended_steps <= max_steps_ &&
                    finite(states[i]) && finite(ended_states[i]) && ended_last[i] <= 1;
            steps[i] = copy_steps;
            ended_steps[i] = copy_ended_steps;
        }
        if (!whole || at != end) {
            error_ = "The saved copies of Cart Pole are damaged.";
            return false;
        }
        state_ = std::move(states);
        ended_state_ = std::move(ended_states);
        steps_ = std::move(steps);
        ended_steps_ = std::move(ended_steps);
        ended_last_ = std::move(ended_last);
        for (int i = 0; i < count_; ++i) random_[i] = Random(streams[i]);
        started_ = true;
        error_.clear();
        return true;
    }

private:
    static float Quantity(int which, const std::array<double, 4>& state, int steps) {
        return which < 4 ? static_cast<float>(state[static_cast<size_t>(which)]) : static_cast<float>(steps);
    }
    void Start(int i, float* observation) {
        for (auto& value : state_[i]) value = random_[i].Uniform(-0.05, 0.05);
        steps_[i] = 0;
        Observe(i, observation);
    }
    void Observe(int i, float* observation) const {
        for (int k = 0; k < 4; ++k) observation[k] = static_cast<float>(state_[i][k]);
    }

    int count_;
    int max_steps_;
    std::vector<std::array<double, 4>> state_;
    std::vector<Random> random_;
    std::vector<int> steps_;
    std::vector<int> selected_;  // the selected quantities: 0-3 the state's numbers, 4 the steps
    std::vector<std::array<double, 4>> ended_state_;  // per copy: what its last ended episode ended on
    std::vector<int> ended_steps_;
    std::vector<uint8_t> ended_last_;  // per copy: its episode ended in the last Step
    bool started_ = false;
    std::string error_;
};

// How many steps an episode takes with these settings. False with the reason.
bool ReadCartPoleSettings(const std::map<std::string, std::string>& settings, int& max_steps, std::string& error) {
    max_steps = kCartPoleSteps;
    for (const auto& [key, text] : settings) {
        if (key != "max_episode_steps") {
            error = "Cart Pole has no setting '" + key + "'.";
            return false;
        }
        int value = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        if (result.ec != std::errc() || result.ptr != text.data() + text.size() || value < 0) {
            error = "Episode steps must be a whole number, 0 or more (got '" + text + "').";
            return false;
        }
        if (value > 0) max_steps = value;
    }
    return true;
}

class ClassicControl final : public IEnvironmentProvider,
                             public IEnvironmentRulesProvider,
                             public IEnvironmentEvaluationProvider {
public:
    std::vector<PluginEnvironmentInfo> GetEnvironments() override {
        PluginEnvironmentInfo cartpole;
        cartpole.id = kCartPoleId;
        cartpole.name = "Cart Pole";
        cartpole.description =
            "Balance a pole on a cart by pushing it left or right. +1 for each step until the pole leans past "
            "12 degrees or the cart leaves the track.";
        cartpole.category = "Classic Control";
        cartpole.max_episode_steps = kCartPoleSteps;
        cartpole.step_seconds = 0.02;
        cartpole.settings = {{"max_episode_steps", "Episode steps", "0",
                              "Steps before an episode is cut; 0 keeps the task's own limit (500)"}};
        cartpole.quantities = {
            {kCartPoleQuantities[0], "Cart position", "Cart", "Where the cart is on the track, from its middle", 1, "m"},
            {kCartPoleQuantities[1], "Cart speed", "Cart", "How fast the cart moves", 1, "m/s"},
            {kCartPoleQuantities[2], "Pole angle", "Pole", "How far the pole leans from upright", 1, "rad"},
            {kCartPoleQuantities[3], "Pole speed", "Pole", "How fast the pole turns", 1, "rad/s"},
            {kCartPoleQuantities[4], "Episode steps", "Episode", "The steps the copy's episode has taken", 1, "1"}};
        // The observation is the first quantities, in their order
        for (int k = 0; k < kCartPoleObservation; ++k) {
            const auto& q = cartpole.quantities[static_cast<size_t>(k)];
            cartpole.observation.push_back({q.label, q.size, q.unit});
        }
        cartpole.actions = {{.name = "Push", .choices = 2, .choice_names = {"left", "right"}}};
        cartpole.restarts_copies = true;
        return {cartpole};
    }

    PluginEnvironmentCreateResult CreateEnvironments(const std::string& id,
                                                     const std::map<std::string, std::string>& settings,
                                                     int count) override {
        if (id != kCartPoleId) return {nullptr, "The Engine has no built-in environment '" + id + "'."};
        if (count < 1) return {nullptr, "Ask for at least one copy."};
        int max_steps = 0;
        std::string error;
        if (!ReadCartPoleSettings(settings, max_steps, error)) return {nullptr, error};
        return {new CartPoleBatch(count, max_steps), {}};
    }

    // Its step limit follows the setting
    bool DescribeEnvironment(const std::string& id, const std::map<std::string, std::string>& settings,
                             PluginEnvironmentInfo& info, std::string& error) override {
        return IEnvironmentProvider::DescribeEnvironment(id, settings, info, error) &&
               ReadCartPoleSettings(settings, info.max_episode_steps, error);
    }

    // As CartPoleBatch does it. The one setting changes the step limit only, which is no rule.
    bool DescribeRules(const std::string& id, const std::map<std::string, std::string>& settings,
                       PluginEnvironmentRules& rules, std::string& error) override {
        PluginEnvironmentInfo cartpole;
        if (!DescribeEnvironment(id, settings, cartpole, error)) return false;
        rules.physics = "Cart-pole equations, Euler steps";
        rules.source = "Gymnasium 1.2.3, classic_control/cartpole.py, ported into the Engine";
        rules.rules = {{PluginRuleKind::Start, "Near rest",
                        "The cart's position and speed and the pole's angle and speed are each drawn evenly from "
                        "-0.05 to 0.05, from the run's seed.",
                        "", 4}};
        for (int k = 0; k < kCartPoleObservation; ++k) {
            const auto& q = cartpole.quantities[static_cast<size_t>(k)];
            rules.rules.push_back({PluginRuleKind::Observation, q.label, q.description, q.unit, q.size});
        }
        rules.rules.push_back(
            {PluginRuleKind::Action, "Push", "0 pushes the cart left, 1 pushes it right, with 10 N either way", "", 1});
        rules.rules.push_back({PluginRuleKind::Reward, "Each step", "+1, the last step of an episode included", "", 1});
        rules.rules.push_back(
            {PluginRuleKind::Ending, "Cart off the track", "The cart is more than 2.4 m from the middle", "", 1});
        rules.rules.push_back(
            {PluginRuleKind::Ending, "Pole down", "The pole leans more than 12 degrees from upright", "", 1});
        return true;
    }

    // The step limit is all that can be changed: a policy that only slows its drift is found out past the
    // steps it was trained on
    bool DescribeEvaluation(const std::string& id, const std::map<std::string, std::string>& settings,
                            PluginEnvironmentEvaluation& evaluation, std::string& error) override {
        PluginEnvironmentInfo cartpole;
        if (!DescribeEnvironment(id, settings, cartpole, error)) return false;
        const int steps = cartpole.max_episode_steps;
        evaluation.conditions = {{"As trained", "Episodes of the training's length, from new starts", {}}};
        for (const int times : {2, 4}) {
            if (steps > kLongestCartPoleCondition / times) break;
            const std::string longer = std::to_string(steps * times);
            evaluation.conditions.push_back({longer + " steps", "Keeps the pole up " + std::to_string(times) +
                                                                    " times as long as an episode of its training",
                                             {{"max_episode_steps", longer}}});
        }
        return true;
    }

    // Training meets every step up to its limit, so a shorter episode is nothing new
    bool CompareWithTraining(const std::string& id, const std::map<std::string, std::string>& trained,
                             const std::map<std::string, std::string>& played, PluginTrainingCoverage& coverage,
                             std::string& error) override {
        PluginEnvironmentInfo before, now;
        if (!DescribeEnvironment(id, trained, before, error) || !DescribeEnvironment(id, played, now, error)) return false;
        coverage.covered = now.max_episode_steps <= before.max_episode_steps;
        coverage.trained_on = "episodes of up to " + std::to_string(before.max_episode_steps) + " steps";
        return true;
    }
};

}  // namespace

const CyxwizEnvironmentApi* ClassicControlEnvironments() {
    static ClassicControl provider;
    static const PluginEnvironments environments(provider);
    return environments.Api();
}

}  // namespace cyxwiz::plugin
