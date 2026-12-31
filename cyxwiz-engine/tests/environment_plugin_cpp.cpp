// A plugin that is only environments, in C++ (plugin/environment_plugin.h):
// say which half of the rail a light is on. Its file "lights.txt" says how
// long an episode is, so its folder must be the one the Engine gives it.
// Signals-v0 also asks for the light's colour, a second choice, and tells a
// value network the answer. Dimmer-v0 asks for a side and a brightness.
// Its batches save their copies (IEnvironmentBatchState), as text.
#include "plugin/environment_plugin.h"

#include <bit>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {

using namespace cyxwiz::plugin;

class Lights final : public IEnvironmentBatch, public IEnvironmentBatchState {
public:
    Lights(int count, int steps, int observed, int acted)
        : length_(steps), observed_(observed), acted_(acted), light_(static_cast<size_t>(count)), steps_(light_.size()) {}

    int Count() const override { return static_cast<int>(light_.size()); }
    int ObservationSize() const override { return observed_; }
    int ActionSize() const override { return acted_; }
    bool Reset(uint64_t seed, float* observations) override {
        random_.clear();
        for (size_t i = 0; i < light_.size(); ++i) {
            random_.emplace_back(static_cast<uint32_t>(seed * 1000003 + i));
            steps_[i] = 0;
            Next(i, observations);
        }
        return true;
    }
    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        for (size_t i = 0; i < light_.size(); ++i) {
            const float side = actions[i * static_cast<size_t>(acted_)];
            if (side != 0.0f && side != 1.0f) throw std::invalid_argument("Say 0 (left) or 1 (right).");
            out.rewards[i] = (side == 1.0f) == (light_[i] > 0.0f) ? 1.0f : 0.0f;
            out.terminated[i] = 0;
            out.truncated[i] = ++steps_[i] >= length_;
            Next(i, out.truncated[i] ? out.final_observations : out.observations);
            if (!out.truncated[i]) continue;
            Next(i, out.observations);
            steps_[i] = 0;
        }
        return true;
    }
    std::string LastError() const override { return error_; }
    void Release() override { delete this; }

    // Each copy's light, steps and random engine
    bool SaveState(std::vector<uint8_t>& state) override {
        if (random_.size() != light_.size()) {
            error_ = "The lights were never switched on.";
            return false;
        }
        std::ostringstream text;
        text << light_.size();
        for (size_t i = 0; i < light_.size(); ++i)
            text << ' ' << std::bit_cast<uint32_t>(light_[i]) << ' ' << steps_[i] << ' ' << random_[i];
        const std::string all = text.str();
        state.assign(all.begin(), all.end());
        return true;
    }
    bool RestoreState(const uint8_t* state, size_t size) override {
        std::istringstream text(std::string(reinterpret_cast<const char*>(state), size));
        size_t count = 0;
        text >> count;
        if (!text || count != light_.size()) {
            error_ = "These are not the lights of " + std::to_string(light_.size()) + " copies.";
            return false;
        }
        std::vector<float> light(count);
        std::vector<int> steps(count);
        std::vector<std::mt19937> random(count);
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            text >> bits >> steps[i] >> random[i];
            light[i] = std::bit_cast<float>(bits);
        }
        if (!text) {
            error_ = "The saved lights are damaged.";
            return false;
        }
        light_ = std::move(light);
        steps_ = std::move(steps);
        random_ = std::move(random);
        return true;
    }

private:
    // Moves copy i's light and writes the copy's row: where it is, and the answer
    void Next(size_t i, float* rows) {
        // The engine's numbers are the same everywhere; a distribution's are not
        light_[i] = static_cast<float>(random_[i]() % 2001) / 1000.0f - 1.0f;
        float* row = rows + i * static_cast<size_t>(observed_);
        row[0] = light_[i];
        if (observed_ > 1) row[1] = light_[i] > 0.0f ? 1.0f : 0.0f;
    }
    int length_, observed_, acted_;
    std::vector<float> light_;
    std::vector<int> steps_;
    std::vector<std::mt19937> random_;
    std::string error_;
};

class LightsPlugin final : public IEnvironmentProvider {
public:
    explicit LightsPlugin(EnvironmentHost host) {
        std::ifstream(host.Folder() / "lights.txt") >> steps_;
        if (steps_ < 1) throw std::runtime_error("lights.txt is not in " + host.Folder().string());
        host.LogInfo("lights on");
    }
    std::vector<PluginEnvironmentInfo> GetEnvironments() override {
        PluginEnvironmentInfo info;
        info.id = "Lights-v0";
        info.name = "Lights";
        info.observation = {{"Light", 1}};
        info.actions = {{.name = "Side", .choices = 2, .choice_names = {"left", "right"}}};
        info.max_episode_steps = steps_;
        PluginEnvironmentInfo signals = info, dimmer = info;
        signals.id = "Signals-v0";
        signals.name = "Signals";
        signals.observation.push_back({"Answer", 1, "", false});
        signals.actions.push_back({.name = "Colour", .choices = 3});
        dimmer.id = "Dimmer-v0";
        dimmer.name = "Dimmer";
        dimmer.actions.push_back({.name = "Brightness", .low = 0.0f, .high = 1.0f});
        return {info, signals, dimmer};
    }
    PluginEnvironmentCreateResult CreateEnvironments(const std::string& id, const std::map<std::string, std::string>&,
                                                     int count) override {
        return {new Lights(count, steps_, id == "Signals-v0" ? 2 : 1, id == "Lights-v0" ? 1 : 2), {}};
    }

private:
    int steps_ = 0;
};

}  // namespace

CYXWIZ_ENVIRONMENT_PLUGIN(LightsPlugin)
