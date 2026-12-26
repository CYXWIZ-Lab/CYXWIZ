// A plugin that is only environments, in C++ (plugin/environment_plugin.h):
// say which half of the rail a light is on. Its file "lights.txt" says how
// long an episode is, so its folder must be the one the Engine gives it.
#include "plugin/environment_plugin.h"

#include <fstream>
#include <random>
#include <stdexcept>

namespace {

using namespace cyxwiz::plugin;

class Lights final : public IEnvironmentBatch {
public:
    Lights(int count, int steps) : length_(steps), light_(static_cast<size_t>(count)), steps_(light_.size()) {}

    int Count() const override { return static_cast<int>(light_.size()); }
    int ObservationSize() const override { return 1; }
    int ActionSize() const override { return 1; }
    bool Reset(uint64_t seed, float* observations) override {
        random_.clear();
        for (size_t i = 0; i < light_.size(); ++i) {
            random_.emplace_back(static_cast<uint32_t>(seed * 1000003 + i));
            steps_[i] = 0;
            observations[i] = Next(i);
        }
        return true;
    }
    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        for (size_t i = 0; i < light_.size(); ++i) {
            if (actions[i] != 0.0f && actions[i] != 1.0f) throw std::invalid_argument("Say 0 (left) or 1 (right).");
            out.rewards[i] = (actions[i] == 1.0f) == (light_[i] > 0.0f) ? 1.0f : 0.0f;
            out.terminated[i] = 0;
            out.truncated[i] = ++steps_[i] >= length_;
            out.observations[i] = Next(i);
            if (!out.truncated[i]) continue;
            out.final_observations[i] = out.observations[i];
            out.observations[i] = Next(i);
            steps_[i] = 0;
        }
        return true;
    }
    std::string LastError() const override { return {}; }
    void Release() override { delete this; }

private:
    float Next(size_t i) {
        // The engine's numbers are the same everywhere; a distribution's are not
        return light_[i] = static_cast<float>(random_[i]() % 2001) / 1000.0f - 1.0f;
    }
    int length_;
    std::vector<float> light_;
    std::vector<int> steps_;
    std::vector<std::mt19937> random_;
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
        return {info};
    }
    PluginEnvironmentCreateResult CreateEnvironments(const std::string&, const std::map<std::string, std::string>&,
                                                     int count) override {
        return {new Lights(count, steps_), {}};
    }

private:
    int steps_ = 0;
};

}  // namespace

CYXWIZ_ENVIRONMENT_PLUGIN(LightsPlugin)
