// A plugin whose C++ class the Engine holds (an IPlugin), as one with panels
// or nodes does, that also has an environment: count to ten. With a file
// "old_way.txt" in its folder it gives its environments as plugins did before
// plugin API 1.9.
#include "plugin/environment_plugin.h"
#include "plugin/plugin_context.h"
#include "plugin/plugin_types.h"

#include <algorithm>
#include <filesystem>
#include <string_view>

namespace {

using namespace cyxwiz::plugin;

class Counters final : public IEnvironmentBatch {
public:
    explicit Counters(int count) : at_(static_cast<size_t>(count)) {}
    int Count() const override { return static_cast<int>(at_.size()); }
    int ObservationSize() const override { return 1; }
    int ActionSize() const override { return 1; }
    bool Reset(uint64_t, float* observations) override {
        std::fill(at_.begin(), at_.end(), 0.0f);
        std::fill_n(observations, at_.size(), 0.0f);
        return true;
    }
    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        for (size_t i = 0; i < at_.size(); ++i) {
            at_[i] += 1.0f;
            out.rewards[i] = actions[i];
            out.terminated[i] = 0;
            out.truncated[i] = at_[i] >= 10.0f;
            if (out.truncated[i]) {
                out.final_observations[i] = at_[i];
                at_[i] = 0.0f;
            }
            out.observations[i] = at_[i];
        }
        return true;
    }
    std::string LastError() const override { return {}; }
    void Release() override { delete this; }

private:
    std::vector<float> at_;
};

class MixedPlugin final : public IPlugin, public IEnvironmentProvider {
public:
    bool OnLoad(PluginContext& context) override {
        old_way_ = std::filesystem::exists(context.GetPluginDir() / "old_way.txt");
        return true;
    }
    bool OnInitialize(PluginContext&) override { return true; }
    void OnShutdown(PluginContext&) override {}
    void OnUnload(PluginContext&) override {}
    const PluginManifest& GetManifest() const override { return manifest_; }
    PluginPermissionFlags GetRequiredPermissions() const override {
        return static_cast<PluginPermissionFlags>(PluginPermission::Training);
    }
    PluginState GetState() const override { return PluginState::Loaded; }
    void* QueryInterface(const char* name) override {
        if (old_way_) return std::string_view(name) == "IEnvironmentProvider" ? static_cast<IEnvironmentProvider*>(this) : nullptr;
        return environments_.QueryInterface(name);
    }

    std::vector<PluginEnvironmentInfo> GetEnvironments() override {
        PluginEnvironmentInfo info;
        info.id = "Counter-v0";
        info.name = "Counter";
        info.observation = {{"Steps", 1}};
        info.actions = {{.name = "Say", .low = 0.0f, .high = 1.0f}};
        info.max_episode_steps = 10;
        return {info};
    }
    PluginEnvironmentCreateResult CreateEnvironments(const std::string&, const std::map<std::string, std::string>&,
                                                     int count) override {
        PluginEnvironmentCreateResult made;
        made.batch = new Counters(count);
        return made;
    }

private:
    PluginManifest manifest_;
    bool old_way_ = false;
    PluginEnvironments environments_{*this};
};

}  // namespace

CYXWIZ_PLUGIN_ENTRY(MixedPlugin)
