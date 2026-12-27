#include "environment_only_plugin.h"

#include "environment_client.h"
#include "plugin_context.h"
#include "security/safe_execute.h"

#include <spdlog/spdlog.h>

#include <string>
#include <string_view>

namespace cyxwiz::plugin {

namespace {

std::string Utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

// Started once, and closed with its library: the manager destroys it when the
// last batch and the last call from another thread have let go of the library
// (EnvironmentClient holds it), so `close` never meets either of them. A user
// who disables the plugin and enables it again finds it as it was.
class EnvironmentOnlyPlugin final : public IPlugin {
public:
    EnvironmentOnlyPlugin(const PluginManifest& manifest, CyxwizEnvironmentPluginFunction start)
        : manifest_(manifest), start_(start), folder_(Utf8(manifest.plugin_dir)) {}
    ~EnvironmentOnlyPlugin() override {
        if (!api_) return;
        // The table is the plugin's memory: read where a pointer to nowhere is the plugin's failure
        security::SafeExecute(manifest_.id, "close", [this] {
            if (api_->version == CYXWIZ_ENVIRONMENT_API_VERSION && api_->size >= sizeof(CyxwizEnvironmentApi) && api_->close)
                api_->close(api_->self);
        });
    }

    bool OnLoad(PluginContext&) override {
        if (!api_) api_ = start_(&host_);
        return api_ != nullptr;
    }
    bool OnInitialize(PluginContext&) override { return true; }
    void OnShutdown(PluginContext&) override {}
    void OnUnload(PluginContext&) override {}

    const PluginManifest& GetManifest() const override { return manifest_; }
    PluginPermissionFlags GetRequiredPermissions() const override { return manifest_.permissions; }
    PluginState GetState() const override { return api_ ? PluginState::Active : PluginState::Loaded; }

    void* QueryInterface(const char* name) override {
        const bool asked = std::string_view(name) == CYXWIZ_ENVIRONMENT_API_NAME;
        return asked ? const_cast<CyxwizEnvironmentApi*>(api_) : nullptr;
    }

private:
    // Called from the plugin's own frames, which may be C: nothing is thrown through them
    static void Log(void* self, int32_t level, const char* line) noexcept {
        static constexpr spdlog::level::level_enum kLevels[] = {spdlog::level::debug, spdlog::level::info,
                                                                spdlog::level::warn, spdlog::level::err};
        try {
            const auto& id = static_cast<EnvironmentOnlyPlugin*>(self)->manifest_.id;
            std::string said = line ? line : "";
            MakeUtf8(said);
            spdlog::log(kLevels[level < 0 ? 0 : level > 3 ? 3 : level], "[Plugin:{}] {}", id, said);
        } catch (...) {  // no memory for the line, or the log failed: the line is lost
        }
    }
    static const void* Extension(void*, const char*) { return nullptr; }

    PluginManifest manifest_;
    CyxwizEnvironmentPluginFunction start_;
    std::string folder_;
    std::string api_version_ =
        PluginVersion{PLUGIN_API_VERSION_MAJOR, PLUGIN_API_VERSION_MINOR, PLUGIN_API_VERSION_PATCH}.ToString();
    CyxwizEnvironmentHost host_{sizeof(CyxwizEnvironmentHost), this, api_version_.c_str(), folder_.c_str(), &Log,
                                &Extension};
    const CyxwizEnvironmentApi* api_ = nullptr;
};

}  // namespace

IPlugin* CreateEnvironmentOnlyPlugin(const PluginManifest& manifest, CyxwizEnvironmentPluginFunction start) {
    return new EnvironmentOnlyPlugin(manifest, start);
}

void DestroyEnvironmentOnlyPlugin(IPlugin* plugin) { delete plugin; }

}  // namespace cyxwiz::plugin
