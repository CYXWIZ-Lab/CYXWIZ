#pragma once

#include "../panel.h"
#include "../../core/plugin_presentation.h"
#include "../../plugin/plugin_pack.h"
#include <chrono>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz::plugin {
struct LoadedPlugin;
} // namespace cyxwiz::plugin

namespace cyxwiz {

// Plugin Manager: one card per plugin and per Python node bundle (the same
// look), each with its state in words, where it comes from (a signed add-on
// or a developer plugin), one main action and an Actions menu, its
// permissions and what it adds. An installed add-on the Engine refused has
// its own card first, with Repair. Worded by core/plugin_presentation.
class PluginManagerPanel : public Panel {
public:
    PluginManagerPanel();
    ~PluginManagerPanel() override = default;

    void Render() override;
    const char* GetIcon() const override;

    // Apps > a plugin: shows the window scrolled to that plugin's card.
    void ShowPlugin(const std::string& plugin_id);

    // Opens Preferences > Devices, where Installed packs lists the add-ons.
    void SetOpenInstalledPacksCallback(std::function<void()> callback) {
        open_installed_packs_ = std::move(callback);
    }

private:
    void RenderToolbar();
    void RenderPluginCard(const plugin::LoadedPlugin& plugin, const PluginCardFacts& facts);
    // An installed add-on the Engine did not load: why, and Repair.
    void RenderRefusedCard(const plugin::PackRefusal& refusal);
    // `awaiting_answer`: its permission request is open, so the answers are read-only here.
    void RenderPermissions(const plugin::LoadedPlugin& plugin, bool awaiting_answer);
    void RenderInstallDialog();
    void StartInstall();

    std::function<void()> open_installed_packs_;

    char search_buf_[256] = {};

    // Install dialog: its message stays inside it, under the path
    char install_path_buf_[512] = {};
    bool open_install_ = false;
    bool is_installing_plugin_ = false;
    uint64_t install_task_id_ = 0;
    enum class InstallTone { None, Problem, Partial };
    std::string install_message_;
    InstallTone install_tone_ = InstallTone::None;
    bool close_install_ = false;

    // Deferred actions (applied after iteration to avoid use-after-free)
    std::vector<std::string> deferred_unloads_;
    std::string unload_asked_;            // the card asking "Unload ...?"
    std::set<std::string> open_permissions_;  // cards whose Permissions part is open
    std::set<std::string> open_details_;      // cards whose Details are open, by card key
    std::string scroll_to_;               // ShowPlugin's card, scrolled to once
    std::map<std::string, std::string> repair_problem_;  // refused card key -> why Repair did not start

    // Which plugins load when the Engine starts, read on open and after each change.
    cyxwiz::PluginStartupList startup_list_;
    bool startup_list_read_ = false;
    void ReloadStartupList();

    // What a card reads from outside the plugin list: what a plugin adds (four
    // registries), where it comes from (folders against the installation) and
    // the installation's CyxWiz Installer (a file check). Read at most once a
    // second and again after a change here; a card copies what it uses.
    struct RepairInstaller {
        std::string program;
        std::string runtime_root;
        bool found = false;
    };
    const PluginContribution& ContributionOf(const std::string& plugin_id);
    const PluginTrustView& TrustOf(const plugin::LoadedPlugin& plugin);
    const PluginTrustView& TrustOf(const std::string& card_key, const plugin::PackRefusal& refusal);
    const RepairInstaller& InstallerForRepair();
    void ExpireReadFacts();
    void ForgetReadFacts();
    std::map<std::string, PluginContribution> contributions_;
    std::map<std::string, PluginTrustView> trust_;  // by card key
    std::optional<RepairInstaller> repair_installer_;
    std::chrono::steady_clock::time_point facts_read_at_{};
};

} // namespace cyxwiz
