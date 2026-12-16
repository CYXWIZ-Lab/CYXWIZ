#include "plugin_manager_panel.h"
#include "../icons.h"
#include "../file_browser_launch.h"
#include "../../core/file_dialogs.h"
#include "../../plugin/plugin_manager.h"
#include "../../plugin/plugin_session.h"
#include "../../plugin/security/permission_store.h"
#include "../../core/async_task_manager.h"
#include "../ui_tokens.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../python_bundle_ui.h"
#include "../plugin_permission_request.h"
#include "../../core/installer_catalog_arguments.h"
#include "../../core/user_folders.h"
#include "../../core/window_manager.h"
#include "../../extension/python/python_node_provider.h"
#include "backend_pack_platform.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kInstallTitle = "Install a plugin###InstallPluginDialog";

// Case-insensitive substring search
bool ContainsCI(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return true;
    auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    return it != haystack.end();
}

std::string TrimCopy(std::string value) {
    value.erase(0, value.find_first_not_of(" \t\n\r"));
    if (!value.empty()) value.erase(value.find_last_not_of(" \t\n\r") + 1);
    return value;
}

PluginRunState RunStateOf(plugin::PluginState state) {
    switch (state) {
        case plugin::PluginState::Loaded: return PluginRunState::Loaded;
        case plugin::PluginState::Initialized:
        case plugin::PluginState::Active: return PluginRunState::Running;
        case plugin::PluginState::Failed: return PluginRunState::Failed;
        case plugin::PluginState::Disabled: return PluginRunState::Disabled;
        case plugin::PluginState::Unloaded: return PluginRunState::Unloaded;
    }
    return PluginRunState::Unloaded;
}

ImVec4 ToneColour(PluginTone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case PluginTone::Good: return t.success;
        case PluginTone::Waiting: return t.pending;
        case PluginTone::Problem: return t.caution;
        case PluginTone::Off: return t.text_dim;
    }
    return t.text_dim;
}

ImVec4 TrustColour(PluginTrustTone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case PluginTrustTone::Verified: return t.success;
        case PluginTrustTone::Failed: return t.error;
        case PluginTrustTone::Muted: break;
    }
    return t.text_dim;
}

const char* TrustIcon(PluginTrustTone tone) {
    switch (tone) {
        case PluginTrustTone::Verified: return ICON_FA_SHIELD_HALVED;
        case PluginTrustTone::Failed: return ICON_FA_TRIANGLE_EXCLAMATION;
        case PluginTrustTone::Muted: break;
    }
    return ICON_FA_CODE;
}

// The key of a refused add-on's card: its plugin id may also be a loaded
// developer plugin's (a build of the same plugin installed from a folder).
std::string RefusedKey(const plugin::PackRefusal& refusal) {
    return "refused:" + refusal.plugin_id;
}

// A folder as the card shows it: from the install (runtime\plugins\...) or the
// Engine's folder (plugins\examples\...) when inside one, else in full.
std::string ShownFolder(const std::filesystem::path& folder) {
    std::error_code ec;
    auto absolute = std::filesystem::absolute(folder, ec).lexically_normal();
    std::vector<std::filesystem::path> bases;
    if (const auto runtime = core::InstalledRuntimeRoot(); !runtime.empty())
        bases.push_back(runtime.parent_path());
    bases.push_back(std::filesystem::path(core::WindowManager::GetExecutablePath()).parent_path());
    for (const auto& base : bases) {
        auto relative = absolute.lexically_relative(std::filesystem::absolute(base, ec).lexically_normal());
        if (!relative.empty() && *relative.begin() != "..") return relative.make_preferred().string();
    }
    return absolute.make_preferred().string();
}

std::string ClockTime(std::chrono::system_clock::time_point when) {
    if (when == std::chrono::system_clock::time_point{}) return {};
    const std::time_t time = std::chrono::system_clock::to_time_t(when);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    char text[16];
    std::strftime(text, sizeof(text), "%H:%M", &local);
    return text;
}

PluginTrustFacts TrustFacts(const plugin::LoadedPlugin& p) {
    PluginTrustFacts facts;
    facts.folder = ShownFolder(p.plugin_dir);
    if (p.origin != plugin::LoadedPlugin::Origin::SignedPack) return facts;
    facts.kind = PluginTrustKind::SignedAddOn;
    facts.package_version = p.package_version;
    facts.pack_id = p.pack_id;
    for (const auto& pack : plugin::PluginManager::Instance().GetPackPlugins())
        if (pack.plugin_id == p.manifest.id) facts.companion_base_id = pack.companion_base_id;
    facts.files_checked = p.pack_files_checked;
    facts.bytes_checked = p.pack_bytes_checked;
    facts.check_ms = p.pack_check_ms;
    facts.checked_at = ClockTime(p.pack_checked_at);
    facts.at_start = p.pack_checked_at_start;
    return facts;
}

PluginTrustFacts TrustFacts(const plugin::PackRefusal& refusal) {
    PluginTrustFacts facts;
    facts.kind = PluginTrustKind::RefusedAddOn;
    facts.package_version = refusal.package_version;
    facts.pack_id = refusal.pack_id;
    facts.folder = ShownFolder(refusal.directory);
    facts.reason = refusal.reason;
    facts.detail = refusal.detail;
    facts.files_listed = refusal.files_listed;
    facts.issues = refusal.issues;
    facts.checked_at = ClockTime(refusal.checked_at);
    facts.at_start = refusal.at_start;
    return facts;
}

// A card's first line: the state dot, the name, a muted note, and the state
// in words at the right (on the next line when the window is too narrow).
void RenderCardHeader(const ImVec4& tone, const std::string& name, const std::string& note,
                      const std::string& state_word) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(tone, ICON_FA_CIRCLE);
    ImGui::SameLine();
    ImGui::TextUnformatted(name.c_str());
    if (!note.empty()) {
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "%s", note.c_str());
    }
    ui::SameLineRight(ImGui::CalcTextSize(state_word.c_str()).x);
    ImGui::TextColored(tone, "%s", state_word.c_str());
}

// The trust line under a card's first line: icon and words in the tone, the
// note muted beside them when it fits, else under them (a folder breaks
// anywhere, so a long one is never cut off).
void RenderTrustLine(const PluginTrustView& view) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec4 colour = TrustColour(view.tone);
    ImGui::TextColored(colour, "%s", TrustIcon(view.tone));
    ImGui::SameLine();
    ImGui::TextColored(colour, "%s", view.line.c_str());
    if (view.note.empty()) return;
    const std::string beside = "\xC2\xB7 " + view.note;
    ImGui::SameLine();
    if (ImGui::CalcTextSize(beside.c_str()).x <= ImGui::GetContentRegionAvail().x) {
        ImGui::TextColored(t.text_dim, "%s", beside.c_str());
    } else {
        ImGui::NewLine();
        ui::TextWrapAnywhere(view.note, t.text_dim);
    }
}

// Details: the trust line's key/value pairs, two pairs per line, as on a
// Python node bundle's card. A click on a value copies it.
void RenderTrustDetails(const PluginTrustView& view) {
    std::vector<ui::KeyValue> rows;
    rows.reserve(view.details.size());
    for (const auto& [key, value] : view.details) rows.push_back({key, value});
    ImGui::Spacing();
    ui::KeyValueTable("##trust_details", rows, 2, true);
}

constexpr plugin::PluginPermission kAllPermissions[] = {
    plugin::PluginPermission::FileSystem, plugin::PluginPermission::Network,
    plugin::PluginPermission::SystemCommands, plugin::PluginPermission::Python,
    plugin::PluginPermission::GPU, plugin::PluginPermission::DataRegistry,
    plugin::PluginPermission::Training, plugin::PluginPermission::UIModify,
};

std::vector<PluginPermissionFacts> PermissionFactsOf(const plugin::LoadedPlugin& p,
                                                     std::vector<plugin::PluginPermission>* perms_out = nullptr) {
    using plugin::security::PermissionStore;
    auto& store = PermissionStore::Instance();
    const std::string version = p.manifest.version.ToString();
    std::vector<PluginPermissionFacts> facts;
    for (const auto perm : kAllPermissions) {
        if (!plugin::HasPermission(p.manifest.permissions, perm)) continue;
        PluginPermissionFacts f;
        f.name = PermissionStore::PermissionDisplayName(perm);
        f.description = PermissionStore::PermissionDescription(perm);
        f.help = PermissionStore::PermissionHelp(perm);
        if (perm == plugin::PluginPermission::SystemCommands) {
            if (const std::string starts = ::gui::ProgramsToStart(p); !starts.empty()) f.help += "\n\n" + starts;
        }
        f.needs_answer = PermissionStore::IsDangerousPermission(perm);
        const auto decision = store.GetDecision(p.manifest.id, version, perm);
        f.answer = decision == plugin::security::PermissionDecision::Allowed  ? PermissionAnswer::Allowed
                   : decision == plugin::security::PermissionDecision::Denied ? PermissionAnswer::Denied
                                                                              : PermissionAnswer::NotAsked;
        facts.push_back(f);
        if (perms_out) perms_out->push_back(perm);
    }
    return facts;
}

}  // namespace

PluginManagerPanel::PluginManagerPanel()
    : Panel("Plugin Manager", false) {
}

const char* PluginManagerPanel::GetIcon() const {
    return ICON_FA_PLUG;
}

void PluginManagerPanel::ShowPlugin(const std::string& plugin_id) {
    visible_ = true;
    scroll_to_ = plugin_id;
    search_buf_[0] = '\0';  // a filter must not hide the card asked for
}

// ============================================================================
// What the cards read from outside the plugin list
// ============================================================================

void PluginManagerPanel::ExpireReadFacts() {
    const auto now = std::chrono::steady_clock::now();
    if (now - facts_read_at_ > std::chrono::seconds(1)) {
        ForgetReadFacts();
        facts_read_at_ = now;
    }
}

void PluginManagerPanel::ForgetReadFacts() {
    contributions_.clear();
    trust_.clear();
    repair_installer_.reset();
}

const PluginContribution& PluginManagerPanel::ContributionOf(const std::string& plugin_id) {
    ExpireReadFacts();
    auto it = contributions_.find(plugin_id);
    if (it == contributions_.end()) it = contributions_.emplace(plugin_id, plugin::DescribeContribution(plugin_id)).first;
    return it->second;
}

const PluginTrustView& PluginManagerPanel::TrustOf(const plugin::LoadedPlugin& p) {
    ExpireReadFacts();
    auto it = trust_.find(p.manifest.id);
    if (it == trust_.end()) it = trust_.emplace(p.manifest.id, PluginTrustLine(TrustFacts(p))).first;
    return it->second;
}

const PluginTrustView& PluginManagerPanel::TrustOf(const std::string& card_key, const plugin::PackRefusal& refusal) {
    ExpireReadFacts();
    auto it = trust_.find(card_key);
    if (it == trust_.end()) it = trust_.emplace(card_key, PluginTrustLine(TrustFacts(refusal))).first;
    return it->second;
}

// The CyxWiz Installer beside this Engine, when the Engine runs from an
// installation (started by the bootstrapper or directly).
const PluginManagerPanel::RepairInstaller& PluginManagerPanel::InstallerForRepair() {
    ExpireReadFacts();
    if (!repair_installer_) {
        RepairInstaller installer;
        std::filesystem::path program = core::WindowManager::GetExecutablePath();
        program.replace_filename(std::string(runtime::CurrentInstallerManagerExecutableName()));
        const std::filesystem::path runtime_root = core::InstalledRuntimeRoot();
        std::error_code ec;
        installer.program = program.string();
        installer.runtime_root = runtime_root.string();
        installer.found = !runtime_root.empty() && std::filesystem::is_regular_file(program, ec);
        repair_installer_ = std::move(installer);
    }
    return *repair_installer_;
}

void PluginManagerPanel::Render() {
    if (!visible_) return;

    ImGui::SetNextWindowSize(ImVec2(640, 560), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(GetName(), &visible_)) {
        ImGui::End();
        return;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    auto& mgr = plugin::PluginManager::Instance();
    const auto all_plugins = mgr.GetAllPlugins();
    const auto refusals = mgr.GetPackRefusals();
    if (!startup_list_read_) ReloadStartupList();

    std::vector<const plugin::LoadedPlugin*> plugins;
    std::vector<PluginCardFacts> facts;
    plugins.reserve(all_plugins.size());
    facts.reserve(all_plugins.size());
    size_t verified_add_ons = 0;
    for (const auto* p : all_plugins) {
        if (!p) continue;
        PluginCardFacts f;
        f.id = p->manifest.id;
        f.name = p->manifest.name;
        f.state = RunStateOf(p->state);
        f.error = p->error_message;
        f.awaiting_answer = p->state == plugin::PluginState::Loaded && mgr.IsAwaitingPermission(p->manifest.id);
        if (p->origin == plugin::LoadedPlugin::Origin::SignedPack) ++verified_add_ons;
        plugins.push_back(p);
        facts.push_back(f);
    }

    RenderToolbar();

    // The status line under the list: its lines side by side when they fit,
    // else one under the other, each wrapped, so a narrow window cuts nothing.
    const std::vector<std::string> summary = PluginListSummary(facts, refusals.size(), verified_add_ons);
    const float summary_gap = ImGui::GetStyle().ItemSpacing.x * 4.0f;
    const float summary_room = ImGui::GetContentRegionAvail().x;
    float summary_w = 0.0f;
    for (size_t i = 0; i < summary.size(); ++i)
        summary_w += (i > 0 ? summary_gap : 0.0f) + ImGui::CalcTextSize(summary[i].c_str()).x;
    const bool summary_on_one_line = summary_w <= summary_room;
    float summary_h = ImGui::GetTextLineHeight();
    if (!summary_on_one_line) {
        summary_h = 0.0f;
        for (size_t i = 0; i < summary.size(); ++i)
            summary_h += (i > 0 ? ImGui::GetStyle().ItemSpacing.y : 0.0f) +
                         ImGui::CalcTextSize(summary[i].c_str(), nullptr, false, summary_room).y;
    }
    const float footer_h = summary_h + ImGui::GetTextLineHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;

    if (ImGui::BeginChild("##plugin_list", ImVec2(0, -footer_h), ImGuiChildFlags_None)) {
        const std::string filter(search_buf_);
        ImGui::TextColored(t.text_dim, "Plugins");
        size_t shown = 0;
        // Installed add-ons the Engine refused come first: they need the user.
        for (const auto& refusal : refusals) {
            if (!filter.empty() && !ContainsCI(refusal.title, filter) && !ContainsCI(refusal.plugin_id, filter))
                continue;
            ++shown;
            RenderRefusedCard(refusal);
        }
        for (const size_t i : PluginCardOrder(facts)) {
            const auto* p = plugins[i];
            if (!filter.empty() && !ContainsCI(p->manifest.name, filter) && !ContainsCI(p->manifest.id, filter) &&
                !ContainsCI(p->manifest.author, filter) && !ContainsCI(p->manifest.description, filter))
                continue;
            ++shown;
            RenderPluginCard(*p, facts[i]);
        }
        if (plugins.empty() && refusals.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "No plugins loaded. Install... adds one from its folder; Refresh looks in "
                                           "the plugin folders again.");
            ImGui::PopTextWrapPos();
        } else if (shown == 0) {
            ImGui::TextColored(t.text_dim, "No plugins match '%s'", filter.c_str());
        }
        ImGui::Spacing();
        python_ui::RenderBundleSection(filter);
    }
    ImGui::EndChild();
    if (summary_on_one_line) {
        for (size_t i = 0; i < summary.size(); ++i) {
            if (i > 0) ImGui::SameLine(0.0f, summary_gap);
            ImGui::TextColored(t.text_dim, "%s", summary[i].c_str());
        }
    } else {
        ImGui::PushTextWrapPos(0.0f);
        for (const std::string& line : summary) ImGui::TextColored(t.text_dim, "%s", line.c_str());
        ImGui::PopTextWrapPos();
    }

    // A card's open parts, its Unload question and a Repair problem go when
    // its plugin or refused add-on is no longer listed.
    {
        std::set<std::string> keys;
        for (const auto* p : plugins) keys.insert(p->manifest.id);
        for (const auto& refusal : refusals) keys.insert(RefusedKey(refusal));
        const auto listed = [&keys](const std::string& key) { return keys.count(key) > 0; };
        if (!unload_asked_.empty() && !listed(unload_asked_)) unload_asked_.clear();
        std::erase_if(open_permissions_, [&](const std::string& k) { return !listed(k); });
        std::erase_if(open_details_, [&](const std::string& k) { return !listed(k); });
        std::erase_if(repair_problem_, [&](const auto& entry) { return !listed(entry.first); });
    }

    // Unloads after the list is drawn: the cards hold pointers into it
    for (const auto& id : deferred_unloads_) {
        mgr.UnloadPlugin(id);
        plugin::RecordPluginUnloaded(id);
        spdlog::info("PluginManagerPanel: Unloaded plugin {}", id);
    }
    if (!deferred_unloads_.empty()) {
        ReloadStartupList();
        ForgetReadFacts();
    }
    deferred_unloads_.clear();

    ImGui::End();

    RenderInstallDialog();
}

// ============================================================================
// Toolbar
// ============================================================================

void PluginManagerPanel::RenderToolbar() {
    const char* kRefresh = ICON_FA_ARROWS_ROTATE " Refresh";
    const char* kInstall = ICON_FA_FOLDER_PLUS " Install...";
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float buttons = ui::ButtonWidth(kRefresh, ui::ButtonSize::Small) +
                          ui::ButtonWidth(kInstall, ui::ButtonSize::Small) + gap * 2.0f;
    const float search_w = std::max(120.0f, ImGui::GetContentRegionAvail().x - buttons);
    ui::SearchField("##PluginSearch", search_buf_, sizeof(search_buf_), "Search plugins", search_w);
    ui::Tooltip("Searches the plugins and the Python node bundles: name, id, author, description");
    ImGui::SameLine();
    if (ui::SecondaryButton(kRefresh)) {
        auto& mgr = plugin::PluginManager::Instance();
        mgr.LoadAllFromSearchPaths();
        mgr.InitializeAll();
        plugin::RecordLoadedPlugins(mgr);
        ReloadStartupList();
        ForgetReadFacts();
        if (auto* bundles = python_ui::Provider()) bundles->Rescan();  // Python node bundles too
        spdlog::info("PluginManagerPanel: Refreshed plugin list");
    }
    ui::Tooltip("Looks in the plugin folders again and starts what is not running");
    ImGui::SameLine();
    if (ui::SecondaryButton(kInstall)) {
        open_install_ = true;
        close_install_ = false;  // a success of an install closed earlier must not shut this one
        install_path_buf_[0] = '\0';
        install_message_.clear();
        install_tone_ = InstallTone::None;
    }
}

// ============================================================================
// Plugin card
// ============================================================================

void PluginManagerPanel::RenderPluginCard(const plugin::LoadedPlugin& p, const PluginCardFacts& facts) {
    const ui::Tokens& t = ui::CurrentTokens();
    auto& mgr = plugin::PluginManager::Instance();
    const std::string plugin_id = p.manifest.id;  // copied: an action below may change the plugin
    const PluginCardView view = DescribePluginCard(facts);
    // Copies: the main action below clears the cache these would point into
    const PluginContribution contribution = ContributionOf(plugin_id);
    const PluginTrustView trust = TrustOf(p);
    const bool signed_add_on = p.origin == plugin::LoadedPlugin::Origin::SignedPack;

    ImGui::PushID(plugin_id.c_str());
    if (scroll_to_ == plugin_id) {
        ImGui::SetScrollHereY(0.0f);
        scroll_to_.clear();
    }
    ui::BeginCard(plugin_id.c_str());

    // Header: state dot, name, version and author; the state word at the right
    std::string by = "v" + p.manifest.version.ToString();
    if (!p.manifest.author.empty()) by += " \xC2\xB7 " + p.manifest.author;
    RenderCardHeader(ToneColour(view.tone), p.manifest.name, by, view.state_word);
    // Where it comes from: a signed add-on that was checked, or a developer plugin
    RenderTrustLine(trust);

    ImGui::PushTextWrapPos(0.0f);
    if (!p.manifest.description.empty()) ImGui::TextColored(t.text_dim, "%s", p.manifest.description.c_str());
    if (!view.reason.empty())
        ImGui::TextColored(view.tone == PluginTone::Problem ? t.caution : t.text, "%s", view.reason.c_str());
    const std::string adds = PluginAddsLine(contribution);
    if (!adds.empty()) ImGui::TextColored(t.accent_text, "%s", adds.c_str());
    ImGui::PopTextWrapPos();

    // An installed add-on loads at every start until the user turns it off,
    // also before it is in the startup list.
    bool at_startup = PluginLoadsAtStartup(startup_list_, plugin_id, signed_add_on);
    if (ImGui::Checkbox("Load when the Engine starts", &at_startup)) {
        plugin::SetLoadAtStartup(plugin_id, p.plugin_dir.generic_string(), at_startup);
        ReloadStartupList();
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", PluginStartupNote(at_startup, contribution).c_str());
    ImGui::PopTextWrapPos();

    // The main action for its state, the Permissions and Details links, the
    // Actions menu. Each goes on this line only when it fits (a narrow window
    // wraps the row, it never clips a button).
    bool drew = false;
    if (view.action != PluginAction::None && ui::SecondaryButton(view.action_label.c_str())) {
        switch (view.action) {
            case PluginAction::Disable: mgr.DisablePlugin(plugin_id); break;
            case PluginAction::Start: mgr.InitializePlugin(plugin_id); break;
            case PluginAction::TryAgain:
                mgr.SetPluginState(plugin_id, plugin::PluginState::Loaded);
                mgr.InitializePlugin(plugin_id);
                break;
            case PluginAction::Enable:
                if (mgr.EnablePlugin(plugin_id)) mgr.InitializePlugin(plugin_id);
                break;
            case PluginAction::None: break;
        }
        ForgetReadFacts();
    }
    drew = view.action != PluginAction::None;
    const std::vector<PluginPermissionFacts> perms = PermissionFactsOf(p);
    const bool perms_open = open_permissions_.count(plugin_id) > 0;
    if (!perms.empty()) {
        const std::string link = perms_open ? std::string("Hide permissions") : PluginPermissionsLink(perms);
        if (drew) ui::NextInRow(link.c_str(), ui::ButtonSize::Small, true);
        if (ui::LinkButton(link.c_str())) {
            if (perms_open) open_permissions_.erase(plugin_id);
            else open_permissions_.insert(plugin_id);
        }
        drew = true;
    }
    const bool details_open = open_details_.count(plugin_id) > 0;
    if (!trust.details.empty()) {
        const char* link = details_open ? "Hide" : "Details";
        if (drew) ui::NextInRow(link, ui::ButtonSize::Small, true);
        if (ui::LinkButton(link)) {
            if (details_open) open_details_.erase(plugin_id);
            else open_details_.insert(plugin_id);
        }
        drew = true;
    }
    const char* kActions = "Actions";
    if (drew) ui::SameLineRight(ui::ButtonWidth(kActions, ui::ButtonSize::Small));
    if (ui::SecondaryButton(kActions)) ImGui::OpenPopup("##plugin_actions");
    if (ImGui::BeginPopup("##plugin_actions")) {
        if (ImGui::MenuItem("Open the plugin folder")) LaunchAssetInFileBrowser(p.plugin_dir.string(), true);
        if (ImGui::MenuItem("Copy its id")) ImGui::SetClipboardText(plugin_id.c_str());
        ImGui::PushStyleColor(ImGuiCol_Text, t.error);
        if (ImGui::MenuItem("Unload...")) unload_asked_ = plugin_id;
        ImGui::PopStyleColor();
        ImGui::EndPopup();
    }

    if (unload_asked_ == plugin_id) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(PluginUnloadQuestion(p.manifest.name, contribution).c_str());
        ImGui::PopTextWrapPos();
        if (ui::SecondaryButton("Keep it")) unload_asked_.clear();
        ImGui::SameLine();
        if (ui::DangerButton("Unload")) {
            deferred_unloads_.push_back(plugin_id);
            unload_asked_.clear();
            open_permissions_.erase(plugin_id);
            open_details_.erase(plugin_id);
        }
    }

    if (perms_open && !perms.empty()) RenderPermissions(p, facts.awaiting_answer);
    if (details_open && !trust.details.empty()) RenderTrustDetails(trust);

    ui::EndCard();
    ImGui::PopID();
}

// ============================================================================
// A refused add-on's card
// ============================================================================

void PluginManagerPanel::RenderRefusedCard(const plugin::PackRefusal& refusal) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string key = RefusedKey(refusal);
    // Copies: the caches they come from are read again once a second
    const PluginTrustView trust = TrustOf(key, refusal);
    const RepairInstaller installer = InstallerForRepair();

    ImGui::PushID(key.c_str());
    ui::BeginCard(key.c_str());

    RenderCardHeader(TrustColour(trust.tone), refusal.title, refusal.plugin_id, "Not loaded");
    RenderTrustLine(trust);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(trust.body.c_str());
    ImGui::TextColored(t.caution, "%s", trust.hint.c_str());
    ImGui::PopTextWrapPos();

    // Repair opens the CyxWiz Installer with this add-on ticked for repair,
    // the same action as its card in Installed packs.
    const char* kRepair = "Repair add-on...";
    const char* kInstalledPacks = "Open Installed packs";
    if (ui::PrimaryButton(kRepair, installer.found,
                          "The CyxWiz Installer is part of an installed Engine; it is not in this build",
                          ui::ButtonSize::Small)) {
        std::vector<std::string> args = {"--runtime-root", installer.runtime_root};
        if (!refusal.pack_id.empty()) {
            args.push_back("--select");
            args.push_back(refusal.pack_id);
        }
        // An Engine started with a test or local catalog passes it on
        args = core::WithInstallerCatalog(std::move(args), core::EngineInstallerCatalog());
        if (core::WindowManager::LaunchExecutable(installer.program, args)) {
            repair_problem_.erase(key);
            spdlog::info("Opened the CyxWiz Installer to repair add-on {}", refusal.title);
        } else {
            repair_problem_[key] = "The CyxWiz Installer did not start (" + installer.program +
                                   "). Start it from the Start menu and repair the add-on there.";
            spdlog::warn("The CyxWiz Installer did not start to repair add-on {}: {}", refusal.title,
                         installer.program);
        }
    }
    if (installer.found) ui::Tooltip("Opens the CyxWiz Installer with this add-on selected for repair.");
    ui::NextInRow(kInstalledPacks, ui::ButtonSize::Small);
    if (ui::SecondaryButton(kInstalledPacks, static_cast<bool>(open_installed_packs_))) open_installed_packs_();
    ui::Tooltip("Opens Preferences > Devices, where Installed packs lists the add-ons");
    const bool details_open = open_details_.count(key) > 0;
    if (!trust.details.empty()) {
        const char* link = details_open ? "Hide" : "Details";
        ui::NextInRow(link, ui::ButtonSize::Small, true);
        if (ui::LinkButton(link)) {
            if (details_open) open_details_.erase(key);
            else open_details_.insert(key);
        }
        if (details_open) RenderTrustDetails(trust);
    }
    if (const auto problem = repair_problem_.find(key); problem != repair_problem_.end()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "%s", problem->second.c_str());
        ImGui::PopTextWrapPos();
    }

    ui::EndCard();
    ImGui::PopID();
}

void PluginManagerPanel::RenderPermissions(const plugin::LoadedPlugin& p, bool awaiting_answer) {
    const ui::Tokens& t = ui::CurrentTokens();
    std::vector<plugin::PluginPermission> perms;
    const std::vector<PluginPermissionFacts> facts = PermissionFactsOf(p, &perms);
    std::vector<PluginPermissionRow> rows = PluginPermissionRows(facts);
    // Its request is open: the answer is given there (a switch here would be
    // overwritten by it)
    if (awaiting_answer)
        for (PluginPermissionRow& row : rows) row.can_change = false;
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s",
                       awaiting_answer ? "It is asking for these now: answer in its request."
                                       : "What it asked for when it started, and your answer (kept for this "
                                         "version).");
    ImGui::PopTextWrapPos();
    static const char* const kAnswers[] = {"Allowed", "Denied", "Ask again"};
    // The answer column: the switch when an answer can change, else the widest answer's text
    float answers_w = 0.0f;
    for (const PluginPermissionRow& row : rows)
        answers_w = std::max(answers_w, row.can_change ? ui::SegmentedControlWidth(kAnswers, 3)
                                                       : ImGui::CalcTextSize(row.answer.c_str()).x);
    if (ImGui::BeginTable("##permissions", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("permission", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("answer", ImGuiTableColumnFlags_WidthFixed, answers_w);
        for (size_t i = 0; i < rows.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::BeginGroup();
            ImGui::TextUnformatted(rows[i].name.c_str());
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "%s", rows[i].description.c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndGroup();
            ui::Tooltip(rows[i].help.c_str());
            ImGui::TableNextColumn();
            if (!rows[i].can_change) {
                ImGui::TextColored(t.text_dim, "%s", rows[i].answer.c_str());
            } else {
                int chosen = facts[i].answer == PermissionAnswer::Allowed  ? 0
                             : facts[i].answer == PermissionAnswer::Denied ? 1
                                                                           : 2;
                if (ui::SegmentedControl("##answer", kAnswers, 3, &chosen)) {
                    using plugin::security::PermissionDecision;
                    auto& store = plugin::security::PermissionStore::Instance();
                    store.SetDecision(p.manifest.id, p.manifest.version.ToString(), perms[i],
                                      chosen == 0   ? PermissionDecision::Allowed
                                      : chosen == 1 ? PermissionDecision::Denied
                                                    : PermissionDecision::Undecided);
                    store.Save();
                    spdlog::info("PluginManagerPanel: {} permission '{}' set to {}", p.manifest.id, rows[i].name,
                                 kAnswers[chosen]);
                }
                if (facts[i].answer == PermissionAnswer::NotAsked)
                    ui::Tooltip("Not asked yet: the plugin asks when it next starts");
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (std::any_of(rows.begin(), rows.end(), [](const PluginPermissionRow& r) { return r.can_change; })) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "A change takes effect the next time the plugin starts (Disable, then Enable)%s.",
                           plugin::HasPermission(p.manifest.permissions, plugin::PluginPermission::SystemCommands)
                               ? "; Start Programs counts at once" : "");
        ImGui::PopTextWrapPos();
    }
}

void PluginManagerPanel::ReloadStartupList() {
    startup_list_ = plugin::ReadPluginStartupList();
    startup_list_read_ = true;
}

// ============================================================================
// Install dialog
// ============================================================================

void PluginManagerPanel::StartInstall() {
    if (is_installing_plugin_) return;
    // A refused install is shown in the dialog and written to the log
    const auto problem = [this](std::string message) {
        spdlog::info("Plugin install refused: {}", message);
        install_message_ = std::move(message);
        install_tone_ = InstallTone::Problem;
    };
    const std::string path_str = TrimCopy(install_path_buf_);
    if (path_str.empty()) return problem("Choose the plugin's folder first.");
    const std::filesystem::path dir(path_str);
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return problem("There is no folder " + path_str + ".");
    if (!std::filesystem::is_directory(dir, ec)) return problem(path_str + " is a file. Choose the folder that holds plugin.json.");
    if (!std::filesystem::exists(dir / "plugin.json", ec))
        return problem("No plugin.json in " + path_str + ". Choose the folder that holds plugin.json.");

    plugin::PluginManifest manifest;
    std::string manifest_error;
    if (!plugin::PluginLoader::ParseManifest(dir, manifest, manifest_error))
        return problem("Its plugin.json cannot be read: " + manifest_error);

    // A plugin id loads once. Installing it again would keep the code already
    // in memory and look like a fresh install, so say what to do instead.
    if (const auto* existing = plugin::PluginManager::Instance().GetLoadedPlugin(manifest.id)) {
        if (existing->state == plugin::PluginState::Disabled)
            return problem(manifest.name + " is installed but disabled. Close this and press Enable on its card.");
        if (existing->state == plugin::PluginState::Failed)
            return problem(manifest.name + " is installed but failed to start. Close this and press Try again on its card.");
        return problem(manifest.name + " " + existing->manifest.version.ToString() + " is already loaded from " +
                       existing->plugin_dir.string() +
                       ". To load a new build: Unload it, rebuild, then Install again. If a model still uses its "
                       "nodes, restart the Engine instead of Unload.");
    }

    is_installing_plugin_ = true;
    install_message_ = "Installing " + manifest.name + "... the Engine stays responsive. Cancel stops it before loading starts.";
    install_tone_ = InstallTone::None;
    const std::string task_name = "Installing plugin: " + dir.filename().string();
    install_task_id_ = AsyncTaskManager::Instance().RunAsync(
        task_name,
        [dir, path_str](LambdaTask& task) {
            task.ReportProgress(0.30f, "Loading plugin...");
            if (task.ShouldStop()) return;
            std::string load_error;
            if (!plugin::PluginManager::Instance().LoadPlugin(dir, &load_error)) {
                task.MarkFailed("Failed to load plugin from " + path_str + (load_error.empty() ? "" : ": " + load_error));
                return;
            }
            task.MarkCompleted("Plugin loaded");
        },
        nullptr,
        [this, path_str, plugin_id = manifest.id, name = manifest.name](bool success, const std::string& error) {
            is_installing_plugin_ = false;
            install_task_id_ = 0;
            if (!success) {
                // An install cancelled before it loaded ends without an error message
                install_message_ = error.empty() ? "The install was cancelled." : error;
                install_tone_ = InstallTone::Problem;
                return;
            }
            auto& mgr = plugin::PluginManager::Instance();
            plugin::RecordLoadedPlugins(mgr);
            ReloadStartupList();
            ForgetReadFacts();
            const bool initialized = mgr.InitializePlugin(plugin_id);
            const auto* loaded = mgr.GetLoadedPlugin(plugin_id);
            if (!initialized && mgr.GetPluginState(plugin_id) != plugin::PluginState::Loaded) {
                install_message_ = name + " is installed but could not start.";
                if (loaded && !loaded->error_message.empty()) install_message_ += " " + loaded->error_message;
                install_tone_ = InstallTone::Problem;
                return;
            }
            // Nodes the plugin offered but the Engine refused stay visible
            // here, not only in the Console.
            if (loaded && !loaded->skipped_nodes.empty()) {
                install_message_ = name + " is installed, but " + std::to_string(loaded->skipped_nodes.size()) +
                                   " of its nodes " + (loaded->skipped_nodes.size() == 1 ? "was" : "were") +
                                   " not added:";
                for (const auto& reason : loaded->skipped_nodes) install_message_ += "\n- " + reason;
                install_tone_ = InstallTone::Partial;
                return;
            }
            close_install_ = true;
            spdlog::info("PluginManagerPanel: Plugin ready after selecting {}", path_str);
        });
}

void PluginManagerPanel::RenderInstallDialog() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (open_install_) {
        ImGui::OpenPopup(kInstallTitle);
        open_install_ = false;
    }
    ui::DialogOptions options;
    options.size = ImVec2(600.0f, 300.0f);
    options.min_size = ImVec2(460.0f, 240.0f);
    if (!ui::BeginDialog(kInstallTitle, options)) return;
    if (close_install_) {
        close_install_ = false;
        ImGui::CloseCurrentPopup();
    }

    ImGui::TextUnformatted("The plugin's folder (the one that holds plugin.json)");
    ImGui::BeginDisabled(is_installing_plugin_);
    const char* kBrowse = ICON_FA_FOLDER_OPEN " Browse...";
    ImGui::SetNextItemWidth(-(ui::ButtonWidth(kBrowse, ui::ButtonSize::Small) + ImGui::GetStyle().ItemSpacing.x));
    const bool enter = ImGui::InputTextWithHint("##InstallPath", "D:\\path\\to\\plugin", install_path_buf_,
                                                sizeof(install_path_buf_), ImGuiInputTextFlags_EnterReturnsTrue);
    if (ImGui::IsItemEdited() && install_tone_ != InstallTone::None) {
        install_message_.clear();  // a new path: the old message no longer applies
        install_tone_ = InstallTone::None;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton(kBrowse)) {
        const std::string current = TrimCopy(install_path_buf_);
        if (auto selected = FileDialogs::SelectFolder("Select Plugin Directory", current.empty() ? nullptr : current.c_str())) {
            std::snprintf(install_path_buf_, sizeof(install_path_buf_), "%s", selected->c_str());
            install_message_.clear();
            install_tone_ = InstallTone::None;
        }
    }
    ImGui::EndDisabled();
    if (enter) StartInstall();

    if (!install_message_.empty()) {
        ImGui::Spacing();
        const ImVec4 tone = install_tone_ == InstallTone::Problem   ? t.caution
                            : install_tone_ == InstallTone::Partial ? t.warning
                                                                    : t.running;
        ui::NoticeLine(install_message_, tone);
    }

    const bool installed = install_tone_ == InstallTone::Partial;
    const char* primary = is_installing_plugin_ ? ICON_FA_SPINNER " Installing..." : "Install";
    const char* reason = is_installing_plugin_ ? "Already installing" : installed ? "Installed" : "Choose a folder first";
    const bool can_install = !is_installing_plugin_ && !installed && TrimCopy(install_path_buf_) != "";
    const ui::DialogResult result =
        ui::EndDialog(primary, is_installing_plugin_ ? "Cancel" : "Close", can_install, reason, false, false);
    if (result == ui::DialogResult::Primary) StartInstall();
    if (result == ui::DialogResult::Secondary && is_installing_plugin_ && install_task_id_ != 0)
        AsyncTaskManager::Instance().Cancel(install_task_id_);
}

} // namespace cyxwiz
