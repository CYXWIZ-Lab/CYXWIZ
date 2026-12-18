#include "plugin_permission_request.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/plugin_presentation.h"
#include "../plugin/plugin_manager.h"
#include "../plugin/plugin_programs.h"
#include "../plugin/security/permission_store.h"
#include <imgui.h>
#include <algorithm>
#include <string>
#include <vector>

namespace gui {

std::string ProgramsToStart(const cyxwiz::plugin::LoadedPlugin& plugin) {
    std::vector<cyxwiz::PluginProgramFacts> facts;
    for (const auto& program : plugin.programs) facts.push_back({program.name, program.stays_open});
    for (const auto& program : cyxwiz::plugin::PluginPrograms::Instance().OfferedTo(plugin.manifest.id))
        facts.push_back({program.name, program.stays_open, true});
    return cyxwiz::PluginProgramsSentence(facts);
}

void RenderPluginPermissionRequest() {
    using cyxwiz::plugin::security::PermissionStore;
    namespace ui = cyxwiz::ui;
    auto& requests = cyxwiz::plugin::PluginManager::Instance().PermissionRequestQueue();
    auto shown = requests.Shown();
    if (!shown) return;

    // The title names the plugin; the ###id keeps one popup across plugins.
    // Opened again whenever it is not open: another dialog opened at the same
    // level closes it, and an unanswered request must not stay hidden.
    const std::string title = shown->plugin_name + " asks for permission###PluginPermDialog";
    if (!ImGui::IsPopupOpen(title.c_str())) ImGui::OpenPopup(title.c_str());

    ui::DialogOptions options;
    options.size = ImVec2(560.0f, 380.0f);
    options.min_size = ImVec2(460.0f, 300.0f);
    if (!ui::BeginDialog(title.c_str(), options)) return;

    const ui::Tokens& t = ui::CurrentTokens();
    std::string who = shown->plugin_id + "  \xC2\xB7  v" + shown->plugin_version;
    if (!shown->plugin_author.empty()) who += "  \xC2\xB7  " + shown->plugin_author;
    ImGui::TextColored(t.text_dim, "%s", who.c_str());
    ImGui::Spacing();
    ImGui::TextUnformatted("To work fully it wants to:");
    ImGui::Spacing();
    // The programs it would start, by name
    std::string brings;
    if (const auto* plugin = cyxwiz::plugin::PluginManager::Instance().GetLoadedPlugin(shown->plugin_id)) {
        brings = ProgramsToStart(*plugin);
    }
    bool changed = false;
    const float indent = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x;
    for (size_t i = 0; i < shown->permissions.size(); ++i) {
        const auto perm = shown->permissions[i];
        ImGui::PushID(static_cast<int>(static_cast<uint32_t>(perm)));
        ImGui::BeginGroup();
        bool checked = shown->allowed[i];  // std::vector<bool> hands out proxies
        if (ImGui::Checkbox(PermissionStore::PermissionDisplayName(perm), &checked)) {
            shown->allowed[i] = checked;
            changed = true;
        }
        ImGui::Indent(indent);
        ImGui::TextColored(t.text_dim, "%s", PermissionStore::PermissionDescription(perm));
        if (perm == cyxwiz::plugin::PluginPermission::SystemCommands && !brings.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "%s", brings.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::Unindent(indent);
        ImGui::EndGroup();
        ui::Tooltip(PermissionStore::PermissionHelp(perm));
        ImGui::PopID();
    }
    ImGui::Spacing();
    ui::NoticeLine("The plugin starts either way. Without a permission, the parts that need it stay off. "
                   "Your answer is kept; change it later on the plugin's card in Plugin Manager.",
                   t.text_dim);

    const bool any = std::any_of(shown->allowed.begin(), shown->allowed.end(), [](bool b) { return b; });
    const ui::DialogResult result =
        ui::EndDialog("Allow selected", "Start without these", any, "Tick at least one, or choose Start without these");

    if (changed) requests.SetChoices(shown->plugin_id, shown->allowed);
    if (result == ui::DialogResult::Primary) requests.Answer(shown->plugin_id, true);
    if (result == ui::DialogResult::Secondary) requests.Answer(shown->plugin_id, false);
}

}  // namespace gui
