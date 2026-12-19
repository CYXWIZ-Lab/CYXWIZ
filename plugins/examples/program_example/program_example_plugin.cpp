// Example plugin that brings a program of its own and starts it (plugin API 1.8).
//
//   1. plugin.json lists the program under "programs" and asks for the SystemCommands permission;
//   2. its file is in the plugin's folder under programs/<id>/ (CMakeLists.txt builds it there);
//   3. PluginContext::GetPrograms() starts it, tells whether it runs, and stops it.
//
// This one is a helper: it ends with the Engine. An editor with its own window sets
// "stays_open": true in plugin.json, so closing the Engine never costs the user unsaved work.
#include "plugin/interfaces/i_panel_provider.h"
#include "plugin/interfaces/i_program_service.h"
#include "plugin/plugin_context.h"
#include "plugin/plugin_types.h"
#include "plugin/plugin_ui.h"

#include <imgui.h>

#include <fstream>
#include <string>
#include <vector>

namespace cyxwiz::plugin::examples {

namespace {
constexpr const char* kPanelId = "com.cyxwiz.examples.program.primes";
constexpr const char* kProgram = "count-primes";  // its id in plugin.json
}  // namespace

class ProgramExamplePlugin : public IPlugin, public IPanelProvider {
public:
    bool OnLoad(PluginContext& ctx) override {
        ctx_ = &ctx;
        state_ = PluginState::Loaded;
        return true;
    }
    bool OnInitialize(PluginContext&) override {
        state_ = PluginState::Active;
        return true;
    }
    void OnShutdown(PluginContext&) override { state_ = PluginState::Loaded; }
    void OnUnload(PluginContext&) override {
        ctx_ = nullptr;
        state_ = PluginState::Unloaded;
    }

    const PluginManifest& GetManifest() const override { return manifest_; }
    PluginPermissionFlags GetRequiredPermissions() const override {
        return PluginPermission::UIModify | PluginPermission::SystemCommands;
    }
    PluginState GetState() const override { return state_; }
    void SetImGuiContext(void* imgui_context) override {
        ImGui::SetCurrentContext(static_cast<ImGuiContext*>(imgui_context));
    }
    void* QueryInterface(const char* name) override {
        if (std::string(name) == "IPanelProvider") return static_cast<IPanelProvider*>(this);
        return nullptr;
    }

    std::vector<PluginPanelInfo> GetPanels() override {
        PluginPanelInfo panel;
        panel.panel_id = kPanelId;
        panel.title = "Prime Counter Example";
        panel.category = "Plugins";
        return {panel};
    }

    void RenderPanel(const std::string& panel_id, bool* visible) override {
        if (panel_id != kPanelId) return;
        if (!ImGui::Begin("Prime Counter Example", visible)) {
            ImGui::End();
            return;
        }
        PluginUi* ui = ctx_ ? ctx_->GetUi() : nullptr;
        if (ui) {
            Draw(*ui, ctx_->GetPrograms());
        } else {  // a host without windows
            ImGui::TextUnformatted("This host has no Engine widgets.");
        }
        ImGui::End();
    }

private:
    void Draw(PluginUi& ui, IProgramService* programs) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Count primes up to");
        ImGui::SameLine();
        ui.NumberField("##limit", &limit_, 2.0, 200000000.0, 0.0, "%.0f", 120.0f);

        // Null until the user allows "Start Programs"; asked every frame, so a changed answer counts at once.
        if (!programs) {
            ui.PrimaryButton("Start", false, "Allow this plugin to start programs in Plugin Manager");
            return;
        }
        const PluginProgramStatus status = programs->Status(kProgram);
        if (status.state == PluginProgramState::Running) {
            if (ui.SecondaryButton("Stop")) programs->Stop(kProgram);
            ImGui::SameLine();
            ui.StatusPill("##state", "Counting", ui.Colors().running);
            return;
        }
        if (ui.PrimaryButton("Start", status.state != PluginProgramState::NotAvailable, status.message.c_str())) {
            error_.clear();
            PluginProgramStart start;
            start.program = kProgram;
            start.arguments = {std::to_string(static_cast<long>(limit_))};
            programs->Start(start, error_);
        }
        if (!error_.empty()) {
            ImGui::TextWrapped("It did not start: %s", error_.c_str());
        } else if (status.state == PluginProgramState::Ended && status.exit_code == 0) {
            // The program wrote its answer in the folder the Engine keeps for it.
            std::string count;
            std::ifstream(programs->DataDir(kProgram) / "result.txt") >> count;
            ImGui::Text("%s primes", count.c_str());
        } else if (status.state == PluginProgramState::Ended) {
            ImGui::TextUnformatted("Stopped before it finished.");
        }
    }

    PluginContext* ctx_ = nullptr;
    PluginManifest manifest_;
    PluginState state_ = PluginState::Unloaded;
    double limit_ = 20000000.0;
    std::string error_;
};

}  // namespace cyxwiz::plugin::examples

CYXWIZ_PLUGIN_ENTRY(cyxwiz::plugin::examples::ProgramExamplePlugin)
