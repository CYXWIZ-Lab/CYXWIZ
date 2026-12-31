#include "gui/server_main_window.h"

#include "common/server_address.h"
#include "gui/icons.h"
#include "gui/look.h"
#include "gui/panels/hardware_panel.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <imgui.h>

#include <chrono>
#include <cmath>
#include <ctime>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace ui = cyxwiz::ui;
using core::NodeAction;

ServerMainWindow::ServerMainWindow(ipc::NodeWatch& node, core::WindowSettings& settings)
    : node_(node), settings_(settings), sign_in_(node), allocation_(node), jobs_(node), models_(node), logs_(node), settings_page_(node) {
    if (const auto logo = FindResourceFile("node_mark.png"); !logo.empty()) LoadTexture(logo, logo_);
}

void ServerMainWindow::Update(bool visible, bool focused) {
    using Jobs = ipc::NodeWatch::Jobs;
    ipc::NodeWatch::Needs needs;
    needs.visible = visible;
    needs.focused = focused;
    needs.devices = !card_shown_ && (page_ == Page::Overview || page_ == Page::Devices);
    needs.jobs = card_shown_ ? Jobs::None : page_ == Page::Overview ? Jobs::Last : page_ == Page::Jobs ? Jobs::All : Jobs::None;
    needs.models = !card_shown_ && page_ == Page::Models;
    node_.Update(needs);
    if (meeting_ == node_.Meetings()) return;
    meeting_ = node_.Meetings();
    // The window looks whether the node's server answers, and trusts for that what the node trusts
    node_.Ask(&ipc::NodeWatch::Methods::GetConfig, cyxwiz::daemon::GetConfigRequest(), std::chrono::seconds(10),
              [](const grpc::Status& status, const cyxwiz::daemon::GetConfigResponse& settings) {
                  if (status.ok()) cyxwiz::protocol::SetServerCaFile(settings.server_ca_file());
              });
}

void ServerMainWindow::Draw() {
    const auto node = core::ShowNode(node_.Answers(), std::time(nullptr));
    if (node_.TakeSignedIn()) other_account_ = false;
    if (!node.runs || node.signed_out) other_account_ = false;
    const bool card = node.signed_out || other_account_;
    if (card_shown_ && !card) {
        sign_in_.Leave();
        page_ = Page::Overview;
    }
    card_shown_ = card;

    const ImGuiViewport* screen = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(screen->WorkPos);
    ImGui::SetNextWindowSize(screen->WorkSize);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0f, 0.0f});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    ImGui::Begin("##node", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoBringToFrontOnFocus);
    if (!card) {
        Navigation(node);
        ImGui::SameLine();
    }
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, card ? ImVec2{Px(20.0f), Px(24.0f)} : ImVec2{Px(28.0f), Px(24.0f)});
    if (std::exchange(drawn_, page_) != page_) ImGui::SetNextWindowScroll({0.0f, 0.0f});  // each begins at its top
    ImGui::BeginChild(card ? "##card" : "##page", {0.0f, 0.0f}, ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleVar(3);  // inside, distances and corners are the usual ones again
    if (card) {
        if (sign_in_.Render(logo_, other_account_)) other_account_ = false;
    } else {
        Contents(node);
    }
    ImGui::EndChild();
    ImGui::End();
    ImGui::PopStyleVar(2);
}

void ServerMainWindow::Navigation(const core::NodeWindow& node) {
    struct Item {
        Page page;
        const char* icon;
        const char* label;
        std::string mark;
        ImVec4 colour;
    };
    const auto& t = ui::CurrentTokens();
    const Item items[] = {
        {Page::Overview, ICON_FA_GAUGE, "Overview", "", {}},
        {Page::Devices, ICON_FA_MICROCHIP, "Devices", node.devices_mark, t.warning},
        {Page::Jobs, ICON_FA_LIST_CHECK, "Jobs", node.jobs_mark, t.running},
        {Page::Models, ICON_FA_CUBE, "Models", node.models_mark, t.running},
        {Page::Logs, ICON_FA_FILE_LINES, "Logs", "", {}},
        {Page::Settings, ICON_FA_GEAR, "Settings", "", {}},
    };
    ImGui::PushStyleColor(ImGuiCol_ChildBg, CurrentSurfaces().navigation);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {Px(12.0f), Px(16.0f)});
    ImGui::BeginChild("##navigation", {Px(208.0f), 0.0f}, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    const float inset = Px(10.0f), width = ImGui::GetContentRegionAvail().x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + inset);
    if (logo_.Loaded()) {
        ImGui::Image(logo_.ImGuiId(), {Px(22.0f), Px(22.0f)});
        ImGui::SameLine(0.0f, Px(10.0f));
    }
    Say(Face::Brand, t.text_bright, "CyxWiz Node");
    Gap(14.0f);
    for (const auto& item : items) {
        const bool chosen = page_ == item.page;
        const ImVec2 at = ImGui::GetCursorScreenPos(), size{width, Px(36.0f)};
        if (ImGui::InvisibleButton(item.label, size, ImGuiButtonFlags_EnableNav)) page_ = item.page;
        const bool hovered = ImGui::IsItemHovered();
        if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const ImVec2 next = ImGui::GetCursorScreenPos();
        if (chosen || hovered) {
            const ImVec4 fill = chosen ? t.selection : ui::Mix(CurrentSurfaces().navigation, t.text, 0.06f);
            ImGui::GetWindowDrawList()->AddRectFilled(at, {at.x + size.x, at.y + size.y}, ImGui::GetColorU32(fill), t.rounding_button);
        }
        const float top = at.y + std::floor((size.y - LineOf(Face::Body)) * 0.5f);
        const Face face = chosen ? Face::Strong : Face::Body;
        const ImVec4& ink = chosen ? t.text_bright : t.text_dim;
        ImGui::SetCursorScreenPos({at.x + Px(12.0f), top});
        Say(face, ink, item.icon);
        ImGui::SetCursorScreenPos({at.x + Px(38.0f), top});
        Say(face, ink, item.label);
        if (!item.mark.empty()) {
            ImGui::SetCursorScreenPos({at.x + size.x - Px(12.0f) - WidthOf(Face::Strong, item.mark), top});
            Say(Face::Strong, item.colour, item.mark);
        }
        ImGui::SetCursorScreenPos(next);
        Gap(4.0f);
    }
    // How it is doing, at the foot
    const float foot = LineOf(Face::Body) + Px(3.0f) + LineOf(Face::Small) + inset;
    const float bottom = ImGui::GetWindowHeight() - Px(16.0f) - foot;
    if (bottom > ImGui::GetCursorPosY()) ImGui::SetCursorPosY(bottom);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + inset);
    Mark(ToneColour(node.tone), 9.0f, Face::Body);
    ImGui::SameLine(0.0f, Px(8.0f));
    SayIn(width - inset - Px(17.0f), Face::Strong, t.text_bright, node.brief);
    const std::string& below = node.as_of.empty() ? node.machine : node.as_of;
    if (!below.empty() || node.start) {
        Gap(3.0f);
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + inset + Px(17.0f));
        if (!node.start) {
            SayIn(width - inset - Px(17.0f), Face::Small, t.text_dim, below);
        } else {
            if (Link(Face::Small, node.start->label, node.start->enabled)) Do(node.start->action);
            ui::Tooltip(node.start->hint.c_str());
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void ServerMainWindow::Contents(const core::NodeWindow& node) {
    if (!node.late.empty()) {
        ui::NoticeLine(node.late, ToneColour(core::WindowTone::Caution));
        Gap(6.0f);
    }
    if (page_ == Page::Settings) return settings_page_.Render(settings_);
    // Without a node the other pages have nothing to show; they say what the overview says
    if (page_ == Page::Overview || !node.runs) {
        bool goes_on = !settings_.knows_node_goes_on;
        const auto asked = overview_.Render(node, &goes_on);
        settings_.knows_node_goes_on = !goes_on;
        if (asked.action) Do(*asked.action);
        if (asked.go == OverviewPage::Go::Devices) page_ = Page::Devices;
        if (asked.go == OverviewPage::Go::Jobs) page_ = Page::Jobs;
        return;
    }
    if (page_ == Page::Jobs) return jobs_.Render();
    if (page_ == Page::Models) {
        if (models_.Render()) page_ = Page::Settings;
        return;
    }
    if (page_ == Page::Logs) return logs_.Render();
    allocation_.Render();
    Gap(24.0f);
    RenderHardware(node_.Answers());
}

void ServerMainWindow::Do(NodeAction action) {
    switch (action) {
        case NodeAction::SignIn: other_account_ = true; return;
        case NodeAction::ChooseDevices: page_ = Page::Devices; return;
        case NodeAction::OpenSettings: page_ = Page::Settings; return;
        default: node_.Do(action);
    }
}

}  // namespace cyxwiz::servernode::gui
