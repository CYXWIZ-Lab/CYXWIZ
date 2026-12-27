#include "gui/panels/settings_panel.h"

#include "common/server_address.h"
#include "core/sign_in_presentation.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <google/protobuf/util/message_differencer.h>

#include <chrono>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {

constexpr const char* kSignOutDialog = "Sign this machine out?";
constexpr const char* kRestartDialog = "Restart the node?";

float Room() { return ImGui::GetContentRegionAvail().x; }

bool Same(const pb::GetConfigResponse& a, const pb::GetConfigResponse& b) {
    return google::protobuf::util::MessageDifferencer::Equals(a, b);
}

}  // namespace

bool SettingsPanel::OtherServer() const {
    return edited_.cyxwiz_server() != saved_.cyxwiz_server() || edited_.auth_api_url() != saved_.auth_api_url() ||
           edited_.central_server_address() != saved_.central_server_address();
}

bool SettingsPanel::SignedIn() const {
    return node_.Answers().status.node().state() != pb::NODE_STATE_SIGNED_OUT;
}

void SettingsPanel::AskForSettings() {
    asked_ = true;
    node_.Ask(&ipc::NodeWatch::Methods::GetConfig, pb::GetConfigRequest(), std::chrono::seconds(10),
              [this](const grpc::Status& status, const pb::GetConfigResponse& settings) {
                  asked_ = false;
                  known_ = status.ok();
                  if (known_) saved_ = edited_ = settings;
                  else said_ = ipc::NodeWatch::WhyNot(status), went_wrong_ = true;
              });
}

void SettingsPanel::Render(core::WindowSettings& window) {
    const auto& t = ui::CurrentTokens();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Page, t.text_bright, "Settings");
    if (!node_.Runs()) {
        known_ = false;
        Paragraph(Face::Body, t.text_dim, "The other settings are the node's own. They show while it runs.");
    } else if (meeting_ != node_.Meetings()) {
        meeting_ = node_.Meetings();
        known_ = false;
        said_.clear();
        AskForSettings();
    } else if (!known_ && !asked_ && said_.empty()) {
        AskForSettings();
    }
    Gap(12.0f);
    // What is not saved yet stays in view below, wherever the page is scrolled to
    ImGui::BeginChild("##settings", {0.0f, -foot_});
    if (known_) {
        ImGui::BeginDisabled(saving_);
        General();
        Server();
        Training();
        ImGui::EndDisabled();
        Account();
    } else if (!said_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(said_, t.error);
    }
    Appearance(window);
    ImGui::EndChild();
    const float bottom = ImGui::GetCursorPosY();
    if (known_) Changes();
    foot_ = ImGui::GetCursorPosY() - bottom;
    ImGui::PopStyleVar();
}

void SettingsPanel::General() {
    const auto& t = ui::CurrentTokens();
    Gap(6.0f);
    BeginCard("##general", Room());
    Say(Face::Title, t.text_bright, "This machine");
    Gap(12.0f);
    Say(Face::Body, t.text, "Name");
    Gap(5.0f);
    std::string text = edited_.node_name();
    if (EditLine("##name", &text, Px(320.0f), "How it is listed. Empty: a name of its own")) edited_.set_node_name(text);
    Gap(12.0f);
    Say(Face::Body, t.text, "Region");
    Gap(5.0f);
    text = edited_.region();
    if (EditLine("##region", &text, Px(320.0f), "What others see in the list of nodes. Empty: unknown")) edited_.set_region(text);
    EndCard();
}

void SettingsPanel::Training() {
    const auto& t = ui::CurrentTokens();
    Gap(18.0f);
    BeginCard("##training", Room());
    Say(Face::Title, t.text_bright, "Jobs");
    Gap(12.0f);
    bool takes = edited_.training_enabled();
    if (CheckBox("Take training jobs", &takes)) edited_.set_training_enabled(takes);
    Gap(12.0f);
    Say(Face::Body, t.text, "Jobs at once");
    Gap(5.0f);
    int jobs = edited_.max_concurrent_jobs();
    if (ui::NumberField("##jobs", &jobs, 1, 64, 0, Px(104.0f), "They share what you lend.")) edited_.set_max_concurrent_jobs(jobs);
    Gap(12.0f);
    Say(Face::Body, t.text, "Port of the models this machine serves");
    Gap(5.0f);
    int port = edited_.http_api_port();
    if (ui::NumberField("##port", &port, 1, 65535, 0, Px(104.0f), "Programs ask a deployed model at this port.")) edited_.set_http_api_port(port);
    EndCard();
}

// What was changed here and is not saved, and what waits for a restart
void SettingsPanel::Changes() {
    const auto& t = ui::CurrentTokens();
    const bool changed = !Same(saved_, edited_);
    if (changed && !went_wrong_) said_.clear();
    if (!said_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(said_, went_wrong_ ? t.error : t.success);
    }
    if (!changed && !saving_ && !saved_.restart_required()) return;
    Gap(18.0f);
    BeginCard("##changes", Room());
    const char* const first = changed || saving_ ? (saving_ ? "Saving..." : "Save") : "Restart the node";
    const float save = ui::ButtonWidth(first, ui::ButtonSize::Regular);
    const float back = ui::ButtonWidth("Undo", ui::ButtonSize::Regular), undo = changed ? back + Px(8.0f) : 0.0f;
    WordsBeside(!changed                       ? "Saved. Some of it counts once the node starts again."
                : OtherServer() && SignedIn() ? "Not saved yet. The node signs out of the server it has and starts again; then you sign "
                                                "in at the new one."
                                              : "Not saved yet.",
                save + undo);
    if (changed) {
        if (ui::SecondaryButton("Undo", !saving_, nullptr, ui::ButtonSize::Regular, back)) {
            edited_ = saved_;
            cyxwiz::protocol::SetServerCaFile(saved_.server_ca_file());
            probe_.Forget();
        }
        ImGui::SameLine(0.0f, Px(8.0f));
        if (ui::PrimaryButton(first, !saving_, nullptr, ui::ButtonSize::Regular, save)) Save();
    } else if (ui::PrimaryButton(first, !saving_, nullptr, ui::ButtonSize::Regular, save)) {
        Restart();
    }
    if (Agreed(kRestartDialog, "A job trains here now, and a restart ends it. The person who sent it is told.", "Restart")) {
        node_.Restart();
    }
    EndCard();
}

void SettingsPanel::Restart() {
    if (node_.Answers().status.active_jobs() > 0) ImGui::OpenPopup(kRestartDialog);
    else node_.Restart();
}

void SettingsPanel::Save() {
    saving_ = true;
    said_.clear();
    const bool leaves = OtherServer() && SignedIn();
    node_.ChangeSettings(
        [was = saved_, now = edited_](pb::SetConfigRequest& settings) {
            // What was not changed here stays as it is by now
            if (now.node_name() != was.node_name()) settings.set_node_name(now.node_name());
            if (now.region() != was.region()) settings.set_region(now.region());
            if (now.central_server_address() != was.central_server_address()) {
                settings.set_central_server_address(now.central_server_address());
            }
            if (now.max_concurrent_jobs() != was.max_concurrent_jobs()) settings.set_max_concurrent_jobs(now.max_concurrent_jobs());
            if (now.training_enabled() != was.training_enabled()) settings.set_training_enabled(now.training_enabled());
            if (now.cyxwiz_server() != was.cyxwiz_server()) settings.set_cyxwiz_server(now.cyxwiz_server());
            if (now.server_ca_file() != was.server_ca_file()) settings.set_server_ca_file(now.server_ca_file());
            if (now.auth_api_url() != was.auth_api_url()) settings.set_auth_api_url(now.auth_api_url());
            if (now.http_api_port() != was.http_api_port()) settings.set_http_api_port(now.http_api_port());
        },
        [this, leaves](const std::string& refusal, bool restart) {
            saving_ = false;
            went_wrong_ = !refusal.empty();
            said_ = went_wrong_ ? refusal : restart ? "" : "Saved. The node uses it now.";
            if (went_wrong_) return;
            if (leaves) {
                // A sign-in belongs to the server that gave it, and the node still talks to that one
                node_.SignOut([this] { node_.Restart(); });
            } else {
                known_ = false;  // as the node has them now
                AskForSettings();
            }
        });
}

void SettingsPanel::Account() {
    if (!SignedIn()) return;
    const auto& t = ui::CurrentTokens();
    const auto& status = node_.Answers().status;
    Gap(18.0f);
    BeginCard("##account", Room());
    Say(Face::Title, t.text_bright, "Account");
    Gap(8.0f);
    const std::string website = core::WebsiteOf(status.accounts_address());
    Paragraph(Face::Body, t.text_dim, "This machine is signed in" +
                                          (website.empty() ? std::string() : " at " + core::ServiceHost(status.accounts_address())) +
                                          ". Your name, your password and your devices are on the website.");
    Gap(12.0f);
    if (ui::SecondaryButton("Sign out", true, nullptr, ui::ButtonSize::Regular)) ImGui::OpenPopup(kSignOutDialog);
    if (Agreed(kSignOutDialog,
               "Nobody can reserve it any more, and it leaves the devices of your account. A job that runs goes on to "
               "the end. What you lend stays chosen for the next sign-in.",
               "Sign out")) {
        node_.SignOut();
    }
    EndCard();
}

void SettingsPanel::Appearance(core::WindowSettings& window) {
    Gap(18.0f);
    BeginCard("##appearance", Room());
    static constexpr const char* kLooks[] = {"Dark", "Light"};
    TitleBeside("Appearance", ui::SegmentedControlWidth(kLooks, 2));
    int look = window.light ? 1 : 0;
    if (ui::SegmentedControl("##look", kLooks, 2, &look)) window.light = look == 1;
    EndCard();
}

}  // namespace cyxwiz::servernode::gui
