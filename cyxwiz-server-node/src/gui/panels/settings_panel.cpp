#include "gui/panels/settings_panel.h"

#include "common/server_address.h"
#include "core/node_options.h"
#include "core/node_questions.h"
#include "core/node_status.h"
#include "core/node_words.h"
#include "core/sign_in_presentation.h"
#include "gui/look.h"
#include "gui/settings_edit.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"
#include "ipc/job_messages.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {

constexpr const char* kSignOutDialog = "Sign this machine out?";
constexpr const char* kRestartDialog = "Restart the node?";
constexpr const char* kServerDialog = "Change the server?";
constexpr const char* kModelsDialog = "Stop serving models?";
constexpr const char* kStopDialog = "Stop the node?";

float Room() { return ImGui::GetContentRegionAvail().x; }

}  // namespace

bool SettingsPanel::OtherServer() const {
    return edited_.cyxwiz_server() != saved_.cyxwiz_server() || edited_.auth_api_url() != saved_.auth_api_url() ||
           edited_.central_server_address() != saved_.central_server_address();
}

void SettingsPanel::AskForSettings() {
    asked_ = true;
    due_ = false;
    node_.Ask(&ipc::NodeWatch::Methods::GetConfig, pb::GetConfigRequest(), std::chrono::seconds(10),
              [this](const grpc::Status& status, const pb::GetConfigResponse& settings) {
                  asked_ = false;
                  if (due_) return;  // it is the answer from before they changed
                  if (!status.ok()) {
                      due_ = true;
                      ask_again_ = ImGui::GetTime() + 3.0;
                      if (known_) return;
                      said_ = ipc::NodeWatch::WhyNot(status);
                      went_wrong_ = true;
                      return;
                  }
                  edited_ = known_ ? WithChanges(settings, saved_, edited_) : settings;
                  saved_ = settings;
                  // A Save whose answer did not come in time can have gone well
                  if (went_wrong_ && Same(saved_, edited_)) {
                      went_wrong_ = false;
                      said_ = known_ ? "Saved." : "";
                  }
                  known_ = true;
              });
}

void SettingsPanel::Render(core::WindowSettings& window) {
    const auto& t = ui::CurrentTokens();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Page, t.text_bright, "Settings");
    const auto node = node_.Answers().node;
    if (node == core::NodeAnswers::Node::Asked || node == core::NodeAnswers::Node::None) {
        known_ = false;
        Paragraph(Face::Body, t.text_dim, "The other settings are the node's own. They show while it runs.");
    } else {
        if (meeting_ != node_.Meetings()) {
            meeting_ = node_.Meetings();
            known_ = went_wrong_ = false;
            said_.clear();
            problem_.clear();
            due_ = true;
            ask_again_ = 0.0;
        }
        if (due_ && !asked_ && ImGui::GetTime() >= ask_again_) AskForSettings();
    }
    Gap(12.0f);
    // What is not saved yet stays in view below, wherever the page is scrolled to
    ImGui::BeginChild("##settings", {0.0f, -foot_});
    if (known_) {
        ImGui::BeginDisabled(saving_ || node_.Answers().restarting || node_.Answers().stopping);
        General();
        Server();
        Training();
        Models();
        ImGui::EndDisabled();
        Account();
    } else if (!said_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(said_, t.error);
    }
    if (node == core::NodeAnswers::Node::Answers || node == core::NodeAnswers::Node::Late) ItsProgram();
    Appearance(window);
    ImGui::EndChild();
    const float bottom = ImGui::GetCursorPosY();
    for (const auto& notice : core::NotDone(node_.Answers())) {
        Gap(12.0f);
        ui::NoticeLine(notice.text, ToneColour(notice.tone));
    }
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
    const ImVec2 size = SwitchSize();
    BeginSetting("Take training jobs", "People with a CyxWiz account can reserve this machine.", size.x, size.y);
    bool on = edited_.training_enabled();
    if (Switch("##takes", &on)) edited_.set_training_enabled(on);
    EndSetting();

    Gap(14.0f);
    const bool sees = edited_.sees_own_use();
    BeginSetting("Offer this machine only while I don't use its graphics card",
                 sees ? "When your own programs keep the card busy for 3 minutes, nobody can reserve it. After 5 quiet minutes it "
                        "is offered again.\nA job that already runs goes on to its end."
                 : edited_.has_offered_while_in_use()
                     ? "This system does not tell the node which programs use the card, so the machine stays offered."
                     : "The node that runs is an older version, which does not know this setting. Restart the node to choose.",
                 size.x, size.y);
    on = sees && !edited_.offered_while_in_use();
    ImGui::BeginDisabled(!sees);
    if (Switch("##own_use", &on) && sees) edited_.set_offered_while_in_use(!on);
    ImGui::EndDisabled();
    EndSetting();

    Gap(14.0f);
    Say(Face::Body, t.text, "Jobs at once");
    Gap(5.0f);
    int jobs = edited_.max_concurrent_jobs();
    if (ui::NumberField("##jobs", &jobs, 1, 64, 0, Px(104.0f), "They share what you lend.")) edited_.set_max_concurrent_jobs(jobs);
    EndCard();
}

void SettingsPanel::Models() {
    const auto& t = ui::CurrentTokens();
    Gap(18.0f);
    BeginCard("##models", Room());
    Say(Face::Title, t.text_bright, "Models");
    Gap(12.0f);
    const ImVec2 size = SwitchSize();
    BeginSetting("Serve models", "Programs on this computer can ask models that you deploy from the Engine.", size.x, size.y);
    bool on = edited_.serve_models();
    if (Switch("##serve", &on)) edited_.set_serve_models(on);
    EndSetting();

    Gap(14.0f);
    const float number = Px(104.0f), unit = WidthOf(Face::Body, "MB");
    BeginSetting("Memory for models, at most", "Part of the memory you lend. The rest stays for jobs, whatever you serve.",
                 number + Px(8.0f) + unit, ImGui::GetFrameHeight());
    const auto usual = static_cast<int>(edited_.usual_memory_for_models_mb());
    int memory = edited_.memory_for_models_mb() > 0 ? static_cast<int>(edited_.memory_for_models_mb()) : usual;
    const std::string hint = "All models together. 0: a quarter of what you lend" +
                             (usual > 0 ? ", now " + core::Grouped(static_cast<std::uint64_t>(usual)) + " MB" : std::string());
    if (ui::NumberField("##memory", &memory, 0, 1024 * 1024, 0, number, hint.c_str())) {
        edited_.set_memory_for_models_mb(memory == usual ? 0 : static_cast<std::uint64_t>(memory));
    }
    ImGui::SameLine(0.0f, Px(8.0f));
    Middle(Face::Body, ImGui::GetFrameHeight());
    Say(Face::Body, t.text_dim, "MB");
    EndSetting();

    Gap(14.0f);
    BeginSetting("Serve them again after a restart", "The node loads them by itself when it comes back.", size.x, size.y);
    on = edited_.serve_models_again();
    if (Switch("##again", &on)) edited_.set_serve_models_again(on);
    EndSetting();

    Gap(14.0f);
    BeginSetting("Port", "Programs ask a model at this port of this computer.", number, ImGui::GetFrameHeight());
    const auto options = core::OptionsOf(node_.Answers().status.started().arguments());
    const std::string decided = core::PortDecidedBy(options);
    int port = decided.empty() ? edited_.http_api_port() : options.http_port;
    ImGui::BeginDisabled(!decided.empty());
    if (ui::NumberField("##port", &port, 1, 65535, 0, number)) edited_.set_http_api_port(port);
    ImGui::EndDisabled();
    EndSetting();
    if (!decided.empty()) {
        Gap(6.0f);
        Paragraph(Face::Small, t.text_dim, decided);
    }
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
    if (!problem_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(problem_, t.warning);
    }
    if (!changed && !saving_ && !saved_.restart_required()) return;
    Gap(18.0f);
    BeginCard("##changes", Room());
    // One that starts again, or does not answer, takes nothing: it is met again first
    const auto& answers = node_.Answers();
    const bool takes = node_.Runs() && !answers.restarting && !answers.stopping && !saving_;
    const char* const first = !changed ? "Restart the node" : saving_ ? "Saving..." : "Save";
    const float save = ui::ButtonWidth(first, ui::ButtonSize::Regular);
    const float back = ui::ButtonWidth("Undo", ui::ButtonSize::Regular), undo = changed ? back + Px(8.0f) : 0.0f;
    WordsBeside(answers.restarting ? "The node starts again. This takes some seconds."
                : changed          ? "Not saved yet."
                : saving_          ? "Saved. The node signs out of the server it had."
                                   : "Saved. Some of it counts once the node starts again.",
                save + undo);
    if (changed) {
        if (ui::SecondaryButton("Undo", !saving_, nullptr, ui::ButtonSize::Regular, back)) {
            edited_ = saved_;
            went_wrong_ = false;
            said_.clear();
            cyxwiz::protocol::SetServerCaFile(saved_.server_ca_file());
            probe_.Forget();
        }
        ImGui::SameLine(0.0f, Px(8.0f));
    }
    // What is lost by it is asked about first
    const auto status = ipc::ReadNodeStatus(answers.status.node());
    const std::string leaving =
        OtherServer() ? core::AskBeforeOtherServer(status, core::ServerName(answers.status.central_server())) : "";
    const std::string unserved =
        saved_.serve_models() && !edited_.serve_models() ? core::AskBeforeServingNothing(answers.status.active_deployments()) : "";
    const std::string ending = core::AskBeforeRestart(status, answers.status.active_jobs() > 0);
    if (ui::PrimaryButton(first, takes, nullptr, ui::ButtonSize::Regular, save)) {
        if (!changed && ending.empty()) node_.Restart();
        else if (!changed) ImGui::OpenPopup(kRestartDialog);
        else if (!leaving.empty()) ImGui::OpenPopup(kServerDialog);
        else if (!unserved.empty()) ImGui::OpenPopup(kModelsDialog);
        else Save();
    }
    if (Agreed(kServerDialog, leaving + (unserved.empty() ? "" : " ") + unserved, "Change the server")) Save();
    if (Agreed(kModelsDialog, unserved.empty() ? "No model answers any more." : unserved, "Stop serving", false)) Save();
    if (Agreed(kRestartDialog, ending.empty() ? "Nobody uses this machine any more." : ending, "Restart")) node_.Restart();
    EndCard();
}

void SettingsPanel::Save() {
    saving_ = true;
    said_.clear();
    const bool leaves = OtherServer() && node_.Answers().status.node().state() != pb::NODE_STATE_SIGNED_OUT;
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
            if (now.serve_models() != was.serve_models()) settings.set_serve_models(now.serve_models());
            if (now.memory_for_models_mb() != was.memory_for_models_mb()) {
                settings.set_memory_for_models_mb(now.memory_for_models_mb());
            }
            if (now.serve_models_again() != was.serve_models_again()) settings.set_serve_models_again(now.serve_models_again());
            if (now.offered_while_in_use() != was.offered_while_in_use()) {
                settings.set_offered_while_in_use(now.offered_while_in_use());
            }
        },
        [this, leaves](const ipc::NodeWatch::Saved& saved) {
            saving_ = false;
            // As the node has them now, also when no answer came in time: they can be in its file
            due_ = true;
            ask_again_ = 0.0;
            problem_ = saved.problem;
            went_wrong_ = !saved.refusal.empty();
            said_ = went_wrong_ ? saved.refusal : saved.restart ? "" : problem_.empty() ? "Saved. The node uses it now." : "Saved.";
            if (went_wrong_) return;
            saved_ = edited_;
            saved_.set_restart_required(saved.restart);
            edited_ = saved_;
            if (!leaves || !saved.restart) return;
            // A sign-in belongs to the server that gave it, and the node still talks to that one
            saving_ = true;
            node_.SignOut([this] {
                saving_ = false;
                node_.Restart();
            });
        });
}

void SettingsPanel::Account() {
    const auto& t = ui::CurrentTokens();
    const auto& status = node_.Answers().status;
    if (status.node().state() == pb::NODE_STATE_SIGNED_OUT) return;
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
    const auto& devices = node_.Answers().devices;
    const bool has_open_devices = devices && std::any_of(devices->devices().begin(), devices->devices().end(), [](const auto& one) {
        return one.choice().not_closed_in();
    });
    if (Agreed(kSignOutDialog, core::AskBeforeSignOut(ipc::ReadNodeStatus(status.node()), has_open_devices), "Sign out")) {
        node_.SignOut();
    }
    EndCard();
}

void SettingsPanel::ItsProgram() {
    const auto& t = ui::CurrentTokens();
    const auto& answers = node_.Answers();
    Gap(18.0f);
    BeginCard("##program", Room());
    Say(Face::Title, t.text_bright, "The node");
    Gap(8.0f);
    Paragraph(Face::Body, t.text_dim, "It works in the background, also while this window is closed.");
    Gap(12.0f);
    if (ui::SecondaryButton(answers.stopping ? "Stopping..." : "Stop the node", !answers.stopping && !answers.restarting && !saving_,
                            nullptr, ui::ButtonSize::Regular)) {
        node_.LookHowItStarts();
        ImGui::OpenPopup(kStopDialog);
    }
    const auto status = ipc::ReadNodeStatus(answers.status.node());
    const auto starts = answers.startable ? std::optional(answers.starts) : std::nullopt;
    if (Agreed(kStopDialog, core::AskBeforeStop(status, starts, answers.status.active_deployments()), "Stop the node", status.state == core::NodeState::Training)) {
        node_.Do(core::NodeAction::StopNode);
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
