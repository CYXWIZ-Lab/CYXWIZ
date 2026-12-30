#include "gui/sign_in_page.h"

#include "common/server_address.h"
#include "core/node_options.h"
#include "core/sign_in_presentation.h"
#include "gui/look.h"
#include "gui/server_address_widgets.h"
#include "gui/ui_buttons.h"
#include "gui/ui_platform.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace ui = cyxwiz::ui;
namespace proto = cyxwiz::protocol;

namespace {

constexpr const char* kServerDialog = "CyxWiz server";

void Copy(char* buffer, size_t size, const std::string& text) {
    const size_t length = std::min(text.size(), size - 1);
    std::memcpy(buffer, text.data(), length);
    buffer[length] = '\0';
}

// Two links, one at each end of the line; an empty one is left out. Which was pressed: 1, 2
int LinksAtBothEnds(const char* first, const char* second) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float room = ImGui::GetContentRegionAvail().x;
    int pressed = *first && Link(Face::Strong, first) ? 1 : 0;
    if (*second) {
        ImGui::SetCursorScreenPos({at.x + room - WidthOf(Face::Strong, second), at.y});
        if (Link(Face::Strong, second)) pressed = 2;
    }
    return pressed;
}

}  // namespace

SignInPage::~SignInPage() { std::fill(std::begin(password_), std::end(password_), '\0'); }

void SignInPage::Leave() {
    std::fill(std::begin(password_), std::end(password_), '\0');
    password_shown_ = false;
    node_.ShowPasswordFields(false);
}

bool SignInPage::Render(const Texture& logo, bool can_go_back) {
    const auto& t = ui::CurrentTokens();
    const auto& answers = node_.Answers();
    const auto card = core::ShowSignIn(answers, node_.SignIn(), email_[0] != '\0' && password_[0] != '\0', std::time(nullptr));
    if (const auto page = node_.TakePageToOpen(); !page.empty()) ui::OpenUrl(page);

    // In the middle, and at the top of a window that is lower than the card
    const ImVec2 room = ImGui::GetContentRegionAvail();
    const float width = std::min(Px(400.0f), room.x);
    ImGuiStorage* kept = ImGui::GetStateStorage();
    const ImGuiID key = ImGui::GetID("card height");
    const float height = kept->GetFloat(key, Px(330.0f));
    ImGui::SetCursorPos({ImGui::GetCursorPosX() + std::floor((room.x - width) * 0.5f),
                         ImGui::GetCursorPosY() + std::max(0.0f, std::floor((room.y - height) * 0.5f))});
    bool back = false;
    BeginCard("##sign_in", width, 0.0f, {28.0f, 28.0f});
    if (logo.Loaded()) {
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + std::floor((LineOf(Face::Page) - Px(26.0f)) * 0.5f));
        ImGui::Image(logo.ImGuiId(), {Px(26.0f), Px(26.0f)});
        ImGui::SameLine(0.0f, Px(10.0f));
    }
    Paragraph(Face::Page, t.text_bright, card.title);
    Gap(12.0f);
    Paragraph(Face::Body, t.text_dim, card.text);
    if (card.notice) {
        Gap(14.0f);
        ui::NoticeLine(card.notice->text, ToneColour(card.notice->tone));
    }
    Gap(14.0f);
    if (card.shows_code) {
        ShowCode(card);
    } else {
        if (card.shows_fields) Fields();
        const float full = ImGui::GetContentRegionAvail().x;
        if (ui::PrimaryButton(card.button.c_str(), card.button_enabled, nullptr, ui::ButtonSize::Regular, full)) SignIn();
        if (!card.other_way.empty()) {
            Gap(14.0f);
            if (Link(Face::Strong, card.other_way, !node_.SignIn().asked)) node_.ShowPasswordFields(!card.shows_fields);
        }
        const std::string website = core::WebsiteOf(answers.status.accounts_address());
        if (core::OpensInBrowser(website) && !can_go_back) {
            Gap(10.0f);
            const int page = LinksAtBothEnds("Create an account", card.shows_fields ? "Forgot password" : "");
            if (page > 0) ui::OpenUrl(website + (page == 1 ? "/register" : "/forgot-password"));
        }
    }
    fields_shown_ = card.shows_fields && !card.shows_code;
    if (can_go_back) {
        Gap(10.0f);
        if (Link(Face::Strong, "Go back")) back = true;
    } else {
        Gap(14.0f);
        Server(card);
    }
    kept->SetFloat(key, EndCard());
    if (std::exchange(dialog_asked_, false)) ImGui::OpenPopup(kServerDialog);
    ServerDialog();
    if (back) Leave();
    return back;
}

void SignInPage::SignIn() {
    if (node_.SignIn().with_password) node_.SignInWithPassword(email_, password_);
    else node_.SignInWithCode();
}

void SignInPage::Fields() {
    const auto& t = ui::CurrentTokens();
    const float full = ImGui::GetContentRegionAvail().x;
    ImGui::BeginDisabled(node_.SignIn().asked);
    Say(Face::Body, t.text, "Email");
    Gap(5.0f);
    if (!fields_shown_) ImGui::SetKeyboardFocusHere();
    ImGui::SetNextItemWidth(full);
    bool entered = ImGui::InputText("##email", email_, sizeof(email_), ImGuiInputTextFlags_EnterReturnsTrue);
    Gap(14.0f);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    Say(Face::Body, t.text, "Password");
    Gap(5.0f);
    ImGui::SetNextItemWidth(full);
    entered |= ImGui::InputText("##password", password_, sizeof(password_),
                                ImGuiInputTextFlags_EnterReturnsTrue |
                                    (password_shown_ ? ImGuiInputTextFlags_None : ImGuiInputTextFlags_Password));
    // Above the field, but after it for the Tab key
    const ImVec2 below = ImGui::GetCursorScreenPos();
    const char* const show = password_shown_ ? "Hide" : "Show";
    ImGui::SetCursorScreenPos({at.x + full - WidthOf(Face::Body, show), at.y});
    if (Link(Face::Body, show)) password_shown_ = !password_shown_;
    ImGui::SetCursorScreenPos(below);
    ImGui::EndDisabled();
    Gap(14.0f);
    if (entered && email_[0] && password_[0]) SignIn();
}

void SignInPage::ShowCode(const core::SignInView& card) {
    const auto& t = ui::CurrentTokens();
    const auto& sign_in = node_.SignIn();
    Paragraph(Face::Body, t.text, card.code_text);
    Gap(12.0f);
    // The code in a field of its own, large enough to be read across the desk
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float full = ImGui::GetContentRegionAvail().x, high = LineOf(Face::Code) + Px(24.0f);
    ImGui::GetWindowDrawList()->AddRectFilled(at, {at.x + full, at.y + high}, ImGui::GetColorU32(ImGuiCol_FrameBg), t.rounding_field);
    ImGui::SetCursorScreenPos({at.x + std::floor((full - WidthOf(Face::Code, sign_in.code)) * 0.5f), at.y + Px(12.0f)});
    Say(Face::Code, t.text_bright, sign_in.code);
    ImGui::SetCursorScreenPos({at.x, at.y + high});
    Gap(12.0f);
    if (!core::OpensInBrowser(sign_in.address)) {
        Say(Face::Body, t.text, sign_in.address);
    } else {
        if (Link(Face::Body, sign_in.address)) ui::OpenUrl(sign_in.address);
        ui::Tooltip("Opens the page again");
    }
    Gap(4.0f);
    Paragraph(Face::Small, t.text_dim, card.code_time);
    Gap(14.0f);
    const bool copied = ImGui::GetTime() - copied_at_ < 2.0;
    const float width = ui::ButtonWidth("Copy the code", ui::ButtonSize::Regular);  // the longer of the two
    if (ui::PrimaryButton(copied ? "Copied" : "Copy the code", true, nullptr, ui::ButtonSize::Regular, width)) {
        ImGui::SetClipboardText(sign_in.code.c_str());
        copied_at_ = ImGui::GetTime();
    }
    ImGui::SameLine(0.0f, Px(8.0f));
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) node_.CancelSignIn();
}

// Which server it signs in at, whether that one answers, and the way to another one
void SignInPage::Server(const core::SignInView& card) {
    const auto& t = ui::CurrentTokens();
    const auto& status = node_.Answers().status;
    if (card.server.empty()) return;
    server_.UpdateSeparate(status.central_server(), status.accounts_address());
    const auto reach = server_.ReachFor(ServerProbe::SeparateKey(status.central_server(), status.accounts_address()));
    const char* const answers = reach.api == proto::ServiceReach::Reachable      ? ", answers"
                                : reach.api == proto::ServiceReach::NotReachable ? ", no answer"
                                                                                 : "";
    const ImVec2 at = ImGui::GetCursorScreenPos();
    // Another server counts from the node's next start, and a restart ends a job
    const std::string decided = core::ServerDecidedBy(core::OptionsOf(status.started().arguments()));
    const bool changeable = decided.empty() && status.node().state() != cyxwiz::daemon::NODE_STATE_TRAINING;
    const float full = ImGui::GetContentRegionAvail().x, link = WidthOf(Face::Small, "Change");
    const ImVec4& tone = reach.api == proto::ServiceReach::NotReachable ? t.caution : t.text_dim;
    // A long name is cut, never whether it answers
    const std::string server = "Server: " + card.server;
    const float most = (changeable ? full - link - Px(10.0f) : full) - WidthOf(Face::Small, answers);
    SayIn(std::min(most, WidthOf(Face::Small, server)), Face::Small, tone, server);
    ImGui::SameLine(0.0f, 0.0f);
    Say(Face::Small, tone, answers);
    if (!decided.empty()) {
        Gap(4.0f);
        Paragraph(Face::Small, t.text_dim, decided);
    }
    if (!changeable) return;
    ImGui::SetCursorScreenPos({at.x + full - link, at.y});
    if (Link(Face::Small, "Change", !node_.SignIn().asked && !changing_)) {
        change_problem_.clear();
        address_[0] = '\0';
        ca_file_.clear();
        dialog_asked_ = true;
        server_known_ = false;
        AskForServer();
    }
}

void SignInPage::AskForServer() {
    changing_ = true;
    node_.Ask(&ipc::NodeWatch::Methods::GetConfig, cyxwiz::daemon::GetConfigRequest(), std::chrono::seconds(10),
              [this](const grpc::Status& status, const cyxwiz::daemon::GetConfigResponse& config) {
                  changing_ = false;
                  server_known_ = status.ok();
                  change_problem_ = ipc::NodeWatch::WhyNot(status);
                  ask_again_ = ImGui::GetTime() + 3.0;
                  if (!server_known_) return;
                  if (address_[0] == '\0') Copy(address_, sizeof(address_), config.cyxwiz_server());
                  ca_file_ = node_ca_file_ = config.server_ca_file();
              });
}

void SignInPage::ServerDialog() {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {Px(8.0f), Px(6.0f)});
    const bool open = ui::BeginDialog(kServerDialog, {{Px(520.0f), Px(550.0f)}, {Px(360.0f), Px(300.0f)}, false});
    if (open) {
        const auto& t = ui::CurrentTokens();
        if (!server_known_ && !changing_ && ImGui::GetTime() >= ask_again_) AskForServer();
        const std::string typed = Trimmed(address_);
        typed_.Update(typed, proto::ResolveServerAddress(typed).error.empty());
        const auto server = core::ShowTypedServer(typed, typed_.ReachFor(typed));
        Paragraph(Face::Body, t.text_dim, "Where this node signs in, and the central server it works for. One address for both.");
        Gap(6.0f);
        Say(Face::Body, t.text, "Address");
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        if (ImGui::InputText("##address", address_, sizeof(address_))) typed_.Edited();
        if (!change_problem_.empty() || !server.problem.empty()) {
            Paragraph(Face::Body, t.warning, change_problem_.empty() ? server.problem : change_problem_);
        }
        for (const auto& example : proto::ServerAddressExamples()) {
            const float left = ImGui::GetCursorScreenPos().x;
            Say(Face::Small, t.text_dim, example.label);
            At(Px(170.0f), left);
            if (Link(Face::Small, example.value)) Copy(address_, sizeof(address_), example.value);
        }
        if (server.view.usable) {
            Gap(6.0f);
            Paragraph(Face::Body, t.text_dim, server.view.kind_line);
            Gap(6.0f);
            RenderServerRows(server.view);
        }
        if (server_known_ && EditServerCa(ca_, typed, ca_file_)) typed_.Forget();
        Gap(6.0f);
        Paragraph(Face::Small, t.text_dim, "The node starts again with it. That takes some seconds.");
        if (std::exchange(dialog_done_, false)) ImGui::CloseCurrentPopup();
        const auto answer = ui::EndDialog("Use this server", "Cancel", server.view.usable && server_known_ && !changing_, nullptr, false, false);
        if (answer == ui::DialogResult::Primary) {
            changing_ = true;
            node_.ChangeSettings([typed, ca = ca_file_](cyxwiz::daemon::SetConfigRequest& settings) {
                                     settings.set_cyxwiz_server(typed);
                                     settings.set_server_ca_file(ca);
                                 },
                                 [this](const ipc::NodeWatch::Saved& saved) {
                                     changing_ = false;
                                     change_problem_ = saved.refusal;
                                     if (saved.refusal.empty() && saved.restart) node_.Restart();
                                     dialog_done_ = saved.refusal.empty();
                                 });
        } else if (answer == ui::DialogResult::Secondary && server_known_) {
            proto::SetServerCaFile(node_ca_file_);
        }
    }
    ImGui::PopStyleVar();
}

}  // namespace cyxwiz::servernode::gui
