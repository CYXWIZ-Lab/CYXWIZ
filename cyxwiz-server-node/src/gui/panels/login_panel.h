// login_panel.h - the sign-in overlay (TOFIX139). A thin renderer: every word
// and state comes from core/sign_in_presentation; this file owns the form
// buffers, the async requests and the ImGui drawing.
#pragma once

#include "auth/auth_manager.h"
#include "core/node_status.h"
#include "core/sign_in_presentation.h"
#include "gui/server_panel.h"
#include "gui/server_probe.h"
#include "gui/texture.h"

#include <chrono>
#include <future>
#include <string>
#include <utility>

namespace cyxwiz::servernode::gui {

class LoginPanel : public ServerPanel {
public:
    LoginPanel();
    void Render() override;
    void Update() override;
    // How the node is doing, as its daemon last said; no title: it did not answer
    const core::NodeStatus& Status() const { return node_status_; }

    // Signed in, or working offline: the dashboard may show.
    bool IsLoggedIn() const;

    // After a sign-in on a machine that lends nothing yet, the card asks the
    // main window to open the Allocation page ("Choose what to lend").
    bool TakeOpenAllocationRequest();

private:
    using Clock = std::chrono::steady_clock;

    // Drawing
    void RenderCard();
    void RenderMessage(const core::SignInMessage& message);
    void RenderProgressCard();
    void RenderServiceDialog();
    void RenderOfflineConfirm();
    core::SignInInputs CurrentInputs() const;
    core::ProgressInputs CurrentProgressInputs() const;

    // Actions
    void StartSignIn();
    void OpenServiceDialog();
    void UseServer(const std::string& address);
    void OpenCreateAccount();
    void ClearMessage();
    void ShowProblem(core::SignInProblem problem, int http_status, const std::string& detail);

    // Polling (Update)
    void PollSessionRestore();
    void PollSignIn();
    void PollHandOver();
    void PollDaemonStatus();
    void PollProgressCard();

    static bool CapsLockOn();

    // Form
    char email_[256] = "";
    char password_[256] = "";
    bool show_password_ = false;
    bool focus_pending_ = true;       // put the cursor in the right field once
    bool email_prefilled_ = false;    // from the remembered email, once the restore finished
    float card_height_ = 460.0f;      // last measured, to centre the card
    Texture logo_;                    // faint CyxWiz logo behind the card (P7)
    bool logo_tried_ = false;

    // Sign-in state
    core::SignInPhase phase_ = core::SignInPhase::Form;
    core::SignInProblem problem_ = core::SignInProblem::None;
    int problem_status_ = 0;
    std::string problem_detail_;
    std::future<auth::AuthResult> login_future_;

    // Session restore (once, off the UI thread)
    bool restore_started_ = false;
    std::future<bool> restore_future_;

    // After sign-in
    bool progress_visible_ = false;
    Clock::time_point progress_since_{};
    Clock::time_point progress_hide_at_{};  // set once the account lists the machine
    bool open_allocation_request_ = false;
    static constexpr int kProgressCardSeconds = 4;

    // The sign-in goes on to the node, off the UI thread: the node may have to
    // leave another account first
    std::future<std::pair<bool, std::string>> hand_over_;  // taken, or the node's refusal
    int sign_ins_offered_ = 0;     // AuthManager::SignIns at the last hand-over
    int sign_ins_given_ = 0;       // and at the last one that the node answered
    std::string token_given_;
    std::string node_refusal_;     // of this sign-in

    // Change the CyxWiz server (TOFIX168 step 3b)
    bool open_service_dialog_ = false;
    char service_buffer_[512] = "";
    ServerProbe service_probe_;

    // Work offline
    bool open_offline_confirm_ = false;
    bool offline_mode_ = false;

    // Daemon status
    Clock::time_point last_status_check_time_{};
    static constexpr int kStatusCheckIntervalMs = 2000;
    bool sign_in_ended_ = false;    // the node's: it ran out, or the service ended it
    bool sign_in_end_shown_ = false;
    bool node_lends_ = false;
    bool machine_known_ = false;   // the account lists this machine
    std::string machine_problem_;  // why it does not yet
    std::string daemon_version_;
    core::NodeStatus node_status_;
};

}  // namespace cyxwiz::servernode::gui
