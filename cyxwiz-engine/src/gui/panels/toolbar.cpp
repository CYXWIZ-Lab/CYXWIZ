#include "toolbar.h"
#include "../theme.h"
#include "../../auth/auth_client.h"
#include "../../core/engine_config.h"
#include "../../core/file_dialogs.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <cyxwiz/cyxwiz.h>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <regex>
#include <sstream>
#include <chrono>
#include <initializer_list>
#include "../dock_style.h"
#include "../../core/compute_path_evidence.h"
#include "../../core/execution_device_context.h"
#include "../../core/execution_device_preferences.h"
#include "../../core/project_manager.h"
#include "../../core/route_qualification_service.h"
#include "../../core/training_manager.h"
#include "../icons.h"

namespace cyxwiz {

ToolbarPanel::ToolbarPanel()
    : Panel("Toolbar", true)
    , route_qualification_service_(
          std::make_shared<RouteQualificationService>())
{

}

ToolbarPanel::~ToolbarPanel() { closing_->store(true); }

void ToolbarPanel::ApplyVerifiedComputePathEvidence() {
    if (!compute_path_evidence_pending_->load()) return;
    // A mark takes effect at once for every reader of the provider registry:
    // wait until no run holds a device
    if (TrainingManager::Instance().IsTrainingActive() || HasActiveExecutionDeviceContext()) return;
    compute_path_evidence_pending_->store(false);
    const auto snapshot = GetRouteQualificationSnapshot();
    if (!snapshot) return;
    auto inventory = Device::GetAvailableDevices();
    const auto applied = ApplyComputePathEvidence(*snapshot, inventory);
    RefreshExecutionRouteResolution(std::move(inventory));
    // Publishing verification already read a live inventory. Rebuild the
    // cards from that resolution even if Preferences closed during Verify.
    reuse_verified_inventory_ = true;
    devices_initialized_ = false;
    if (!applied.entries.empty()) spdlog::info("{}", applied.OutcomeLine());
    if (device_evidence_applied_callback_) device_evidence_applied_callback_();
}

void ToolbarPanel::Render() {
    ApplyVerifiedComputePathEvidence();
    if (!visible_) return;

    // Check for session restore (runs once on first render)
    if (session_restore_pending_) {
        session_restore_pending_ = false;
        auto& auth = auth::AuthClient::Instance();
        if (auth.LoadSavedSession()) {
            is_logged_in_ = true;
            auto user = auth.GetUserInfo();
            logged_in_user_ = user.email.empty() ? user.username : user.email;
            spdlog::info("Restored saved session for: {}", logged_in_user_);
            // Notify application of restored session with JWT token
            if (on_login_success_callback_) {
                on_login_success_callback_(auth.GetJwtToken());
            }
        }
    }

    // Check if async login completed
    if (login_future_.valid()) {
        auto status = login_future_.wait_for(std::chrono::milliseconds(0));
        if (status == std::future_status::ready) {
            auto result = login_future_.get();
            is_logging_in_ = false;

            if (result.success) {
                is_logged_in_ = true;
                login_error_message_.clear();
                auto user = result.user_info;
                logged_in_user_ = user.email.empty() ? user.username : user.email;
                login_success_message_ = "Login successful!";
                spdlog::info("Login successful: {}", logged_in_user_);
                memset(login_password_, 0, sizeof(login_password_));
                // Close login dialog on success
                // Notify application of successful login with JWT token
                show_account_settings_dialog_ = false;
                if (on_login_success_callback_) {
                    auto& auth = auth::AuthClient::Instance();
                    on_login_success_callback_(auth.GetJwtToken());
                }
            } else {
                login_error_message_ = result.error;
                login_success_message_.clear();
                spdlog::error("Login failed: {}", result.error);
            }
        }
    }

    // Main menu bar, drawn from the menu presentation model (TOFIX129).
    RenderMenuBar();

    RenderProjectDialogs();

    HandleAutoSaveTimer();

    RenderEditorDialogs();

    // Render command palette overlay
    RenderCommandPalette();
}
} // namespace cyxwiz
