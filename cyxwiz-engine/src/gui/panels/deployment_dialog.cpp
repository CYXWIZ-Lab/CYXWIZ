// deployment_dialog.cpp - UI dialog for deploying models
#include "deployment_dialog.h"
#include "../icons.h"
#include "../../auth/auth_client.h"
#include "../../core/engine_config.h"
#include "../ui_buttons.h"
#include "../../core/file_dialogs.h"
#include "../../core/project_manager.h"
#include "../ui_tokens.h"
#include <imgui.h>
#include <imgui_stdlib.h>
#include <algorithm>
#include <cctype>
#include <spdlog/spdlog.h>
#include <cstring>

namespace cyxwiz {

namespace {

bool OnThisComputer(const std::string& address) {
    const std::string host = address.substr(0, address.rfind(':'));
    return host == "localhost" || host == "[::1]" || host.rfind("127.", 0) == 0;
}

}  // namespace

DeploymentDialog::DeploymentDialog()
    : Panel("Deployment", true) {
    embedded_server_ = std::make_unique<LocalInferenceServer>();
    deployment_client_ = std::make_shared<network::DeploymentClient>();
    central_server_client_ = std::make_unique<network::GRPCClient>();

    // Load server addresses from config
    auto& config = core::EngineConfig::Instance();
    std::strncpy(server_address_, config.GetDefaultDeploymentAddress().c_str(), sizeof(server_address_) - 1);
    server_address_[sizeof(server_address_) - 1] = '\0';
}

DeploymentDialog::~DeploymentDialog() {
    // What still runs uses the server and the node's client
    if (work_.valid()) work_.wait();
    if (listing_.valid()) listing_.wait();

    // Stop any running embedded server
    if (embedded_server_ && embedded_server_->IsRunning()) {
        embedded_server_->Stop();
    }

    // Disconnect from Central Server
    if (central_server_client_ && central_server_client_->IsConnected()) {
        central_server_client_->Disconnect();
    }
}

void DeploymentDialog::Begin(Doing what, std::function<Show()> work) {
    if (work_.valid()) return;
    error_message_.clear();
    status_message_.clear();
    try {
        work_ = std::async(std::launch::async, std::move(work));
        doing_ = what;
    } catch (const std::exception& error) {
        error_message_ = error.what();
    }
}

void DeploymentDialog::Finish(std::future<Show>& work) {
    if (!work.valid() || work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    try {
        const auto show = work.get();
        show();
    } catch (const std::exception& error) {
        error_message_ = error.what();
    }
}

void DeploymentDialog::Open() {
    is_open_ = true;
    if (!work_.valid()) {
        error_message_.clear();
        status_message_.clear();
    }
    last_refresh_time_ = {};  // ask the node again
}

void DeploymentDialog::OpenEmbedded(const std::string& model_path) {
    mode_ = DeploymentMode::Embedded;
    if (!model_path.empty()) SetModelPath(model_path);
    selection_.Suggest(ProjectManager::Instance().GetProjectRoot(), true);
    Open();
}

void DeploymentDialog::OpenServerNode() {
    mode_ = DeploymentMode::ServerNode;
    selection_.Suggest(ProjectManager::Instance().GetProjectRoot(), true);
    Open();
}

void DeploymentDialog::Close() {
    is_open_ = false;
}

void DeploymentDialog::SetModelPath(const std::string& path) {
    selection_.Select(path);
}

void DeploymentDialog::Render() {
    Finish(listing_);
    Finish(work_);
    if (!work_.valid()) doing_ = Doing::Nothing;
    if (!is_open_) return;

    // Taller window when GGUF options are shown
    ImGui::SetNextWindowSize(
        ImVec2(550.0f, is_gguf_model_ ? 750.0f : 600.0f),
        ImGuiCond_FirstUseEver);

    if (ImGui::Begin(ICON_FA_ROCKET " Deploy Model", &is_open_)) {
        RenderModeSelector();
        ImGui::Separator();
        RenderModelSection();
        ImGui::Separator();

        if (mode_ == DeploymentMode::Embedded) {
            RenderEmbeddedConfig();
        } else {
            RenderServerNodeConfig();
        }

        // GGUF-specific config (shown for both modes when GGUF model detected)
        if (is_gguf_model_) {
            ImGui::Separator();
            RenderGGUFConfig();
        }

        ImGui::Separator();
        RenderDeployButton();
        ImGui::Separator();
        RenderActiveDeployments();
        RenderStatusMessages();
    }
    ImGui::End();
}

void DeploymentDialog::RenderModeSelector() {
    ImGui::Text("%s Deployment Mode", ICON_FA_SLIDERS);
    ImGui::Spacing();

    // Tab-style mode selection
    float tab_width = 200.0f;

    bool is_embedded = (mode_ == DeploymentMode::Embedded);
    bool is_server = (mode_ == DeploymentMode::ServerNode);

    // Embedded tab
    if (is_embedded) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
    }
    if (ImGui::Button(ICON_FA_MICROCHIP " Embedded", ImVec2(tab_width, 0))) {
        mode_ = DeploymentMode::Embedded;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Run inference server directly in the Engine, for the programs on this computer\n(No Server Node daemon required)");
    }
    if (is_embedded) {
        ImGui::PopStyleColor();
    }

    ImGui::SameLine();

    // Server Node tab
    if (is_server) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
    }
    if (ImGui::Button(ICON_FA_SERVER " Server Node", ImVec2(tab_width, 0))) {
        mode_ = DeploymentMode::ServerNode;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Deploy to Server Node daemon\n(Requires daemon running on target address)");
    }
    if (is_server) {
        ImGui::PopStyleColor();
    }

    ImGui::Spacing();
}

void DeploymentDialog::RenderModelSection() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Text("%s Model", ICON_FA_CUBE);
    ImGui::Spacing();

    ImGui::SetNextItemWidth(300);
    if (mode_ == DeploymentMode::Embedded) selection_.Suggest(ProjectManager::Instance().GetProjectRoot());
    if (ImGui::InputText("##ModelPath", &selection_.path)) selection_.Edited();

    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_FILE " File")) {
        std::string path = OpenModelFile();
        if (!path.empty()) {
            SetModelPath(path);
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Select a native single-file .cyxmodel package\n(from File/Deploy/Tools > Export Model)");
    }

    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_FOLDER " Folder")) {
        std::string path = OpenModelFolder();
        if (!path.empty()) {
            SetModelPath(path);
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Select a legacy .cyxmodel directory package\n(or convert from the native single-file package)");
    }

    const auto& details = selection_.Inspect();
    is_gguf_model_ = false;
    if (details.valid && details.folder) {
        ImGui::TextColored(t.success, "%s Directory format", ICON_FA_CHECK);
        ImGui::SameLine();
        ImGui::TextDisabled("(%zu files)", details.files);
    } else if (details.valid) {
        auto ext = PathText(PathFromText(selection_.path).extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        is_gguf_model_ = ext == ".gguf";
        ImGui::TextColored(is_gguf_model_ ? t.info : t.success, "%s",
                           is_gguf_model_ ? ICON_FA_BRAIN " GGUF/LLM Model" : ICON_FA_CHECK " Binary format");
        ImGui::SameLine();
        const double mb = details.bytes / (1024.0 * 1024.0);
        if (is_gguf_model_) ImGui::TextDisabled("(%.2f GB)", mb / 1024.0);
        else ImGui::TextDisabled("(%.2f MB)", mb);
    } else if (!selection_.path.empty()) {
        ImGui::TextColored(t.error, "%s Path not found or unreadable", ICON_FA_TRIANGLE_EXCLAMATION);
    }
    ImGui::Spacing();
}

void DeploymentDialog::RenderEmbeddedConfig() {
    ImGui::Text("%s Embedded Configuration", ICON_FA_GEAR);
    ImGui::Spacing();

    ImGui::SetNextItemWidth(150);
    ImGui::InputInt("Port", &embedded_port_);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Programs on this computer ask the model on this port.\n"
                          "Other computers and websites cannot.");
    }
    if (embedded_port_ < 1024) embedded_port_ = 1024;
    if (embedded_port_ > 65535) embedded_port_ = 65535;
    ImGui::SameLine();
    ImGui::TextDisabled("(1024-65535)");

    ImGui::Spacing();
}

void DeploymentDialog::RenderServerNodeConfig() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Text("%s Server Node", ICON_FA_SERVER);
    ImGui::Spacing();

    const bool connected = deployment_client_->IsConnected();
    ImGui::BeginDisabled(work_.valid());
    ImGui::BeginDisabled(connected);
    ImGui::SetNextItemWidth(300);
    ImGui::InputText("##NodeAddress", server_address_, sizeof(server_address_));
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Where the Server Node takes models. Preferences > Servers sets the usual address.");
    }
    ImGui::SameLine();
    if (connected) {
        if (ui::SecondaryButton(ICON_FA_LINK_SLASH " Disconnect##Node", true, nullptr, ui::ButtonSize::Small)) {
            DisconnectFromServerNode();
        }
    } else if (ui::SecondaryButton(ICON_FA_LINK " Connect##Node", server_address_[0] != '\0',
                                   "Enter the node's address first", ui::ButtonSize::Small)) {
        ConnectToServerNode();
    }
    ImGui::EndDisabled();

    if (connected) {
        ImGui::TextColored(t.success, "%s Connected", ICON_FA_CIRCLE_CHECK);
    } else {
        ImGui::TextColored(t.text_dim, "The node on this computer needs no sign-in.");
    }
    ImGui::Spacing();

    if (ImGui::CollapsingHeader("Find a node through the server")) {
        RenderCentralServer();
    }
    ImGui::Spacing();
}

void DeploymentDialog::RenderCentralServer() {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool is_authenticated = auth::AuthClient::Instance().IsAuthenticated();
    // The server in use (TOFIX168 step 3b), set in Preferences > Servers
    {
        auto& config = core::EngineConfig::Instance();
        const std::string server = config.GetServerAddress();
        ImGui::TextColored(t.text_dim, "Server");
        ImGui::SameLine();
        ImGui::TextUnformatted(server.empty() ? config.GetCentralServerAddress().c_str() : server.c_str());
        ImGui::SameLine();
        if (ui::LinkButton("Change in Preferences##Central") && open_server_preferences_) {
            open_server_preferences_();
        }
    }

    const bool central_connected = central_server_client_ && central_server_client_->IsConnected();
    if (central_connected) {
        if (ui::SecondaryButton(ICON_FA_LINK_SLASH " Disconnect##Central", true, nullptr, ui::ButtonSize::Regular)) {
            DisconnectFromCentralServer();
        }
        ImGui::SameLine();
        ImGui::TextColored(t.success, "%s Connected to the server", ICON_FA_CIRCLE_CHECK);
        ImGui::Spacing();
        RenderNodeDiscoverySection();
    } else if (ui::SecondaryButton(ICON_FA_LINK " Connect##Central", is_authenticated, "Sign in first",
                                   ui::ButtonSize::Regular)) {
        ConnectToCentralServer();
    }
}

void DeploymentDialog::RenderGGUFConfig() {
    ImGui::Text("%s GGUF/LLM Configuration", ICON_FA_BRAIN);
    ImGui::Spacing();

    // GPU Offloading
    ImGui::SetNextItemWidth(200);
    ImGui::SliderInt("GPU Layers##GGUF", &n_gpu_layers_, 0, 100);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Number of layers to offload to GPU\n"
                          "0 = CPU only\n"
                          "Higher = more GPU memory used, faster inference");
    }

    // Context Size with presets
    ImGui::SetNextItemWidth(200);
    const char* ctx_items[] = {"512", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K"};
    static int ctx_sizes[] = {512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072};
    int ctx_idx = 2;  // Default 2048
    for (int i = 0; i < 9; ++i) {
        if (ctx_sizes[i] == context_size_) {
            ctx_idx = i;
            break;
        }
    }
    if (ImGui::Combo("Context Size##GGUF", &ctx_idx, ctx_items, 9)) {
        context_size_ = ctx_sizes[ctx_idx];
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Maximum context window size\n"
                          "Larger = more memory, longer prompts supported");
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Text("Sampling Parameters");
    ImGui::Spacing();

    // Temperature
    ImGui::SetNextItemWidth(200);
    ImGui::SliderFloat("Temperature", &temperature_, 0.0f, 2.0f, "%.2f");
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Controls randomness\n"
                          "0 = deterministic\n"
                          "1 = balanced\n"
                          "2 = very creative");
    }

    // Max Tokens
    ImGui::SetNextItemWidth(200);
    ImGui::SliderInt("Max Tokens", &max_tokens_, 16, 4096);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Maximum number of tokens to generate");
    }

    // Advanced sampling (collapsible)
    if (ImGui::CollapsingHeader("Advanced Sampling")) {
        ImGui::Indent();

        ImGui::SetNextItemWidth(200);
        ImGui::SliderFloat("Top-P", &top_p_, 0.0f, 1.0f, "%.2f");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Nucleus sampling threshold\n"
                              "Lower = more focused\n"
                              "1.0 = disabled");
        }

        ImGui::SetNextItemWidth(200);
        ImGui::SliderInt("Top-K", &top_k_, 1, 100);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Top-K sampling\n"
                              "Lower = more focused");
        }

        ImGui::SetNextItemWidth(200);
        ImGui::SliderFloat("Repeat Penalty", &repeat_penalty_, 1.0f, 2.0f, "%.2f");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Penalize repeated tokens\n"
                              "1.0 = no penalty");
        }

        ImGui::Unindent();
    }

    ImGui::Spacing();

    // Embedding mode toggle
    ImGui::Checkbox("Embedding Mode", &enable_embeddings_);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Run as embedding model (for semantic search)\n"
                          "Requires embedding-capable model like nomic-embed, e5, etc.");
    }

    ImGui::Spacing();
}

void DeploymentDialog::RenderDeployButton() {
    const bool busy = work_.valid();

    // Determine if we can deploy
    bool can_deploy = false;
    const bool model_valid = selection_.Inspect().valid;

    if (mode_ == DeploymentMode::Embedded) {
        bool server_running = embedded_server_ && embedded_server_->IsRunning();
        can_deploy = model_valid && !server_running && !busy;
    } else {
        bool is_connected = deployment_client_ && deployment_client_->IsConnected();
        can_deploy = model_valid && is_connected && !busy;
    }

    // Deploy button
    if (!can_deploy) {
        ImGui::BeginDisabled();
    }

    ImVec2 button_size(200, 40);
    if (ImGui::Button(mode_ == DeploymentMode::Embedded ? ICON_FA_ROCKET " Start Server" : ICON_FA_ROCKET " Deploy", button_size)) {
        if (mode_ == DeploymentMode::Embedded) {
            StartEmbeddedDeployment();
        } else {
            StartServerNodeDeployment();
        }
    }

    if (!can_deploy) {
        ImGui::EndDisabled();
    }

    if (doing_ == Doing::Loading || doing_ == Doing::Deploying) {
        ImGui::SameLine();
        ImGui::Text("%s %s", ICON_FA_SPINNER, doing_ == Doing::Loading ? "Loading..." : "Deploying...");
    }

    ImGui::Spacing();
}

void DeploymentDialog::RenderActiveDeployments() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Text("%s Active Deployments", ICON_FA_SERVER);
    ImGui::Spacing();

    bool has_deployments = false;

    // Embedded server
    const bool embedded_stops = doing_ == Doing::Stopping && stopping_id_.empty();
    if (embedded_stops || (doing_ != Doing::Loading && embedded_server_->IsRunning())) {
        has_deployments = true;

        ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::Mix(t.bg_window, t.running, 0.12f));
        ImGui::BeginChild("EmbeddedDeployment", ImVec2(0, 80), true);

        ImGui::Text("%s %s", ICON_FA_MICROCHIP, embedded_name_.c_str());
        ImGui::SameLine(ImGui::GetWindowWidth() - 80);
        ImGui::BeginDisabled(work_.valid());
        if (ImGui::SmallButton(ICON_FA_STOP " Stop")) {
            StopEmbeddedDeployment();
        }
        ImGui::EndDisabled();

        ImGui::TextColored(embedded_stops ? t.pending : t.running, "%s %s", ICON_FA_CIRCLE,
                           embedded_stops ? "Stopping" : "Running");
        ImGui::SameLine();
        ImGui::TextDisabled("| Port: %d", embedded_server_->GetPort());
        ImGui::SameLine();
        ImGui::TextDisabled("| Requests: %llu", (unsigned long long)embedded_server_->GetRequestCount());

        ImGui::TextDisabled("Endpoint: %s", embedded_endpoint_.c_str());

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    // Server Node deployments
    if (mode_ == DeploymentMode::ServerNode && deployment_client_->IsConnected()) {
        // Throttled refresh - only poll every refresh_interval_seconds_
        auto now = std::chrono::steady_clock::now();
        float elapsed = std::chrono::duration<float>(now - last_refresh_time_).count();

        // Longer after a failure, and each second while a model loads
        const bool one_loads = std::any_of(server_deployments_.begin(), server_deployments_.end(), [](const auto& deploy) {
            return deploy.status == cyxwiz::protocol::DEPLOYMENT_STATUS_LOADING;
        });
        const float interval = last_refresh_failed_ ? refresh_interval_seconds_ * 5.0f : one_loads ? 1.0f : refresh_interval_seconds_;

        if (elapsed >= interval && !listing_.valid()) {
            last_refresh_time_ = now;
            listing_ = std::async(std::launch::async, [this, client = deployment_client_]() -> Show {
                std::vector<network::DeploymentSummary> list;
                std::lock_guard<std::mutex> lock(node_calls_);
                const bool listed = client->ListDeployments(list);
                return [this, client, listed, list = std::move(list)]() {
                    if (client != deployment_client_) return;  // of a node that was left
                    last_refresh_failed_ = !listed;
                    server_deployments_ = list;
                };
            });
        }

        for (const auto& deploy : server_deployments_) {
            has_deployments = true;

            ImGui::PushID(deploy.id.c_str());
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::Mix(t.bg_window, t.info, 0.12f));
            ImGui::BeginChild("ServerDeployment", ImVec2(0, 80), true);

            ImGui::Text("%s %s", ICON_FA_SERVER, deploy.model_name.c_str());

            const bool failed = deploy.status == cyxwiz::protocol::DEPLOYMENT_STATUS_FAILED;
            const bool stops = doing_ == Doing::Stopping && stopping_id_ == deploy.id;
            ImGui::SameLine(ImGui::GetWindowWidth() - 80);
            ImGui::BeginDisabled(work_.valid());
            if (ImGui::SmallButton(failed ? ICON_FA_TRASH " Remove" : ICON_FA_STOP " Stop")) {
                StopServerNodeDeployment(deploy.id);
            }
            ImGui::EndDisabled();

            if (failed) {
                ImGui::TextColored(t.error, "%s Could not be loaded", ICON_FA_CIRCLE);
                ImGui::TextWrapped("%s", deploy.status_message.c_str());
            } else {
                const bool loads = deploy.status == cyxwiz::protocol::DEPLOYMENT_STATUS_LOADING;
                ImGui::TextColored(loads || stops ? t.pending : t.running, "%s %s", ICON_FA_CIRCLE,
                                   stops ? "Stopping" : loads ? "Loading" : "Running");
                ImGui::SameLine();
                ImGui::TextDisabled("| Requests: %llu", (unsigned long long)deploy.request_count);
                ImGui::TextDisabled("Endpoint: %s", deploy.endpoint_url.c_str());
            }

            ImGui::EndChild();
            ImGui::PopStyleColor();
            ImGui::PopID();
        }
    }

    if (!has_deployments) {
        ImGui::TextDisabled("No active deployments.");
    }

    ImGui::Spacing();
}

void DeploymentDialog::RenderStatusMessages() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!status_message_.empty()) {
        ImGui::TextColored(t.success, "%s %s", ICON_FA_CIRCLE_CHECK, status_message_.c_str());
    }

    if (!error_message_.empty()) {
        ImGui::TextColored(t.error, "%s %s", ICON_FA_TRIANGLE_EXCLAMATION, error_message_.c_str());
    }
}

void DeploymentDialog::StartEmbeddedDeployment() {
    spdlog::info("Starting embedded deployment: {} on port {}", selection_.path, embedded_port_);
    Begin(Doing::Loading, [this, path = selection_.path, port = embedded_port_]() -> Show {
        std::string problem;
        if (!embedded_server_->LoadModel(path)) {
            problem = "Failed to load model: " + embedded_server_->GetLastError();
        } else if (!embedded_server_->Start(port)) {
            problem = "Failed to start server: " + embedded_server_->GetLastError();
            embedded_server_->UnloadModel();
        }
        if (!problem.empty()) {
            spdlog::error("{}", problem);
            return [this, problem] { error_message_ = problem; };
        }
        spdlog::info("Server started on port {}", port);
        return [this, port, name = embedded_server_->GetModelName(), endpoint = embedded_server_->GetEndpointUrl()] {
            embedded_name_ = name;
            embedded_endpoint_ = endpoint;
            status_message_ = "Server started on port " + std::to_string(port);
        };
    });
}

void DeploymentDialog::StopEmbeddedDeployment() {
    stopping_id_.clear();
    Begin(Doing::Stopping, [this]() -> Show {
        embedded_server_->Stop();  // the requests that it has are answered first
        embedded_server_->UnloadModel();
        spdlog::info("Embedded server stopped");
        return [this] { status_message_ = "Embedded server stopped"; };
    });
}

void DeploymentDialog::StartServerNodeDeployment() {
    network::DeploymentConfig config;
    config.model_path = selection_.path;
    config.gpu_layers = n_gpu_layers_;
    config.context_size = context_size_;
    Begin(Doing::Deploying, [this, client = deployment_client_, config = std::move(config)]() -> Show {
        std::lock_guard<std::mutex> lock(node_calls_);
        const auto result = client->Deploy(config);
        return [this, result] {
            if (result.success) {
                status_message_ = "The node loads it. Its address: " + result.endpoint_url;
                last_refresh_time_ = {};
            } else {
                error_message_ = "Deployment failed: " + result.error_message;
            }
        };
    });
}

void DeploymentDialog::StopServerNodeDeployment(const std::string& deployment_id) {
    stopping_id_ = deployment_id;
    Begin(Doing::Stopping, [this, client = deployment_client_, deployment_id]() -> Show {
        std::lock_guard<std::mutex> lock(node_calls_);
        const std::string problem = client->StopDeployment(deployment_id) ? "" : client->GetLastError();
        return [this, deployment_id, problem] {
            if (problem.empty()) {
                std::erase_if(server_deployments_, [&](const auto& deploy) { return deploy.id == deployment_id; });
                status_message_ = "The node serves it no more";
                last_refresh_time_ = {};
            } else {
                error_message_ = "Failed to stop: " + problem;
            }
        };
    });
}

void DeploymentDialog::ConnectToServerNode() {
    error_message_.clear();
    status_message_.clear();

    // The node on this computer serves its owner's own programs, without an account
    if (OnThisComputer(server_address_)) {
        deployment_client_->ClearAuthToken();
    } else {
        auto& auth = auth::AuthClient::Instance();
        if (!auth.IsAuthenticated()) {
            error_message_ = "Sign in first to connect to a node on another computer";
            return;
        }
        deployment_client_->SetAuthToken(auth.GetJwtToken());
    }

    if (deployment_client_->Connect(server_address_)) {
        status_message_ = "Connected to Server Node";
        // Reset refresh state for immediate first refresh
        last_refresh_time_ = std::chrono::steady_clock::time_point{};
        last_refresh_failed_ = false;
    } else {
        error_message_ = "Connection failed: " + deployment_client_->GetLastError();
    }
}

void DeploymentDialog::DisconnectFromServerNode() {
    deployment_client_ = std::make_shared<network::DeploymentClient>();
    server_deployments_.clear();
    status_message_ = "Disconnected from Server Node";
}

// ============================================================================
// Central Server / Node Discovery
// ============================================================================

void DeploymentDialog::ConnectToCentralServer() {
    error_message_.clear();
    status_message_.clear();

    auto& auth = auth::AuthClient::Instance();
    if (!auth.IsAuthenticated()) {
        error_message_ = "Please log in first to connect to Central Server";
        return;
    }

    central_server_client_->SetAuthToken(auth.GetJwtToken());

    if (central_server_client_->Connect(core::EngineConfig::Instance().GetCentralServerAddress())) {
        status_message_ = "Connected to Central Server";
        // Immediately refresh node list
        RefreshNodeList();
    } else {
        error_message_ = "Failed to connect: " + central_server_client_->GetLastError();
    }
}

void DeploymentDialog::DisconnectFromCentralServer() {
    central_server_client_->Disconnect();
    discovered_nodes_.clear();
    selected_node_index_ = -1;
    selected_node_id_.clear();
    status_message_ = "Disconnected from Central Server";
}

void DeploymentDialog::OnServerChanged() {
    if (central_server_client_ && central_server_client_->IsConnected()) {
        DisconnectFromCentralServer();
    }
}

void DeploymentDialog::RefreshNodeList() {
    if (!central_server_client_ || !central_server_client_->IsConnected()) {
        return;
    }

    last_node_refresh_time_ = std::chrono::steady_clock::now();

    if (!central_server_client_->ListNodes(discovered_nodes_, true, 50)) {
        spdlog::warn("Failed to refresh node list: {}", central_server_client_->GetLastError());
    }
}

void DeploymentDialog::SearchNodes() {
    if (!central_server_client_ || !central_server_client_->IsConnected()) {
        return;
    }

    // Build search criteria from UI filters
    search_criteria_.required_device = "";
    if (filter_device_type_ == 1) search_criteria_.required_device = "CUDA";
    else if (filter_device_type_ == 2) search_criteria_.required_device = "OpenCL";
    else if (filter_device_type_ == 3) search_criteria_.required_device = "CPU";

    search_criteria_.min_vram = static_cast<int64_t>(filter_min_vram_gb_ * 1024 * 1024 * 1024);
    search_criteria_.max_price_per_hour = filter_max_price_;
    search_criteria_.min_reputation = filter_min_reputation_;
    search_criteria_.require_free_tier = filter_free_tier_only_;
    search_criteria_.preferred_region = filter_region_;
    search_criteria_.sort_by = filter_sort_by_;
    search_criteria_.max_results = 50;

    if (!central_server_client_->FindNodes(search_criteria_, discovered_nodes_)) {
        error_message_ = "Search failed: " + central_server_client_->GetLastError();
    }
}

void DeploymentDialog::RenderNodeDiscoverySection() {
    ImGui::Text("%s Select a Compute Node", ICON_FA_NETWORK_WIRED);
    ImGui::Spacing();

    // Toolbar
    if (ImGui::Button(ICON_FA_ROTATE " Refresh")) {
        RefreshNodeList();
    }
    ImGui::SameLine();

    if (ImGui::Button(show_search_filters_ ? ICON_FA_FILTER " Hide Filters" : ICON_FA_FILTER " Filters")) {
        show_search_filters_ = !show_search_filters_;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("| %zu nodes found", discovered_nodes_.size());

    // Auto-refresh
    auto now = std::chrono::steady_clock::now();
    float elapsed = std::chrono::duration<float>(now - last_node_refresh_time_).count();
    if (elapsed >= node_refresh_interval_seconds_) {
        RefreshNodeList();
    }

    // Search filters
    if (show_search_filters_) {
        RenderNodeSearchFilters();
    }

    ImGui::Spacing();

    // Node table
    RenderNodeTable();

    // Selected node info
    if (selected_node_index_ >= 0 && selected_node_index_ < static_cast<int>(discovered_nodes_.size())) {
        ImGui::Spacing();
        RenderSelectedNodeInfo();
    }
}

void DeploymentDialog::RenderNodeSearchFilters() {
    ImGui::BeginChild("SearchFilters", ImVec2(0, 120), true);

    ImGui::Columns(3, "FilterColumns", false);

    // Column 1: Hardware
    ImGui::Text("Hardware");
    const char* device_items[] = {"Any", "CUDA (NVIDIA)", "OpenCL", "CPU"};
    ImGui::SetNextItemWidth(120);
    ImGui::Combo("Device##Filter", &filter_device_type_, device_items, 4);

    ImGui::SetNextItemWidth(120);
    ImGui::SliderFloat("Min VRAM (GB)", &filter_min_vram_gb_, 0.0f, 48.0f, "%.1f");

    ImGui::NextColumn();

    // Column 2: Pricing
    ImGui::Text("Pricing");
    ImGui::SetNextItemWidth(120);
    ImGui::InputFloat("Max $/hr", &filter_max_price_, 0.01f, 0.1f, "%.2f");
    if (filter_max_price_ < 0) filter_max_price_ = 0;

    ImGui::Checkbox("Free tier only", &filter_free_tier_only_);

    ImGui::NextColumn();

    // Column 3: Trust & Location
    ImGui::Text("Trust & Location");
    ImGui::SetNextItemWidth(120);
    ImGui::SliderFloat("Min Reputation", &filter_min_reputation_, 0.0f, 1.0f, "%.2f");

    ImGui::SetNextItemWidth(120);
    ImGui::InputText("Region", filter_region_, sizeof(filter_region_));

    ImGui::Columns(1);

    ImGui::Spacing();

    // Sort options
    const char* sort_items[] = {"Price (Low to High)", "Performance", "Reputation", "Availability"};
    ImGui::SetNextItemWidth(150);
    ImGui::Combo("Sort By", &filter_sort_by_, sort_items, 4);

    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_MAGNIFYING_GLASS " Search")) {
        SearchNodes();
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_FA_ERASER " Clear")) {
        filter_device_type_ = 0;
        filter_min_vram_gb_ = 0.0f;
        filter_max_price_ = 0.0f;
        filter_min_reputation_ = 0.0f;
        filter_free_tier_only_ = false;
        filter_region_[0] = '\0';
        filter_sort_by_ = 0;
        RefreshNodeList();
    }

    ImGui::EndChild();
}

void DeploymentDialog::RenderNodeTable() {
    const ui::Tokens& t = ui::CurrentTokens();
    // Table with scrolling
    ImGui::BeginChild("NodeTableChild", ImVec2(0, 200), true);

    if (ImGui::BeginTable("NodeTable", 7, ImGuiTableFlags_Borders |
                                           ImGuiTableFlags_RowBg |
                                           ImGuiTableFlags_Resizable |
                                           ImGuiTableFlags_ScrollY)) {
        // Headers
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 30);  // Radio button
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Device", ImGuiTableColumnFlags_WidthFixed, 70);
        ImGui::TableSetupColumn("VRAM", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableSetupColumn("Price/hr", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableSetupColumn("Rep.", ImGuiTableColumnFlags_WidthFixed, 50);
        ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableHeadersRow();

        // Rows
        for (int i = 0; i < static_cast<int>(discovered_nodes_.size()); ++i) {
            const auto& node = discovered_nodes_[i];
            ImGui::PushID(i);

            ImGui::TableNextRow();

            // Radio button for selection
            ImGui::TableNextColumn();
            bool is_selected = (selected_node_index_ == i);
            if (ImGui::RadioButton("##Select", is_selected)) {
                selected_node_index_ = i;
                selected_node_id_ = node.node_id;

                // Set server address for P2P connection using actual endpoint
                if (!node.ip_address.empty()) {
                    snprintf(server_address_, sizeof(server_address_), "%s:%d",
                             node.ip_address.c_str(), node.port);
                } else {
                    // Fallback to node_id if ip_address not available
                    int default_port = core::EngineConfig::Instance().GetDefaultP2PPort();
                    snprintf(server_address_, sizeof(server_address_), "%s:%d", node.node_id.c_str(), default_port);
                    spdlog::warn("Node {} has no IP address, using node_id as fallback", node.name);
                }
            }

            // Name
            ImGui::TableNextColumn();
            ImGui::Text("%s", node.name.c_str());
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("ID: %s\nRegion: %s", node.node_id.c_str(), node.region.c_str());
            }

            // Device
            ImGui::TableNextColumn();
            if (node.device_type == "CUDA") {
                ImGui::TextColored(t.series[1], "%s", node.device_type.c_str());
            } else if (node.device_type == "OpenCL") {
                ImGui::TextColored(t.series[2], "%s", node.device_type.c_str());
            } else {
                ImGui::Text("%s", node.device_type.c_str());
            }

            // VRAM
            ImGui::TableNextColumn();
            if (node.vram_bytes > 0) {
                ImGui::Text("%.1fG", node.vram_bytes / (1024.0 * 1024.0 * 1024.0));
            } else {
                ImGui::TextDisabled("-");
            }

            // Price
            ImGui::TableNextColumn();
            if (node.free_tier_available) {
                ImGui::TextColored(t.success, ICON_FA_GIFT " Free");
            } else if (node.price_per_hour > 0) {
                ImGui::Text("%.4f", node.price_per_hour);
                if (ImGui::IsItemHovered() && node.price_usd_equivalent > 0) {
                    ImGui::SetTooltip("$%.2f USD/hr", node.price_usd_equivalent);
                }
            } else {
                ImGui::TextDisabled("-");
            }

            // Reputation
            ImGui::TableNextColumn();
            if (node.reputation_score >= 0.8) {
                ImGui::TextColored(t.success, "%.0f%%", node.reputation_score * 100);
            } else if (node.reputation_score >= 0.5) {
                ImGui::TextColored(t.warning, "%.0f%%", node.reputation_score * 100);
            } else {
                ImGui::TextColored(t.error, "%.0f%%", node.reputation_score * 100);
            }

            // Status
            ImGui::TableNextColumn();
            if (node.is_online) {
                ImGui::TextColored(t.success, ICON_FA_CIRCLE " Online");
            } else {
                ImGui::TextColored(t.pending, ICON_FA_CIRCLE " Offline");
            }

            ImGui::PopID();
        }

        ImGui::EndTable();
    }

    if (discovered_nodes_.empty()) {
        ImGui::TextDisabled("No nodes available. Try refreshing or adjusting filters.");
    }

    ImGui::EndChild();
}

void DeploymentDialog::RenderSelectedNodeInfo() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (selected_node_index_ < 0 || selected_node_index_ >= static_cast<int>(discovered_nodes_.size())) {
        return;
    }

    const auto& node = discovered_nodes_[selected_node_index_];

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::Mix(t.bg_window, t.accent, 0.10f));
    ImGui::BeginChild("SelectedNodeInfo", ImVec2(0, 80), true);

    ImGui::Text("%s Selected: %s", ICON_FA_CIRCLE_CHECK, node.name.c_str());

    ImGui::Columns(3, "SelectedNodeCols", false);

    // Hardware
    ImGui::Text("%s %s", ICON_FA_MICROCHIP, node.device_type.c_str());
    if (node.vram_bytes > 0) {
        ImGui::SameLine();
        ImGui::TextDisabled("(%.1f GB VRAM)", node.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    ImGui::Text("Compute Score: %.1f", node.compute_score);

    ImGui::NextColumn();

    // Pricing
    ImGui::Text("%s Billing: %s", ICON_FA_DOLLAR_SIGN, node.billing_model.c_str());
    ImGui::Text("Price: %.4f/hr", node.price_per_hour);
    if (node.free_tier_available) {
        ImGui::TextColored(t.success, ICON_FA_GIFT " Free tier available");
    }

    ImGui::NextColumn();

    // Trust
    ImGui::Text("%s Reputation: %.0f%%", ICON_FA_STAR, node.reputation_score * 100);
    ImGui::Text("Jobs Completed: %lld", (long long)node.total_jobs_completed);

    ImGui::Columns(1);

    ImGui::EndChild();
    ImGui::PopStyleColor();
}

std::string DeploymentDialog::OpenModelFile() {
    auto result = FileDialogs::OpenModel();
    return result.value_or("");
}

std::string DeploymentDialog::OpenModelFolder() {
    auto result = FileDialogs::SelectFolder("Select .cyxmodel Directory");
    return result.value_or("");
}

} // namespace cyxwiz
