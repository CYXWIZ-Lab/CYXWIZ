// deployment_dialog.h - UI dialog for deploying models
#pragma once

#include "../panel.h"
#include "serving_model_selection.h"
#include "../../network/deployment_client.h"
#include "../../network/grpc_client.h"
#include "../../inference/local_inference_server.h"
#include <functional>
#include <string>
#include <functional>
#include <memory>
#include <future>
#include <mutex>
#include <chrono>
#include <vector>

namespace cyxwiz {

/**
 * Deployment mode selection
 */
enum class DeploymentMode {
    Embedded,    // Run inference server in-process (no daemon needed)
    ServerNode   // Deploy to Server Node daemon via gRPC
};

/**
 * DeploymentDialog - UI for deploying trained models
 *
 * Supports two modes:
 * 1. Embedded: Runs HTTP inference server directly in the Engine process
 * 2. Server Node: Deploys to a Server Node daemon via gRPC
 */
class DeploymentDialog : public Panel {
public:
    DeploymentDialog();
    ~DeploymentDialog() override;

    void Render() override;

    // Dialog control
    void Open();
    // Deploy > Model Serving: opens the dialog in Embedded mode, which serves
    // on this machine and needs no account. Keep an explicit choice, otherwise
    // suggest the newest .cyxmodel in the current project's exports folder.
    void OpenEmbedded(const std::string& model_path = {});
    // Deploy > Deploy to Server Node, with the same model
    void OpenServerNode();
    void Close();

    // "Change in Preferences" opens Preferences > Servers (TOFIX168 step 3b)
    void SetOpenServerPreferencesCallback(std::function<void()> callback) {
        open_server_preferences_ = std::move(callback);
    }
    // The server address changed: drop the connection to the old central.
    void OnServerChanged();
    bool IsOpen() const { return is_open_; }

    // Pre-fill model path
    void SetModelPath(const std::string& path);

private:
    // What can take long runs off the UI thread, one thing at a time. Its work returns what the
    // dialog shows of it then, which Render does on the UI thread.
    enum class Doing { Nothing, Loading, Deploying, Stopping };
    using Show = std::function<void()>;
    void Begin(Doing what, std::function<Show()> work);
    void Finish(std::future<Show>& work);

    // Render sections
    void RenderModeSelector();
    void RenderModelSection();
    void RenderEmbeddedConfig();
    void RenderServerNodeConfig();
    void RenderCentralServer();         // Nodes that the server knows
    void RenderNodeDiscoverySection();  // Node search
    void RenderNodeTable();             // Table of available nodes
    void RenderNodeSearchFilters();     // Search/filter controls
    void RenderSelectedNodeInfo();      // Details of selected node
    void RenderGGUFConfig();            // GGUF/LLM-specific options
    void RenderDeployButton();
    void RenderActiveDeployments();
    void RenderStatusMessages();

    // Actions
    void StartEmbeddedDeployment();
    void StopEmbeddedDeployment();
    void StartServerNodeDeployment();
    void StopServerNodeDeployment(const std::string& deployment_id);
    void ConnectToServerNode();
    void DisconnectFromServerNode();

    // Central Server actions (for node discovery)
    void ConnectToCentralServer();
    void DisconnectFromCentralServer();
    void RefreshNodeList();
    void SearchNodes();

    // File dialog helpers
    std::string OpenModelFile();    // For binary .cyxmodel files
    std::string OpenModelFolder();  // For directory .cyxmodel folders

private:
    // Dialog state
    bool is_open_ = false;
    DeploymentMode mode_ = DeploymentMode::Embedded;

    // Model settings
    ServingModelSelection selection_;

    // Embedded mode config
    int embedded_port_ = 8080;

    // Server Node mode config
    char server_address_[256] = "localhost:50056";

    // GGUF/LLM mode config (shown when .gguf model detected)
    bool is_gguf_model_ = false;           // Auto-detected from file extension
    int n_gpu_layers_ = 0;                 // GPU offloading (0 = CPU only)
    int context_size_ = 2048;              // Context window size
    float temperature_ = 0.8f;             // Sampling temperature
    int max_tokens_ = 256;                 // Max generation length
    float top_p_ = 0.95f;                  // Top-p (nucleus) sampling
    int top_k_ = 40;                       // Top-k sampling
    float repeat_penalty_ = 1.1f;          // Repetition penalty
    bool enable_embeddings_ = false;       // Run in embedding mode

    // Embedded server instance
    std::unique_ptr<LocalInferenceServer> embedded_server_;

    // Of the served model. The server's own strings change while it loads or stops.
    std::string embedded_name_;
    std::string embedded_endpoint_;

    // Server Node client. Whoever asks the node holds it, so that disconnecting waits for nobody.
    std::shared_ptr<network::DeploymentClient> deployment_client_;
    std::mutex node_calls_;  // the client takes one call at a time

    // Server Node deployments
    std::vector<network::DeploymentSummary> server_deployments_;

    // Status
    std::string status_message_;
    std::string error_message_;
    Doing doing_ = Doing::Nothing;
    std::string stopping_id_;  // the node's deployment that is being stopped; empty: the embedded server
    std::future<Show> work_;
    std::future<Show> listing_;  // the node's deployments, asked for now and then

    // Polling control for Server Node deployments
    std::chrono::steady_clock::time_point last_refresh_time_;
    static constexpr float refresh_interval_seconds_ = 30.0f;  // Refresh every 30 seconds
    bool last_refresh_failed_ = false;  // Backoff on failures

    // ========== Node Discovery (Central Server) ==========
    // Central Server connection
    std::unique_ptr<network::GRPCClient> central_server_client_;
    std::function<void()> open_server_preferences_;

    // Node list from Central Server
    std::vector<network::NodeDisplayInfo> discovered_nodes_;
    int selected_node_index_ = -1;  // -1 = none selected
    std::string selected_node_id_;

    // Search/filter state
    bool show_search_filters_ = false;
    network::NodeSearchCriteria search_criteria_;

    // Search filter UI buffers
    int filter_device_type_ = 0;        // 0=Any, 1=CUDA, 2=OpenCL, 3=CPU
    float filter_min_vram_gb_ = 0.0f;
    float filter_max_price_ = 0.0f;     // 0 = no limit
    float filter_min_reputation_ = 0.0f;
    bool filter_free_tier_only_ = false;
    char filter_region_[64] = "";
    int filter_sort_by_ = 0;            // 0=Price, 1=Performance, 2=Reputation, 3=Availability

    // Node list refresh timing
    std::chrono::steady_clock::time_point last_node_refresh_time_;
    static constexpr float node_refresh_interval_seconds_ = 10.0f;  // Refresh every 10 seconds
};

} // namespace cyxwiz
