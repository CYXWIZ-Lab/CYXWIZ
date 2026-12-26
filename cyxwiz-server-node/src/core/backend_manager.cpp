// backend_manager.cpp - Singleton service container implementation
#include "core/backend_manager.h"
#include "core/state_manager.h"
#include "core/config_manager.h"
#include "core/metrics_collector.h"
#include "api/api_key_manager.h"

#include <spdlog/spdlog.h>

namespace cyxwiz::servernode::core {

BackendManager& BackendManager::Instance() {
    static BackendManager instance;
    return instance;
}

BackendManager::~BackendManager() {
    if (initialized_) {
        Shutdown();
    }
}

bool BackendManager::Initialize(const NodeConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (initialized_) {
        spdlog::warn("BackendManager already initialized");
        return true;
    }

    config_ = config;
    spdlog::info("Initializing BackendManager with node_id: {}", config_.node_id);

    try {
        // Initialize state manager first (other services depend on it)
        state_manager_ = std::make_shared<StateManager>();

        // Initialize config manager
        config_manager_ = std::make_shared<ConfigManager>();

        // Initialize metrics collector
        metrics_collector_ = std::make_shared<MetricsCollector>();
        metrics_collector_->StartCollection(1000);  // 1 second interval

        // Initialize API key manager
        api_key_manager_ = std::make_shared<api::APIKeyManager>("./config/api_keys.json");
        api_key_manager_->Load();

        initialized_ = true;
        spdlog::info("BackendManager initialized successfully");
        return true;

    } catch (const std::exception& e) {
        spdlog::error("Failed to initialize BackendManager: {}", e.what());
        Shutdown();
        return false;
    }
}

void BackendManager::Shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
        return;
    }

    spdlog::info("Shutting down BackendManager");

    // Save API keys
    if (api_key_manager_) {
        api_key_manager_->Save();
    }

    // Stop metrics collection
    if (metrics_collector_) {
        metrics_collector_->StopCollection();
    }

    // Clear all service pointers
    api_key_manager_.reset();
    metrics_collector_.reset();
    config_manager_.reset();
    state_manager_.reset();

    initialized_ = false;
    spdlog::info("BackendManager shutdown complete");
}

MetricsCollector* BackendManager::GetMetricsCollector() {
    return metrics_collector_.get();
}

StateManager* BackendManager::GetStateManager() {
    return state_manager_.get();
}

ConfigManager* BackendManager::GetConfigManager() {
    return config_manager_.get();
}

api::APIKeyManager* BackendManager::GetAPIKeyManager() {
    return api_key_manager_.get();
}

bool BackendManager::UpdateConfig(const std::function<void(NodeConfig&)>& change) {
    std::lock_guard<std::mutex> lock(mutex_);
    change(config_);  // for this run, whether it can be saved or not

    // The file is read again first: another program may have changed it
    if (!config_manager_ || !config_manager_->Update(change)) return false;
    config_ = config_manager_->GetConfig();
    return true;
}

} // namespace cyxwiz::servernode::core
