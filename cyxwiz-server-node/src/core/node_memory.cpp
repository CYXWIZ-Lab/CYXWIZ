#include "core/node_memory.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/std.h>

#include <fstream>
#include <system_error>

namespace cyxwiz::servernode::core {

namespace {

nlohmann::json ToJson(const NodeMemory& memory) {
    auto devices = nlohmann::json::array();
    for (const auto& device : memory.devices) {
        devices.push_back({{"gpu", device.gpu},
                           {"device_id", device.device_id},
                           {"name", device.name},
                           {"lent", device.lent},
                           {"memory_total_mb", device.memory_total_mb},
                           {"memory_lent_mb", device.memory_lent_mb},
                           {"cores_lent", device.cores_lent},
                           {"priority", device.priority},
                           {"not_closed_in", device.not_closed_in}});
    }
    auto trials = nlohmann::json::array();
    for (const auto& trial : memory.trials) {
        trials.push_back({{"path", trial.path}, {"tried_on", trial.tried_on}, {"why", trial.why}});
    }
    auto models = nlohmann::json::array();
    for (const auto& model : memory.models) {
        models.push_back({{"id", model.id},
                          {"name", model.name},
                          {"path", model.path},
                          {"format", model.format},
                          {"gpu_layers", model.gpu_layers},
                          {"context_size", model.context_size},
                          {"file_bytes", model.file_bytes},
                          {"file_time", model.file_time},
                          {"memory", model.memory}});
    }
    return {{"server", memory.server},
            {"accounts", memory.accounts},
            {"node_id", memory.node_id},
            {"sign_in", memory.sign_in},
            {"ticket_keys", memory.ticket_keys},
            {"takes_part", memory.takes_part},
            {"offline_since", memory.offline_since},
            {"devices", std::move(devices)},
            {"trials", std::move(trials)},
            {"models", std::move(models)},
            {"machine_id", memory.machine_id},
            {"machine_key", memory.machine_key},
            {"machine_account", memory.machine_account},
            {"signed_out", memory.signed_out}};
}

NodeMemory FromJson(const nlohmann::json& json) {
    NodeMemory memory;
    memory.server = json.value("server", "");
    memory.accounts = json.value("accounts", "");
    memory.node_id = json.value("node_id", "");
    memory.sign_in = json.value("sign_in", "");
    memory.ticket_keys = json.value("ticket_keys", std::vector<std::string>{});
    memory.takes_part = json.value("takes_part", false);
    memory.offline_since = json.value("offline_since", std::int64_t{0});
    for (const auto& item : json.value("devices", nlohmann::json::array())) {
        ChosenDevice device;
        device.gpu = item.value("gpu", false);
        device.device_id = item.value("device_id", 0);
        device.name = item.value("name", "");
        device.lent = item.value("lent", false);
        device.memory_total_mb = item.value("memory_total_mb", std::uint64_t{0});
        device.memory_lent_mb = item.value("memory_lent_mb", std::uint64_t{0});
        device.cores_lent = item.value("cores_lent", 0);
        device.priority = item.value("priority", 0);
        device.not_closed_in = item.value("not_closed_in", false);
        memory.devices.push_back(std::move(device));
    }
    for (const auto& item : json.value("trials", nlohmann::json::array())) {
        memory.trials.push_back({item.value("path", ""), item.value("tried_on", ""), item.value("why", "")});
    }
    for (const auto& item : json.value("models", nlohmann::json::array())) {
        ServedModel model;
        model.id = item.value("id", "");
        model.name = item.value("name", "");
        model.path = item.value("path", "");
        model.format = item.value("format", "");
        model.gpu_layers = item.value("gpu_layers", 0);
        model.context_size = item.value("context_size", 0);
        model.file_bytes = item.value("file_bytes", std::uint64_t{0});
        model.file_time = item.value("file_time", std::int64_t{0});
        model.memory = item.value("memory", std::uint64_t{0});
        memory.models.push_back(std::move(model));
    }
    memory.machine_id = json.value("machine_id", "");
    memory.machine_key = json.value("machine_key", "");
    memory.machine_account = json.value("machine_account", "");
    memory.signed_out = json.value("signed_out", "");
    return memory;
}

}  // namespace

NodeMemory NodeMemoryFile::Load(const std::string& server, const std::string& accounts) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ignored;
    if (!path_.empty() && std::filesystem::exists(path_, ignored)) {
        try {
            std::ifstream file(path_, std::ios::binary);
            memory_ = FromJson(nlohmann::json::parse(file));
        } catch (const std::exception& e) {
            spdlog::warn("{} cannot be read ({}). Sign in and choose what you lend again.", path_, e.what());
            memory_ = {};
        }
    }
    const bool elsewhere = memory_.server != server || (!memory_.accounts.empty() && memory_.accounts != accounts);
    if (elsewhere) {
        if (!memory_.node_id.empty() || !memory_.sign_in.empty()) {
            spdlog::info("This node belonged to {} (accounts: {}); it starts anew at {} (accounts: {})", memory_.server,
                         memory_.accounts.empty() ? "not known" : memory_.accounts, server, accounts);
        }
        if (!memory_.server.empty()) ++changes_;
        NodeMemory anew;
        anew.server = server;
        anew.devices = std::move(memory_.devices);
        // Others can reserve this machine there
        for (auto& device : anew.devices) device.not_closed_in = false;
        anew.trials = std::move(memory_.trials);
        anew.models = std::move(memory_.models);
        memory_ = std::move(anew);
    }
    if (memory_.accounts != accounts) {
        if (!elsewhere) ++changes_;  // the next start knows whose this is
        memory_.accounts = accounts;
    }
    return memory_;
}

void NodeMemoryFile::Save() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (path_.empty() || written_ == changes_) return;
        if (!writer_.joinable()) writer_ = std::thread(&NodeMemoryFile::Write, this);
    }
    news_.notify_all();
}

NodeMemory NodeMemoryFile::Get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return memory_;
}

void NodeMemoryFile::Change(const std::function<void(NodeMemory&)>& change) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto before = memory_;
        change(memory_);
        if (path_.empty() || memory_ == before) return;
        ++changes_;
    }
    Save();
}

bool NodeMemoryFile::Saved(std::chrono::milliseconds limit) const {
    std::unique_lock<std::mutex> lock(mutex_);
    return news_.wait_for(lock, limit, [this] { return written_ == changes_; });
}

void NodeMemoryFile::Finish() {
    // A slow disk can hold up the end of the program: then say why
    if (writer_.joinable() && !Saved(std::chrono::seconds(2))) {
        spdlog::info("Waiting for the disk to take what this node remembers ({})", path_);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        over_ = true;
    }
    news_.notify_all();
    if (writer_.joinable()) writer_.join();
}

void NodeMemoryFile::Write() {
    std::string said;
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        news_.wait(lock, [this] { return over_ || written_ != changes_; });
        if (written_ == changes_) return;
        const auto newest = memory_;
        const auto change = changes_;
        lock.unlock();
        // A name that is no UTF-8 must not keep the rest from being saved
        const auto error = write_(path_, ToJson(newest).dump(2, ' ', false, nlohmann::json::error_handler_t::replace));
        if (!error.empty() && error != said) {
            spdlog::error("{}: {}. Until it can be written, the node needs your sign-in and your choice of devices again "
                          "after a restart.", path_, error);
        }
        said = error;
        lock.lock();
        if (error.empty()) {
            written_ = change;
            news_.notify_all();
        } else if (over_) {
            return;
        } else {
            news_.wait_for(lock, std::chrono::seconds(60), [&] { return over_ || changes_ != change; });
        }
    }
}

}  // namespace cyxwiz::servernode::core
