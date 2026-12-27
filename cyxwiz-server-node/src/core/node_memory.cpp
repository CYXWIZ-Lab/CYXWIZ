#include "core/node_memory.h"

#include "core/secret_file.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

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
                           {"priority", device.priority}});
    }
    return {{"server", memory.server},
            {"node_id", memory.node_id},
            {"sign_in", memory.sign_in},
            {"takes_part", memory.takes_part},
            {"devices", std::move(devices)}};
}

NodeMemory FromJson(const nlohmann::json& json) {
    NodeMemory memory;
    memory.server = json.value("server", "");
    memory.node_id = json.value("node_id", "");
    memory.sign_in = json.value("sign_in", "");
    memory.takes_part = json.value("takes_part", false);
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
        memory.devices.push_back(std::move(device));
    }
    return memory;
}

}  // namespace

NodeMemory NodeMemoryFile::Load(const std::string& server) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ignored;
    if (!path_.empty() && std::filesystem::exists(path_, ignored)) {
        try {
            std::ifstream file(path_, std::ios::binary);
            memory_ = FromJson(nlohmann::json::parse(file));
        } catch (const std::exception& e) {
            spdlog::warn("{} cannot be read ({}). Sign in and choose what you lend again.", path_.string(), e.what());
            memory_ = {};
        }
    }
    if (memory_.server != server) {
        if (!memory_.node_id.empty() || !memory_.sign_in.empty()) {
            spdlog::info("This node belonged to {}; it starts anew at {}", memory_.server, server);
        }
        memory_ = {server, {}, {}, false, std::move(memory_.devices)};
    }
    return memory_;
}

NodeMemory NodeMemoryFile::Get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return memory_;
}

bool NodeMemoryFile::Change(const std::function<void(NodeMemory&)>& change) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto before = memory_;
    change(memory_);
    if (path_.empty() || memory_ == before) return true;
    // A name that is no UTF-8 must not keep the rest from being saved
    const auto text = ToJson(memory_).dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
    const auto error = WriteSecretFile(path_, text);
    if (!error.empty()) {
        spdlog::error("{}: {}. After a restart the node needs your sign-in and your choice of devices again.",
                      path_.string(), error);
    }
    return error.empty();
}

}  // namespace cyxwiz::servernode::core
