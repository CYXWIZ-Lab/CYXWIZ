#include "model_services.h"

#include "core/grpc_listen.h"
#include "deployment_manager.h"

namespace cyxwiz::servernode {

namespace {

// "localhost", unless the API listens on one network alone and nothing answers there
std::string HostFor(const std::string& address) {
    if (core::OnlyThisMachine(address) || address == "0.0.0.0" || address == "::") return "localhost";
    return address.find(':') == std::string::npos ? address : "[" + address + "]";
}

}  // namespace

ModelServices::ModelServices(const Addresses& addresses, DeploymentManager& models)
    : models_(models),
      deployment_(addresses.deployment, models),
      inference_(addresses.inference, models),
      http_(addresses.http, addresses.http_port, models),
      addresses_(addresses),
      only_this_machine_(core::OnlyThisMachine(addresses.http)),
      host_(HostFor(addresses.http)) {}

std::string ModelServices::Serve(bool on, bool anew) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string failed;
    if (on) {
        const auto taken = [](int port, const char* whose) {
            return "A port for the models is not free: " + std::to_string(port) + ", the one " + whose + ".";
        };
        if (!http_.Start()) {
            failed = taken(addresses_.http_port, "programs use (network.http_api_port)");
        } else if (!inference_.Start()) {
            failed = taken(core::PortOf(addresses_.inference), "for gRPC (network.inference_address)");
        } else if (!deployment_.Start(Address())) {
            failed = taken(core::PortOf(addresses_.deployment), "the Engine uses (network.deployment_address)");
        } else {
            models_.SetServing(true, anew);
        }
    }
    if (!on || !failed.empty()) {
        // The models first: a request that waits for one gets its answer
        models_.SetServing(false);
        inference_.Stop();
        http_.Stop();
        deployment_.Stop();
    }
    return failed;
}

}  // namespace cyxwiz::servernode
