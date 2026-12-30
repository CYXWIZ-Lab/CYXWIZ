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
      only_this_machine_(core::OnlyThisMachine(addresses.http)),
      host_(HostFor(addresses.http)) {}

std::string ModelServices::Serve(bool on, bool anew) {
    std::lock_guard<std::mutex> lock(mutex_);
    const char* failed = nullptr;
    if (on) {
        failed = !http_.Start()                 ? "the one programs use (network.http_api_port)"
                 : !inference_.Start()          ? "the one for gRPC (network.inference_address)"
                 : !deployment_.Start(Address()) ? "the one the Engine uses (network.deployment_address)"
                                                : nullptr;
        if (!failed) models_.SetServing(true, anew);
    }
    if (!on || failed) {
        // The models first: a request that waits for one gets its answer
        models_.SetServing(false);
        inference_.Stop();
        http_.Stop();
        deployment_.Stop();
    }
    return failed ? std::string("A port for the models is not free: ") + failed + "." : "";
}

}  // namespace cyxwiz::servernode
