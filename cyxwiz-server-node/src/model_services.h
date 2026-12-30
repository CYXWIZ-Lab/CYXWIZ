// model_services.h - what this node opens for the models it serves, all of it or none
#pragma once

#include "deployment_handler.h"
#include "http/openai_api_server.h"
#include "inference_handler.h"

#include <mutex>
#include <string>

namespace cyxwiz::servernode {

class ModelServices {
public:
    struct Addresses {
        std::string deployment;  // the Engine's way to the node
        std::string inference;
        std::string http;
        int http_port = 0;
    };
    ModelServices(const Addresses& addresses, DeploymentManager& models);
    ~ModelServices() { Serve(false); }

    // Opens the ports and loads what was served before, or closes them and takes the
    // models out of the memory. `anew`: those served before are forgotten. Returns what
    // failed; empty: done.
    std::string Serve(bool on, bool anew = false);

    // Where programs on this computer ask the models
    std::string Address() const { return "http://" + host_ + ":" + std::to_string(http_.GetPort()) + "/v1/predict"; }
    // Whether the HTTP API answers this computer alone
    bool OnlyThisMachine() const { return only_this_machine_; }

private:
    DeploymentManager& models_;
    DeploymentHandler deployment_;
    InferenceServer inference_;
    OpenAIAPIServer http_;
    const Addresses addresses_;
    const bool only_this_machine_;
    const std::string host_;  // of the HTTP API, as programs call it
    std::mutex mutex_;
};

}  // namespace cyxwiz::servernode
