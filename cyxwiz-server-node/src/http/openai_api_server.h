// openai_api_server.h - HTTP API through which the owner's programs ask the served models
#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace httplib {
class Server;
}

namespace cyxwiz::servernode {

class DeploymentManager;

class OpenAIAPIServer {
public:
    // `address`: "127.0.0.1" answers this machine only, "0.0.0.0" every network.
    // Port 0 takes a free one.
    OpenAIAPIServer(std::string address, int port, DeploymentManager& models);
    ~OpenAIAPIServer();

    // Runs in threads of its own. False: the port is not free.
    bool Start();
    void Stop();

    int GetPort() const { return port_; }  // the one it listens on, once started

private:
    struct Listener {
        std::unique_ptr<httplib::Server> server;
        std::thread thread;
    };

    bool Listen(const std::string& address);
    void RegisterRoutes(httplib::Server& server);

    const std::string address_;
    int port_;
    DeploymentManager& models_;
    std::vector<Listener> listeners_;
};

} // namespace cyxwiz::servernode
