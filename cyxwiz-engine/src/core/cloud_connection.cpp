#include "cloud_connection.h"

#include <mutex>

namespace cyxwiz::cloud {

namespace {
std::mutex g_client_mutex;
std::weak_ptr<network::DataStreamClient> g_client;
std::mutex g_error_mutex;
std::string g_error;
}  // namespace

void SetClient(const std::shared_ptr<network::DataStreamClient>& client) {
    {
        std::lock_guard<std::mutex> lock(g_client_mutex);
        g_client = client;
    }
    if (client) SetLastConnectError({});
}

std::shared_ptr<network::DataStreamClient> Client() {
    std::lock_guard<std::mutex> lock(g_client_mutex);
    return g_client.lock();
}

void ClearClient(const network::DataStreamClient* expected) {
    std::lock_guard<std::mutex> lock(g_client_mutex);
    if (g_client.lock().get() == expected) g_client.reset();
}

void SetLastConnectError(const std::string& text) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    g_error = text;
}

std::string LastConnectError() {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_error;
}

}  // namespace cyxwiz::cloud
