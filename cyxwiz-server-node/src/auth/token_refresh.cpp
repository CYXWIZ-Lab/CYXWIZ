#include "auth/token_refresh.h"

#include <httplib.h>
#include "common/server_http_trust.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

namespace cyxwiz::servernode::auth {

namespace {

httplib::Result Post(const std::string& api_base_url, const std::string& path, const httplib::Headers& headers,
                     const std::string& body) {
    // Split "http://host:port/base" into the server and the path prefix.
    std::string rest = api_base_url;
    const auto scheme_end = rest.find("://");
    const std::string scheme = scheme_end == std::string::npos ? "http" : rest.substr(0, scheme_end);
    if (scheme_end != std::string::npos) rest = rest.substr(scheme_end + 3);
    const auto slash = rest.find('/');
    const std::string server = slash == std::string::npos ? rest : rest.substr(0, slash);
    std::string base_path = slash == std::string::npos ? "" : rest.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') base_path.pop_back();

    httplib::Client client(scheme + "://" + server);
    cyxwiz::protocol::TrustServer(client);
    // The heartbeat waits for the renewal, and the central server gives a node 30 seconds
    client.set_connection_timeout(5);
    client.set_read_timeout(10);
    return client.Post(base_path + path, headers, body, "application/json");
}

}  // namespace

std::optional<std::string> RefreshTokenWithApi(const std::string& api_base_url, const std::string& token) {
    try {
        const auto res = Post(api_base_url, "/auth/refresh", {{"Authorization", "Bearer " + token}}, "");
        if (!res) {
            spdlog::warn("Token refresh: the sign-in service at {} did not answer", api_base_url);
            return std::nullopt;
        }
        if (res->status != 200) {
            spdlog::warn("Token refresh refused (HTTP {})", res->status);
            return std::nullopt;
        }
        const auto body = nlohmann::json::parse(res->body);
        if (!body.contains("token")) return std::nullopt;
        return body["token"].get<std::string>();
    } catch (const std::exception& e) {
        spdlog::warn("Token refresh failed: {}", e.what());
        return std::nullopt;
    }
}

PasswordAnswer SignInWithApi(const std::string& api_base_url, const std::string& email, const std::string& password) {
    PasswordAnswer answer;
    try {
        const auto res = Post(api_base_url, "/auth/login", {},
                              nlohmann::json({{"email", email}, {"password", password}}).dump());
        if (!res) {
            answer.error = httplib::to_string(res.error());
            return answer;
        }
        answer.http_status = res->status;
        const auto body = nlohmann::json::parse(res->body, nullptr, false);
        if (res->status == 200 && body.is_object()) answer.token = body.value("token", "");
        if (answer.token.empty()) {
            answer.error = body.is_object() ? body.value("error", body.value("message", "")) : std::string();
            if (answer.error.empty()) answer.error = "HTTP " + std::to_string(res->status);
        }
    } catch (const std::exception& e) {
        answer.error = e.what();
    }
    return answer;
}

}  // namespace cyxwiz::servernode::auth
