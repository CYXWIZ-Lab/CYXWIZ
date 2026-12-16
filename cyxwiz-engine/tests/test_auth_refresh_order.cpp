// TOFIX254 B18. Hold a loopback reply across changes made by the owner.
#include "auth/auth_client.h"
#include "core/settings_folder_move.h"
#include "core/user_folders.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>

namespace cyxwiz::auth {
struct AuthClientTestAccess {
    static bool Tick(AuthClient& client) { return client.RefreshCurrentSession(true); }
};
}

namespace {
using namespace std::chrono_literals;
using namespace cyxwiz::auth;
namespace fs = std::filesystem;
int checks = 0;
void Check(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

enum class Change { Logout, Replace, Endpoint, None };

void Exercise(Change change, bool success) {
    httplib::Server server;
    std::promise<void> started, resume;
    auto waiting = started.get_future();
    auto released = resume.get_future();
    std::atomic<int> logins{0};
    std::atomic<bool> timed_out{false};
    server.Post("/local/auth/login", [&](const auto&, auto& res) {
        const std::string id = ++logins == 1 ? "first" : "second";
        res.set_content(nlohmann::json{{"token", "fixture-" + id}, {"user", {{"id", id}}}}.dump(),
                        "application/json");
    });
    server.Post("/local/auth/refresh", [&](const auto&, auto& res) {
        started.set_value();
        if (released.wait_for(5s) != std::future_status::ready) {
            timed_out = true;
            res.status = 500;
            return;
        }
        if (!success) res.status = 409;
        else res.set_content(R"({"token":"fixture-next","user":{"id":"next"}})", "application/json");
    });
    const auto port = server.bind_to_any_port("127.0.0.1");
    Check(port > 0, "bind local test server");
    std::thread worker([&] { server.listen_after_bind(); });
    struct Stop {
        httplib::Server& server;
        std::thread& worker;
        ~Stop() { server.stop(); worker.join(); }
    } stop{server, worker};
    server.wait_until_ready();
    auto& client = AuthClient::Instance();
    const auto file = cyxwiz::core::SignInFile(cyxwiz::CurrentUserFolders());
    client.SetApiBaseUrl("http://127.0.0.1:" + std::to_string(port) + "/local");
    client.SetOnAuthStateChanged([](AuthState) { (void)AuthClient::Instance().GetState(); });
    Check(client.LoginWithEmail({}, {}).get().success && fs::exists(file), "initial test sign-in");
    // The opaque fixture has no expiry, so the scheduled path considers it expired.
    auto pending = std::async(std::launch::async, [&] { return AuthClientTestAccess::Tick(client); });
    Check(waiting.wait_for(5s) == std::future_status::ready, "refresh started");
    if (change == Change::Logout) client.Logout();
    if (change == Change::Replace)
        Check(client.LoginWithEmail({}, {}).get().success, "replacement sign-in");
    if (change == Change::Endpoint) {
        const auto url = client.GetApiBaseUrl();
        client.SetApiBaseUrl(url + "-changed");
        client.SetApiBaseUrl(url);
    }
    resume.set_value();
    Check(pending.get() == (success && change == Change::None), "only current success publishes");
    Check(!timed_out, "test released the pending reply before timeout");
    if (change == Change::Logout || (change == Change::None && !success)) {
        Check(client.GetState() == AuthState::Offline && !client.IsAuthenticated() &&
              client.GetUserInfo().id.empty() && !fs::exists(file), "offline in memory and on disk");
    } else {
        const std::string expected = change == Change::Replace ? "second" :
                                     change == Change::Endpoint ? "first" : "next";
        Check(client.IsAuthenticated() && client.GetUserInfo().id == expected &&
              client.GetJwtToken() == "fixture-" + expected, "current owner in memory");
        std::ifstream input(file);
        const auto saved = nlohmann::json::parse(input);
        Check(saved.at("user_info").at("id") == expected && saved.at("jwt_token") == "fixture-" + expected,
              "current owner on disk");
    }
    client.SetOnAuthStateChanged({});
    client.Logout();
}
}  // namespace

int main() {
    try {
        Check(cyxwiz::user_folders_detail::TestRootOverride().has_value(), "isolated user folders required");
        auto& client = AuthClient::Instance();
        Check(!client.LoginWithEmail(std::string(1, static_cast<char>(0xff)), {}).get().success &&
              client.GetState() == AuthState::Offline, "encoding failure leaves the client idle");
        for (auto change : {Change::Logout, Change::Replace, Change::Endpoint, Change::None}) {
            Exercise(change, false);
            Exercise(change, true);
        }
        std::cout << "Refresh ordering checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
