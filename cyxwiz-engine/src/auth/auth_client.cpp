// auth_client.cpp - Authentication client implementation for CyxWiz Engine
#include "auth/auth_client.h"
#include "core/child_process.h"
#include "core/jwt_expiry.h"
#include "core/settings_folder_move.h"

#include <httplib.h>
#include <openssl/x509.h>
#include "common/server_http_trust.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <atomic>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <ctime>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

using json = nlohmann::json;

namespace {

// Parse URL into host, port, and base path
struct ParsedUrl {
    std::string host;
    int port;
    std::string base_path;
};

ParsedUrl ParseUrl(const std::string& url) {
    ParsedUrl result;
    result.port = 80;
    result.base_path = "";

    std::string work = url;
    if (work.substr(0, 8) == "https://") {
        result.port = 443;
        work = work.substr(8);
    } else if (work.substr(0, 7) == "http://") {
        work = work.substr(7);
    }

    // Extract path
    size_t path_pos = work.find('/');
    if (path_pos != std::string::npos) {
        result.base_path = work.substr(path_pos);  // Keep the path (e.g., "/api")
        work = work.substr(0, path_pos);
    }

    // Check for port
    size_t port_pos = work.find(':');
    if (port_pos != std::string::npos) {
        result.host = work.substr(0, port_pos);
        result.port = std::stoi(work.substr(port_pos + 1));
    } else {
        result.host = work;
    }

    return result;
}

} // anonymous namespace

namespace cyxwiz::auth {

AuthClient& AuthClient::Instance() {
    static AuthClient instance;
    return instance;
}

AuthClient::AuthClient() {
    spdlog::debug("AuthClient initialized with API URL: {}", api_base_url_);
    refresher_ = std::thread([this] { RefreshLoop(); });
}

AuthClient::~AuthClient() {
    {
        std::lock_guard<std::mutex> lock(refresher_mutex_);
        stop_refresher_ = true;
    }
    refresher_cv_.notify_all();
    if (refresher_.joinable()) refresher_.join();
}

void AuthClient::RefreshLoop() {
    std::unique_lock<std::mutex> lock(refresher_mutex_);
    while (!stop_refresher_) {
        refresher_cv_.wait_for(lock, std::chrono::minutes(5), [this] { return stop_refresher_; });
        if (stop_refresher_) break;
        lock.unlock();
        RefreshCurrentSession(true);
        lock.lock();
    }
}

void AuthClient::SetApiBaseUrl(const std::string& url) {
    AuthStateCallback notify;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (api_base_url_ == url) return;
        api_base_url_ = url;
        ++revision_;
        if (state_ == AuthState::LoggingIn) {
            state_ = AuthState::Offline;
            notify = on_state_changed_;
        }
    }
    if (notify) notify(AuthState::Offline);
    spdlog::info("AuthClient API URL set to: {}", url);
}

std::string AuthClient::GetApiBaseUrl() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return api_base_url_;
}

std::future<AuthResult> AuthClient::LoginWithEmail(const std::string& email, const std::string& password) {
    std::string data;
    try {
        data = json{{"email", email}, {"password", password}}.dump();
    } catch (const json::exception&) {
        std::promise<AuthResult> rejected;
        rejected.set_value({false, "Invalid sign-in text", {}});
        return rejected.get_future();
    }
    // Reserve the revision before dispatch so worker start order cannot
    // reverse two requests or undo a logout made just after this call.
    std::string url;
    std::uint64_t revision;
    AuthStateCallback notify;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        url = api_base_url_;
        revision = ++revision_;
        if (state_ != AuthState::LoggingIn) notify = on_state_changed_;
        state_ = AuthState::LoggingIn;
    }
    if (notify) notify(AuthState::LoggingIn);
    return std::async(std::launch::async, [this, url = std::move(url), revision, data = std::move(data)] {
        return DoLogin(url, revision, data);
    });
}

AuthResult AuthClient::DoLogin(const std::string& url, std::uint64_t revision, const std::string& json_body) {
    AuthResult result;
    AuthStateCallback notify;
    std::string token;
    try {
        auto parsed = ParseUrl(url);
        bool is_https = url.substr(0, 5) == "https";
        std::string full_endpoint = parsed.base_path + "/auth/login";

        spdlog::debug("Attempting login to {}:{}{}", parsed.host, parsed.port, full_endpoint);

        httplib::Result res;

        if (is_https) {
            httplib::SSLClient client(parsed.host, parsed.port);
            cyxwiz::protocol::TrustServer(client);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            res = client.Post(full_endpoint, json_body, "application/json");
        } else {
            httplib::Client client(parsed.host, parsed.port);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            res = client.Post(full_endpoint, json_body, "application/json");
        }

        if (!res) {
            result.error = "Network error: Could not connect to server";
        } else if (res->status == 200) {
            const auto response = json::parse(res->body);
            token = response.value("token", "");
            if (token.empty()) result.error = "Invalid response: missing token";
            if (response.contains("user")) {
                const auto& user = response.at("user");
                result.user_info = {user.value("id", ""), user.value("email", ""),
                                    user.value("username", ""), user.value("name", ""),
                                    user.value("role", "user")};
            }
        } else {
            const auto body = json::parse(res->body, nullptr, false);
            result.error = body.is_object()
                ? body.value("message", body.value("error", "Login failed"))
                : "Login failed with status " + std::to_string(res->status);
        }
    } catch (const json::exception&) {
        result.error = "Invalid JSON response";
        token.clear();
    } catch (const std::exception& e) {
        result.error = std::string("Network error: ") + e.what();
        token.clear();
    }

    const auto next = token.empty() ? AuthState::Offline : AuthState::Authenticated;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (revision_ != revision) return {false, "Sign-in superseded", {}};
        ++revision_;
        state_ = next;
        notify = on_state_changed_;
        if (next == AuthState::Authenticated) {
            jwt_token_ = std::move(token);
            user_info_ = result.user_info;
            result.success = true;
            SaveSessionLocked();
        }
    }
    if (notify) notify(next);
    return result;
}

void AuthClient::Logout() {
    LogoutIfCurrent(std::nullopt);
}

void AuthClient::LogoutIfCurrent(std::optional<std::uint64_t> expected) {
    AuthStateCallback notify;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (expected && revision_ != *expected) return;
        ++revision_;
        jwt_token_.clear();
        user_info_ = UserInfo{};
        if (state_ != AuthState::Offline) notify = on_state_changed_;
        state_ = AuthState::Offline;
        ClearSavedSessionLocked();
    }
    if (notify) notify(AuthState::Offline);
    spdlog::info("User logged out");
}

bool AuthClient::IsAuthenticated() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !jwt_token_.empty() && state_ == AuthState::Authenticated;
}

std::string AuthClient::GetJwtToken() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return jwt_token_;
}

UserInfo AuthClient::GetUserInfo() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return user_info_;
}

AuthState AuthClient::GetState() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

bool AuthClient::RefreshJwtToken() {
    return RefreshCurrentSession(false);
}

bool AuthClient::RefreshCurrentSession(bool scheduled) {
    std::string token, url;
    UserInfo updated;
    std::uint64_t revision;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != AuthState::Authenticated || jwt_token_.empty()) return false;
        revision = revision_;
        token = jwt_token_;
        url = api_base_url_;
        updated = user_info_;
    }
    const auto remaining = cyxwiz::JwtExpiry(token) - static_cast<long long>(std::time(nullptr));
    if (scheduled && remaining >= cyxwiz::kJwtRefreshBeforeSeconds) return true;

    try {
        auto parsed = ParseUrl(url);
        bool is_https = url.substr(0, 5) == "https";
        std::string full_endpoint = parsed.base_path + "/auth/refresh";

        httplib::Headers headers = {
            {"Authorization", "Bearer " + token}
        };

        httplib::Result res;

        if (is_https) {
            httplib::SSLClient client(parsed.host, parsed.port);
            cyxwiz::protocol::TrustServer(client);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            res = client.Post(full_endpoint, headers, "", "application/json");
        } else {
            httplib::Client client(parsed.host, parsed.port);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            res = client.Post(full_endpoint, headers, "", "application/json");
        }

        if (res && res->status == 200) {
            const auto response = json::parse(res->body);
            auto refreshed = response.value("token", "");
            if (!refreshed.empty()) {
                if (response.contains("user")) {
                    const auto& user = response.at("user");
                    updated.id = user.value("id", updated.id);
                    updated.email = user.value("email", updated.email);
                    updated.username = user.value("username", updated.username);
                    updated.name = user.value("name", updated.name);
                    updated.role = user.value("role", updated.role);
                }
                // The HTTP call never holds mutex_. Publish both memory and
                // disk under the same revision, including competing refreshes.
                std::lock_guard<std::mutex> lock(mutex_);
                if (revision_ != revision) return false;
                ++revision_;
                jwt_token_ = std::move(refreshed);
                user_info_ = std::move(updated);
                SaveSessionLocked();
                return true;
            }
        }
        if (res) spdlog::warn("Token refresh refused (HTTP {})", res->status);
    } catch (const std::exception& e) {
        spdlog::error("Failed to refresh JWT token: {}", e.what());
    }

    if (scheduled && remaining <= 0) LogoutIfCurrent(revision);
    return false;
}

UserLookup AuthClient::FindUserByEmail(const std::string& email) const {
    UserLookup found;
    std::string url;
    std::string token;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        url = api_base_url_;
        token = jwt_token_;
    }
    if (token.empty()) {
        found.status = 401;
        return found;
    }
    try {
        const auto parsed = ParseUrl(url);
        const std::string endpoint = parsed.base_path + "/users/find";
        const std::string body = json{{"email", email}}.dump();
        const httplib::Headers headers = {{"Authorization", "Bearer " + token}};
        httplib::Result res;
        if (url.rfind("https://", 0) == 0) {
            httplib::SSLClient client(parsed.host, parsed.port);
            cyxwiz::protocol::TrustServer(client);
            client.set_connection_timeout(5);
            client.set_read_timeout(10);
            res = client.Post(endpoint, headers, body, "application/json");
        } else {
            httplib::Client client(parsed.host, parsed.port);
            client.set_connection_timeout(5);
            client.set_read_timeout(10);
            res = client.Post(endpoint, headers, body, "application/json");
        }
        if (!res) return found;
        found.status = res->status;
        const auto answer = json::parse(res->body, nullptr, false);
        const auto text = [&answer](const char* key) {
            const auto it = answer.find(key);
            return it != answer.end() && it->is_string() ? it->get<std::string>() : std::string();
        };
        if (answer.is_object()) {
            found.id = text("id");
            found.username = text("username");
            found.error = text("error");
        }
        // Not the account server's answer, whatever it was.
        if (found.status == 200 && found.id.empty()) found.status = 502;
    } catch (const std::exception& e) {
        // The address is somebody's email: it stays out of the log.
        spdlog::warn("Account lookup failed: {}", e.what());
        found = {};
    }
    return found;
}

std::string AuthClient::GetTokenStoragePath() const {
    // The settings folder on every platform (core/settings_folder_move.h):
    // %APPDATA%/CyxWiz/Engine on Windows, ~/.cyxwiz/Engine elsewhere. Empty
    // (no sign-in kept) when no settings folder is known.
    const auto path = cyxwiz::core::SignInFile(cyxwiz::CurrentUserFolders());
    if (path.empty()) return {};
    std::string error;
    static std::atomic<bool> folder_warned{false};  // called at each refresh: said once
    if (!cyxwiz::core::PrepareOwnerOnlyFolder(path.parent_path(), error) && !folder_warned.exchange(true))
        spdlog::warn("Sign-in folder: {}", error);
    return path.string();
}

bool AuthClient::LoadSavedSession() {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        std::ifstream file(GetTokenStoragePath());
        if (!file.is_open()) return false;
        const auto data = json::parse(file);
        auto saved = data.value("jwt_token", "");
        UserInfo user;
        if (data.contains("user_info")) {
            const auto& ui = data.at("user_info");
            user = {ui.value("id", ""), ui.value("email", ""), ui.value("username", ""),
                    ui.value("name", ""), ui.value("role", "user")};
        }
        const long long now = static_cast<long long>(std::time(nullptr));
        if (!saved.empty() && cyxwiz::JwtExpiry(saved) <= now) {
            // The application and the toolbar both load the saved session: say it once.
            static std::atomic<bool> reported{false};
            if (!reported.exchange(true))
                spdlog::info("Saved sign-in for {} has expired; sign in again", user.email);
            return false;
        }
        if (!saved.empty()) {
            ++revision_;
            jwt_token_ = std::move(saved);
            user_info_ = std::move(user);
            state_ = AuthState::Authenticated;
            spdlog::info("Restored saved session for: {}", user_info_.email);
            return true;
        }
    } catch (const std::exception& e) {
        spdlog::warn("Failed to load saved session: {}", e.what());
    }

    return false;
}

bool AuthClient::SaveSession() {
    std::lock_guard<std::mutex> lock(mutex_);
    return SaveSessionLocked();
}

bool AuthClient::SaveSessionLocked() {
    if (state_ != AuthState::Authenticated || jwt_token_.empty()) return false;
    try {
        const std::string path = GetTokenStoragePath();
        json data;
        data["jwt_token"] = jwt_token_;
        data["user_info"] = {
            {"id", user_info_.id},
            {"email", user_info_.email},
            {"username", user_info_.username},
            {"name", user_info_.name},
            {"role", user_info_.role}
        };
        // Owner read/write only before the token is written (Linux, macOS). On
        // a file system without Unix permissions (FAT, exFAT, some network
        // shares) that cannot be done: the sign-in is then not kept, said once.
        std::string private_error;
        if (!cyxwiz::core::PrepareOwnerOnlyFile(path, private_error)) {
            static std::atomic<bool> save_warned{false};
            if (!save_warned.exchange(true))
                spdlog::warn("The sign-in is not kept between starts: {}", private_error);
            return false;
        }
        std::ofstream file(path, std::ios::trunc);
        if (!file.is_open()) {
            spdlog::error("Failed to open session file for writing: {}", path);
            return false;
        }

        file << data.dump(2);
        file.close();
        if (!file) return false;
        spdlog::debug("Session saved to: {}", path);
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to save session: {}", e.what());
    }

    return false;
}

void AuthClient::ClearSavedSession() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Invalidates an outstanding refresh, without cancelling a new login.
    if (state_ == AuthState::Authenticated) ++revision_;
    ClearSavedSessionLocked();
}

void AuthClient::ClearSavedSessionLocked() {
    const std::string path = GetTokenStoragePath();
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (ec) spdlog::warn("Could not clear the saved sign-in: {}", ec.message());
}

void AuthClient::SetOnAuthStateChanged(AuthStateCallback callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    on_state_changed_ = std::move(callback);
}

int AuthClient::HttpGet(const std::string& url, std::string* body) {
    try {
        const auto parsed = ParseUrl(url);
        const std::string path = parsed.base_path.empty() ? "/" : parsed.base_path;
        httplib::Result res;
        long verify_result = X509_V_OK;
        if (url.rfind("https://", 0) == 0) {
            httplib::SSLClient client(parsed.host, parsed.port);
            cyxwiz::protocol::TrustServer(client);
            client.set_connection_timeout(3);
            client.set_read_timeout(3);
            res = client.Get(path);
            verify_result = client.get_openssl_verify_result();
        } else {
            httplib::Client client(parsed.host, parsed.port);
            client.set_connection_timeout(3);
            client.set_read_timeout(3);
            res = client.Get(path);
        }
        if (!res) {
            spdlog::debug("GET {} failed: {}{}", url, httplib::to_string(res.error()),
                          verify_result == X509_V_OK
                              ? std::string()
                              : std::string(" (certificate: ") + X509_verify_cert_error_string(verify_result) + ")");
            return 0;
        }
        if (body) {
            *body = res->body;
        }
        return res->status;
    } catch (const std::exception& e) {
        spdlog::debug("GET {} failed: {}", url, e.what());
        return 0;
    }
}

void AuthClient::OpenRegistrationPage() {
    const char* url = "https://cyxwiz.com/register";

#ifdef _WIN32
    const bool opened =
        reinterpret_cast<INT_PTR>(ShellExecuteA(nullptr, "open", url, nullptr, nullptr, SW_SHOWNORMAL)) > 32;
#elif defined(__APPLE__)
    const bool opened = core::RunHidden({"open", url}) == 0;
#else
    const bool opened = core::RunHidden({"xdg-open", url}) == 0;
#endif
    if (!opened) {
        spdlog::warn("Could not open the registration page in a browser: {}", url);
        return;
    }

    spdlog::info("Opened registration page in browser");
}

const char* AuthStateToString(AuthState state) {
    switch (state) {
        case AuthState::Offline: return "Offline";
        case AuthState::LoggingIn: return "Logging In";
        case AuthState::Authenticated: return "Authenticated";
        default: return "Unknown";
    }
}

} // namespace cyxwiz::auth
