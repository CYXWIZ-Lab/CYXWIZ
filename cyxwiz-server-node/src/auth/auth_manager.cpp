// auth_manager.cpp - Authentication manager implementation
#include "auth/account_service.h"
#include "auth/auth_manager.h"
#include "node_data_dir.h"

// CPPHTTPLIB_OPENSSL_SUPPORT comes from CMake for the whole target, so every
// file that includes httplib.h sees the same class layout.
#include <httplib.h>
#include "common/server_http_trust.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <cstdlib>
#include <ctime>

#include "core/backend_manager.h"
#include "core/config_manager.h"
#include "core/secret_file.h"

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

using json = nlohmann::json;

namespace cyxwiz::servernode::auth {

AuthManager& AuthManager::Instance() {
    static AuthManager instance;
    return instance;
}

AuthManager::AuthManager() {
    // Try to load auth API URL from config
    auto& backend = cyxwiz::servernode::core::BackendManager::Instance();
    if (backend.IsInitialized()) {
        api_base_url_ = backend.GetConfig().AuthApiUrl();
    } else {
        // BackendManager not initialized yet, try loading from config file directly
        cyxwiz::servernode::core::ConfigManager config_manager;
        std::string config_path = cyxwiz::servernode::core::ConfigManager::FindConfigFile();
        if (config_manager.Load(config_path)) {
            api_base_url_ = config_manager.GetConfig().AuthApiUrl();
        }
    }
    spdlog::info("AuthManager initialized with API URL: {}", api_base_url_);
}

AuthManager::~AuthManager() = default;

void AuthManager::SetApiBaseUrl(const std::string& url) {
    std::lock_guard<std::mutex> lock(mutex_);
    api_base_url_ = url;
    spdlog::info("AuthManager API URL set to: {}", url);
}

std::string AuthManager::GetApiBaseUrl() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return api_base_url_;
}

void AuthManager::SetState(AuthState state) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == state) return;
        state_ = state;
    }

    spdlog::info("Auth state changed to: {}", AuthStateToString(state));
}

bool AuthManager::IsAuthenticated() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_ == AuthState::Authenticated;
}

std::string AuthManager::GetJwtToken() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return jwt_token_;
}

UserInfo AuthManager::GetUserInfo() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return user_info_;
}

std::future<AuthResult> AuthManager::LoginWithEmail(const std::string& email, const std::string& password) {
    return std::async(std::launch::async, [this, email, password]() -> AuthResult {
        SetState(AuthState::LoggingIn);

        json body;
        body["email"] = email;
        body["password"] = password;

        auto result = DoLogin("/auth/login", body.dump());

        if (result.success) {
            FetchUserProfile();
            SetState(AuthState::Authenticated);
            ++sign_ins_;
            SaveSession();
        } else {
            SetState(AuthState::Offline);
        }

        return result;
    });
}

AuthResult AuthManager::DoLogin(const std::string& endpoint, const std::string& json_body) {
    AuthResult result;

    std::string base_url;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        base_url = api_base_url_;
    }

    try {
        // Parse URL - extract scheme, host, port, and base path
        std::string scheme = "http";
        std::string host = base_url;
        int port = 80;
        std::string base_path;
        bool use_ssl = false;

        // Extract scheme
        if (host.find("https://") == 0) {
            scheme = "https";
            host = host.substr(8);
            port = 443;
            use_ssl = true;
        } else if (host.find("http://") == 0) {
            host = host.substr(7);
            // Warn about insecure connection for non-localhost
            if (host.find("127.0.0.1") != 0 && host.find("localhost") != 0) {
                spdlog::warn("WARNING: Using unencrypted HTTP connection. Password may be visible in network traffic!");
            }
        }

        // Extract path (e.g., "/api" from "localhost:8080/api")
        auto slash_pos = host.find('/');
        if (slash_pos != std::string::npos) {
            base_path = host.substr(slash_pos);
            host = host.substr(0, slash_pos);
        }

        // Extract port if present
        auto colon_pos = host.find(':');
        if (colon_pos != std::string::npos) {
            port = std::stoi(host.substr(colon_pos + 1));
            host = host.substr(0, colon_pos);
        }

        spdlog::info("Connecting to {}://{}:{}{} (SSL: {})", scheme, host, port, base_path, use_ssl ? "yes" : "no");

        // Construct full path: base_path + endpoint (e.g., "/api" + "/auth/login")
        std::string full_path = base_path + endpoint;

        // Log request (mask password in logs)
        spdlog::info("POST {}", full_path);

        httplib::Result res;

        if (use_ssl) {
            // Use SSL client for HTTPS
            httplib::SSLClient ssl_client(host, port);
            cyxwiz::protocol::TrustServer(ssl_client);
            ssl_client.set_connection_timeout(10);
            ssl_client.set_read_timeout(30);
            res = ssl_client.Post(full_path.c_str(), json_body, "application/json");
        } else {
            // Use regular client for HTTP
            httplib::Client client(host, port);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            res = client.Post(full_path.c_str(), json_body, "application/json");
        }

        if (!res) {
            // Get detailed error from httplib
            auto err = res.error();
            std::string err_detail;
            switch (err) {
                case httplib::Error::Connection: err_detail = "Connection failed"; break;
                case httplib::Error::BindIPAddress: err_detail = "Bind IP address failed"; break;
                case httplib::Error::Read: err_detail = "Read error"; break;
                case httplib::Error::Write: err_detail = "Write error"; break;
                case httplib::Error::ExceedRedirectCount: err_detail = "Exceed redirect count"; break;
                case httplib::Error::Canceled: err_detail = "Canceled"; break;
                case httplib::Error::SSLConnection: err_detail = "SSL connection failed"; break;
                case httplib::Error::SSLLoadingCerts: err_detail = "SSL loading certs failed"; break;
                case httplib::Error::SSLServerVerification: err_detail = "SSL server verification failed"; break;
                case httplib::Error::UnsupportedMultipartBoundaryChars: err_detail = "Unsupported multipart boundary"; break;
                case httplib::Error::Compression: err_detail = "Compression error"; break;
                case httplib::Error::ConnectionTimeout: err_detail = "Connection timeout"; break;
                default: err_detail = "Unknown error"; break;
            }
            result.error = "Network error: " + err_detail;
            spdlog::error("Login failed: {} (httplib error: {})", result.error, static_cast<int>(err));
            return result;
        }

        if (res->status == 200) {
            auto j = json::parse(res->body);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                jwt_token_ = j.value("token", "");

                if (j.contains("user")) {
                    auto& user = j["user"];
                    user_info_.id = user.value("id", user.value("_id", ""));
                    user_info_.email = user.value("email", "");
                    user_info_.username = user.value("username", "");
                    user_info_.name = user.value("name", "");
                    user_info_.role = user.value("role", "user");

                }
            }

            result.success = true;
            result.user_info = user_info_;
            remembered_email_ = user_info_.email;
            spdlog::info("Login successful for user: {}", user_info_.email);

        } else {
            // Handle error responses
            try {
                auto j = json::parse(res->body);
                result.error = j.value("error", j.value("message", "Unknown error"));
            } catch (...) {
                switch (res->status) {
                    case 401: result.error = "Invalid email or password"; break;
                    case 403: result.error = "Account suspended"; break;
                    case 404: result.error = "User not found"; break;
                    case 429: result.error = "Too many attempts. Please wait."; break;
                    default: result.error = "Server error (" + std::to_string(res->status) + ")";
                }
            }
            result.http_status = res->status;
            spdlog::error("Login failed: {} (HTTP {})", result.error, res->status);
        }

    } catch (const std::exception& e) {
        result.error = std::string("Connection error: ") + e.what();
        spdlog::error("Login exception: {}", e.what());
    }

    return result;
}

bool AuthManager::FetchUserProfile() {
    std::string jwt;
    std::string user_id;
    std::string base_url;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        jwt = jwt_token_;
        user_id = user_info_.id;
        base_url = api_base_url_;
    }

    if (jwt.empty() || user_id.empty()) {
        return false;
    }

    try {
        // Parse URL (same as DoLogin)
        std::string host = base_url;
        std::string port = "80";
        const bool https = host.find("https://") == 0;

        if (https) {
            host = host.substr(8);
            port = "443";
        } else if (host.find("http://") == 0) {
            host = host.substr(7);
        }

        auto colon_pos = host.find(':');
        auto slash_pos = host.find('/');
        if (colon_pos != std::string::npos) {
            if (slash_pos != std::string::npos) {
                port = host.substr(colon_pos + 1, slash_pos - colon_pos - 1);
                host = host.substr(0, colon_pos);
            } else {
                port = host.substr(colon_pos + 1);
                host = host.substr(0, colon_pos);
            }
        } else if (slash_pos != std::string::npos) {
            host = host.substr(0, slash_pos);
        }

        // The scheme decides TLS: this call used plain HTTP even for an
        // https:// service (TOFIX168)
        httplib::Client client((https ? "https://" : "http://") + host + ":" + port);
        cyxwiz::protocol::TrustServer(client);
        client.set_connection_timeout(10);
        client.set_read_timeout(30);

        httplib::Headers headers = {
            {"Authorization", "Bearer " + jwt}
        };

        auto res = client.Get(("/api/users/" + user_id).c_str(), headers);
        last_profile_status_ = res ? res->status : 0;

        if (res && res->status == 200) {
            auto j = json::parse(res->body);

            std::lock_guard<std::mutex> lock(mutex_);
            user_info_.email = j.value("email", user_info_.email);
            user_info_.username = j.value("username", user_info_.username);
            user_info_.name = j.value("name", user_info_.name);
            user_info_.role = j.value("role", user_info_.role);

            spdlog::info("User profile fetched: {} ({})", user_info_.username, user_info_.email);
            return true;
        }
    } catch (const std::exception& e) {
        spdlog::error("Failed to fetch user profile: {}", e.what());
    }

    return false;
}

void AuthManager::Logout() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        jwt_token_.clear();
        user_info_ = UserInfo{};
    }

    ClearSavedSession();
    SetState(AuthState::Offline);
    spdlog::info("User logged out");
}

bool AuthManager::RefreshJwtToken() {
    std::string jwt;
    std::string base_url;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        jwt = jwt_token_;
        base_url = api_base_url_;
    }
    if (jwt.empty()) return false;

    const auto answer = RenewByToken(base_url, jwt);
    if (!answer.Done()) {
        spdlog::warn("The sign-in was not refreshed: {}", answer.error);
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        jwt_token_ = answer.token;
    }
    SaveSession();
    spdlog::info("Sign-in token refreshed");
    return true;
}

std::string AuthManager::GetTokenStoragePath() const {
    const std::filesystem::path folder = NodeUserDir();
    if (folder.empty()) return "auth.json";
    return (folder / "auth.json").string();
}

bool AuthManager::LoadSavedSession() {
    try {
        std::string path = GetTokenStoragePath();
        json j;
        {
            // Closed before ClearSavedSession below: Windows refuses to
            // delete a file that is still open.
            std::ifstream file(path);
            if (!file.is_open()) {
                return false;
            }
            file >> j;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            jwt_token_ = j.value("jwt_token", "");
            user_info_.id = j.value("user_id", "");
            remembered_email_ = j.value("email", "");
        }

        if (!jwt_token_.empty()) {
            // Try to fetch user profile to verify token is still valid
            if (FetchUserProfile()) {
                SetState(AuthState::Authenticated);
                spdlog::info("Restored saved session for user: {}", user_info_.email);
                return true;
            } else if (last_profile_status_ == 0 || last_profile_status_ >= 500) {
                // No verdict: the service did not answer. The session stays for
                // the next start; the user may sign in again meanwhile.
                spdlog::warn("Could not verify the saved session (service answered {}); kept", last_profile_status_);
            } else {
                spdlog::warn("Saved session token is invalid or expired (HTTP {})", last_profile_status_);
                ClearSavedSession();
                last_session_expired_ = true;
                RememberEmailOnly();
            }
        }
    } catch (const std::exception& e) {
        spdlog::error("Failed to load saved session: {}", e.what());
    }

    return false;
}

bool AuthManager::SaveSession() {
    try {
        std::string path = GetTokenStoragePath();

        json j;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            j["jwt_token"] = jwt_token_;
            j["user_id"] = user_info_.id;
            j["email"] = user_info_.email;
            j["remember_me"] = true;

            // Get current timestamp
            auto now = std::chrono::system_clock::now();
            auto time = std::chrono::system_clock::to_time_t(now);
            char buf[32];
            std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&time));
            j["last_login"] = buf;
        }

        if (const auto error = core::WriteSecretFile(path, j.dump(2)); !error.empty()) {
            spdlog::error("Failed to save session: {}", error);
            return false;
        }
        spdlog::debug("Session saved to {}", path);
        return true;
    } catch (const std::exception& e) {
        spdlog::error("Failed to save session: {}", e.what());
        return false;
    }
}

void AuthManager::ClearSavedSession() {
    try {
        std::string path = GetTokenStoragePath();
        std::filesystem::remove(path);
        spdlog::debug("Cleared saved session");
    } catch (const std::exception& e) {
        spdlog::error("Failed to clear saved session: {}", e.what());
    }
}

void AuthManager::RememberEmailOnly() {
    std::string email;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        email = remembered_email_;
    }
    if (email.empty()) return;
    try {
        json j;
        j["email"] = email;
        const auto error = core::WriteSecretFile(GetTokenStoragePath(), j.dump(2));
        if (!error.empty()) spdlog::warn("Could not keep the sign-in email: {}", error);
    } catch (const std::exception& e) {
        spdlog::warn("Could not keep the sign-in email: {}", e.what());
    }
}

std::string AuthManager::GetRememberedEmail() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return remembered_email_;
}

bool AuthManager::LastSessionExpired() const { return last_session_expired_; }

int AuthManager::HttpGet(const std::string& url, std::string* body) {
    try {
        std::string host = url;
        bool use_ssl = false;
        int port = 80;
        if (host.rfind("https://", 0) == 0) {
            host = host.substr(8);
            use_ssl = true;
            port = 443;
        } else if (host.rfind("http://", 0) == 0) {
            host = host.substr(7);
        }
        std::string path = "/";
        const auto slash = host.find('/');
        if (slash != std::string::npos) {
            path = host.substr(slash);
            host = host.substr(0, slash);
        }
        const auto colon = host.find(':');
        if (colon != std::string::npos) {
            port = std::stoi(host.substr(colon + 1));
            host = host.substr(0, colon);
        }
        if (host.empty()) return 0;
        httplib::Result res;
        if (use_ssl) {
            httplib::SSLClient client(host, port);
            cyxwiz::protocol::TrustServer(client);
            client.set_connection_timeout(3);
            client.set_read_timeout(3);
            res = client.Get(path);
        } else {
            httplib::Client client(host, port);
            client.set_connection_timeout(3);
            client.set_read_timeout(3);
            res = client.Get(path);
        }
        if (!res) return 0;
        if (body) *body = res->body;
        return res->status;
    } catch (const std::exception& e) {
        spdlog::debug("GET {} failed: {}", url, e.what());
        return 0;
    }
}

void AuthManager::OpenWebsite(const std::string& url_text) {
    const char* url = url_text.c_str();

#ifdef _WIN32
    ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL);
#else
    // The URL goes to the shell inside single quotes: refuse one that holds a quote
    if (url_text.find('\'') != std::string::npos) {
        spdlog::warn("Not opening a URL with a quote in it: {}", url_text);
        return;
    }
#ifdef __APPLE__
    const std::string cmd = std::string("open '") + url + "'";
#else
    const std::string cmd = std::string("xdg-open '") + url + "'";
#endif
    if (std::system(cmd.c_str()) != 0) {
        spdlog::warn("Could not open {} in the browser", url_text);
        return;
    }
#endif

    spdlog::info("Opened {} in the browser", url_text);
}

const char* AuthStateToString(AuthState state) {
    switch (state) {
        case AuthState::Offline:       return "Offline";
        case AuthState::LoggingIn:     return "Logging In";
        case AuthState::Authenticated: return "Authenticated";
        default:                       return "Unknown";
    }
}

} // namespace cyxwiz::servernode::auth
