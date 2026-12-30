// auth_client.h - Authentication client for CyxWiz Engine
#pragma once

#include <string>
#include <cstdint>
#include <optional>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>

namespace cyxwiz::auth {

// Authentication states
enum class AuthState {
    Offline,         // Not authenticated
    LoggingIn,       // Login request in progress
    Authenticated    // JWT received
};

// User information retrieved after login
struct UserInfo {
    std::string id;
    std::string email;
    std::string username;
    std::string name;
    std::string role;  // "user", "pro", "admin"
};

// Login result
struct AuthResult {
    bool success = false;
    std::string error;
    UserInfo user_info;
};

// The answer to "whose email is this?"
struct UserLookup {
    int status = 0;        // HTTP status; 0: nothing answered
    std::string id;        // the account, with status 200
    std::string username;
    std::string error;     // the server's sentence, when it gave one
};

// Authentication client - singleton for handling CyxWiz API auth
class AuthClient {
public:
    static AuthClient& Instance();

    // Prevent copying
    AuthClient(const AuthClient&) = delete;
    AuthClient& operator=(const AuthClient&) = delete;

    // Configuration
    void SetApiBaseUrl(const std::string& url);
    std::string GetApiBaseUrl() const;

    // Login methods
    std::future<AuthResult> LoginWithEmail(const std::string& email, const std::string& password);

    // Logout
    void Logout();

    // Token management
    bool IsAuthenticated() const;
    std::string GetJwtToken() const;
    UserInfo GetUserInfo() const;
    AuthState GetState() const;

    // Token refresh: a fresh token from /api/auth/refresh. A background
    // thread calls it when less than kJwtRefreshBeforeSeconds remain, so the
    // central server (which refuses expired tokens) keeps accepting us.
    bool RefreshJwtToken();

    // The account behind an exact email address, to share data with it
    // (POST /api/users/find with the signed-in token). Blocks: call it off the
    // GUI thread.
    UserLookup FindUserByEmail(const std::string& email) const;

    // Persistence
    bool LoadSavedSession();
    bool SaveSession();
    void ClearSavedSession();

    // Callbacks
    using AuthStateCallback = std::function<void(AuthState)>;
    void SetOnAuthStateChanged(AuthStateCallback callback);

    // Open registration page in browser
    static void OpenRegistrationPage();

    // GET a URL (http or https, certificates checked) with a short timeout:
    // the status, 0 when nothing answered. The server address probe uses it.
    static int HttpGet(const std::string& url, std::string* body);

private:
    AuthClient();
    ~AuthClient();

    friend struct AuthClientTestAccess;
    bool RefreshCurrentSession(bool scheduled);
    void LogoutIfCurrent(std::optional<std::uint64_t> expected);
    bool SaveSessionLocked();
    void ClearSavedSessionLocked();

    // HTTP request helpers
    AuthResult DoLogin(const std::string& url, std::uint64_t revision, const std::string& json_body);
    void RefreshLoop();

    // Token storage path
    std::string GetTokenStoragePath() const;

    // State
    mutable std::mutex mutex_;
    std::uint64_t revision_ = 0;
    AuthState state_ = AuthState::Offline;
    std::string api_base_url_ = "http://127.0.0.1:3002/api";
    std::string jwt_token_;
    UserInfo user_info_;
    AuthStateCallback on_state_changed_;

    std::thread refresher_;
    std::mutex refresher_mutex_;
    std::condition_variable refresher_cv_;
    bool stop_refresher_ = false;
};

// Helper to get auth state as string
const char* AuthStateToString(AuthState state);

} // namespace cyxwiz::auth
