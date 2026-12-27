// auth_manager.h - Authentication manager for CyxWiz API
#pragma once

#include <atomic>
#include <future>
#include <mutex>
#include <string>

namespace cyxwiz::servernode::auth {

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
    int http_status = 0;  // the service's answer on failure; 0 = no answer
    UserInfo user_info;
};

// Authentication manager - singleton for handling CyxWiz API auth
class AuthManager {
public:
    static AuthManager& Instance();

    // Prevent copying
    AuthManager(const AuthManager&) = delete;
    AuthManager& operator=(const AuthManager&) = delete;

    // Configuration
    void SetApiBaseUrl(const std::string& url);
    std::string GetApiBaseUrl() const;

    // Login methods
    std::future<AuthResult> LoginWithEmail(const std::string& email, const std::string& password);
    // How often a password was taken since the start, on whichever screen. A
    // session restored from the last run does not count.
    int SignIns() const { return sign_ins_; }

    // Logout
    void Logout();

    // Token management
    bool IsAuthenticated() const;
    std::string GetJwtToken() const;
    UserInfo GetUserInfo() const;

    // A fresh sign-in token from /api/auth/refresh (the daemon refreshes its
    // own copy; this keeps the GUI's session current).
    bool RefreshJwtToken();

    // Persistence
    bool LoadSavedSession();
    bool SaveSession();
    void ClearSavedSession();
    // Keeps only the email in the session file after a sign-out or expiry.
    void RememberEmailOnly();

    // Open registration page in browser
    // Opens a web page in the user's browser (the sign-in service's website).
    static void OpenWebsite(const std::string& url);

    // GET a URL (http or https, certificates checked; 3 s): the status, 0
    // when nothing answered. The server address probe uses it (TOFIX168).
    static int HttpGet(const std::string& url, std::string* body);

    // The email of the last sign-in, kept even when the session expired.
    std::string GetRememberedEmail() const;
    // True when a saved session existed at startup but was no longer accepted.
    bool LastSessionExpired() const;

private:
    AuthManager();
    ~AuthManager();

    void SetState(AuthState state);

    // HTTP request helpers
    AuthResult DoLogin(const std::string& endpoint, const std::string& json_body);
    bool FetchUserProfile();

    // Token storage path
    std::string GetTokenStoragePath() const;

    // State
    mutable std::mutex mutex_;
    AuthState state_ = AuthState::Offline;
    std::string api_base_url_ = "http://127.0.0.1:3002/api";
    std::string jwt_token_;
    std::atomic<int> sign_ins_{0};
    UserInfo user_info_;
    std::string remembered_email_;
    bool last_session_expired_ = false;
    int last_profile_status_ = 0;  // the service's answer to the last profile fetch; 0 = none
};

// Helper to get auth state as string
const char* AuthStateToString(AuthState state);

} // namespace cyxwiz::servernode::auth
