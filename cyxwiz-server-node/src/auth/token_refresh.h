#pragma once

// The calls to the sign-in service that need no window. Renewing the sign-in
// (TOFIX136 E2) is used by the GUI (AuthManager) and the daemon (NodeClient),
// which keeps its own copy of the token for days.

#include <optional>
#include <string>

namespace cyxwiz::servernode::auth {

// `api_base_url` like "http://127.0.0.1:3002/api". nullopt on any failure.
std::optional<std::string> RefreshTokenWithApi(const std::string& api_base_url, const std::string& token);

struct PasswordAnswer {
    std::string token;    // empty: not signed in
    int http_status = 0;  // 0: no answer
    std::string error;    // the service's own words
};
PasswordAnswer SignInWithApi(const std::string& api_base_url, const std::string& email, const std::string& password);

}  // namespace cyxwiz::servernode::auth
