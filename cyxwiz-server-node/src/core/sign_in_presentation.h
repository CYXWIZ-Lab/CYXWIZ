// sign_in_presentation.h - why an accounts service gave no sign-in, in words for the
// owner, and the address of a CyxWiz server as somebody types it. The node answers
// with these words, so its commands and its window say the same.
#pragma once

#include "common/server_address_view.h"

#include <string>

namespace cyxwiz::servernode::core {

// The service's own text never shows; it is for the log.
struct SignInRefusal {
    std::string title;     // what happened
    std::string body;      // what to do about it
    std::string log_line;
};
// `http_status` 0: there was no answer
SignInRefusal RefusalOf(int http_status, const std::string& error_text, const std::string& service_url);

// "http://127.0.0.1:3002/api" -> "127.0.0.1:3002"; "https://cyxwiz.com/api" -> "cyxwiz.com".
std::string ServiceHost(const std::string& api_url);

// The website behind an API address: "https://cyxwiz.com/api" -> "https://cyxwiz.com".
std::string WebsiteOf(const std::string& api_url);

// The address of another server, while it is typed: what kind it is and the services
// behind it, or why it cannot be used.
struct TypedServer {
    cyxwiz::protocol::ServerAddressView view;
    std::string problem;
};
TypedServer ShowTypedServer(const std::string& address, const cyxwiz::protocol::ServerReach& reach);

}  // namespace cyxwiz::servernode::core
