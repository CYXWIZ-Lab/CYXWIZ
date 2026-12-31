#include "core/sign_in_presentation.h"

#include <algorithm>
#include <cctype>

namespace cyxwiz::servernode::core {

namespace {

std::string Trim(const std::string& text) {
    const auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const auto end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// scheme://host[:port][/path] -> scheme, host:port
struct UrlParts {
    std::string scheme;
    std::string host_port;
};

UrlParts SplitUrl(const std::string& url) {
    UrlParts parts;
    std::string rest = url;
    const auto scheme_end = rest.find("://");
    if (scheme_end != std::string::npos) {
        parts.scheme = Lower(rest.substr(0, scheme_end));
        rest = rest.substr(scheme_end + 3);
    }
    parts.host_port = rest.substr(0, rest.find('/'));
    return parts;
}

SignInRefusal Words(int http_status, const std::string& error_text, const std::string& service_url) {
    const std::string status = http_status > 0 ? " (HTTP " + std::to_string(http_status) + ")" : "";
    const std::string text = Lower(error_text);
    const auto says = [&text](const char* part) { return text.find(part) != std::string::npos; };
    if (http_status == 0 && !text.empty()) {
        return {"Can't reach the CyxWiz service at " + ServiceHost(service_url),
                "Check that the service is running and that this address is right.", "service unreachable"};
    }
    if (http_status == 404 || (http_status == 401 && (says("no account") || says("not found")))) {
        return {"No account with that email", "Check the spelling, or create an account on the website.", "no account"};
    }
    if (http_status == 401) {
        return {"That password doesn't match this email", "Try again, or reset it on the website.", "wrong password"};
    }
    if (http_status == 403) {
        return {"This account is suspended", "Sign-in is not possible until it is restored. Contact support on the website.",
                "account suspended"};
    }
    if (http_status == 429) return {"Too many sign-in attempts", "Wait a minute, then try again.", "too many attempts"};
    if (http_status >= 500) {
        return {"The CyxWiz service had a problem" + status,
                "Try again in a moment. If it keeps happening, the node's log has the details.", "service error"};
    }
    return {"Couldn't sign in", "Try again. The node's log has the details.", "sign-in failed"};
}

}  // namespace

SignInRefusal RefusalOf(int http_status, const std::string& error_text, const std::string& service_url) {
    auto refusal = Words(http_status, error_text, service_url);
    refusal.log_line = "Sign-in: " + refusal.log_line;
    if (http_status > 0) refusal.log_line += " (HTTP " + std::to_string(http_status) + ")";
    if (!error_text.empty()) refusal.log_line += ": " + error_text;
    return refusal;
}

std::string ServiceHost(const std::string& api_url) {
    const auto parts = SplitUrl(Trim(api_url));
    if (parts.host_port.empty()) return Trim(api_url);
    // Default ports are not worth showing.
    const std::string& hp = parts.host_port;
    if (parts.scheme == "https" && hp.size() > 4 && hp.compare(hp.size() - 4, 4, ":443") == 0) {
        return hp.substr(0, hp.size() - 4);
    }
    if (parts.scheme == "http" && hp.size() > 3 && hp.compare(hp.size() - 3, 3, ":80") == 0) {
        return hp.substr(0, hp.size() - 3);
    }
    return hp;
}

std::string WebsiteOf(const std::string& api_url) {
    const auto parts = SplitUrl(Trim(api_url));
    if (parts.host_port.empty()) return {};
    return (parts.scheme.empty() ? std::string("http") : parts.scheme) + "://" + parts.host_port;
}

TypedServer ShowTypedServer(const std::string& address, const cyxwiz::protocol::ServerReach& reach) {
    TypedServer server;
    server.view = cyxwiz::protocol::DescribeServerAddress(address, cyxwiz::protocol::ServiceSet::NodeServices);
    server.problem = server.view.blank ? "Enter the server address, for example http://localhost:8000." : server.view.problem;
    if (server.view.usable) cyxwiz::protocol::ApplyReach(server.view, reach);
    return server;
}

}  // namespace cyxwiz::servernode::core
