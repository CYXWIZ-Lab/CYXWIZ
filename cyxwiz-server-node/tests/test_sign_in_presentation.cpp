// Why there was no sign-in, in words that say what happened and what to do next
// (the service's raw text never shows), and the typed address of a server.
#include "core/sign_in_presentation.h"

#include <catch2/catch_test_macros.hpp>

using namespace cyxwiz::servernode::core;

namespace {
SignInRefusal Refusal(int http_status, const std::string& text) {
    return RefusalOf(http_status, text, "http://127.0.0.1:3002/api");
}
}  // namespace

TEST_CASE("sign-in errors: what happened and what to do", "[sign-in]") {
    SECTION("service unreachable") {
        const auto refusal = Refusal(0, "Network error: Read error");
        CHECK(refusal.title == "Can't reach the CyxWiz service at 127.0.0.1:3002");
        CHECK(refusal.body == "Check that the service is running and that this address is right.");
        CHECK(refusal.title.find("Read error") == std::string::npos);  // raw text never shows
        CHECK(refusal.log_line == "Sign-in: service unreachable: Network error: Read error");
    }
    SECTION("wrong password") {
        const auto refusal = Refusal(401, "Invalid email or password");
        CHECK(refusal.title == "That password doesn't match this email");
        CHECK(refusal.body == "Try again, or reset it on the website.");
        CHECK(refusal.log_line == "Sign-in: wrong password (HTTP 401): Invalid email or password");
    }
    SECTION("no account offers to create one") {
        for (const auto& refusal : {Refusal(401, "No account with that email"), Refusal(404, "User not found")}) {
            CHECK(refusal.title == "No account with that email");
            CHECK(refusal.body == "Check the spelling, or create an account on the website.");
        }
    }
    SECTION("service error names the HTTP status") {
        const auto refusal = Refusal(500, "Database error: pool timed out");
        CHECK(refusal.title == "The CyxWiz service had a problem (HTTP 500)");
        CHECK(refusal.body == "Try again in a moment. If it keeps happening, the node's log has the details.");
        CHECK(Refusal(503, "").title == "The CyxWiz service had a problem (HTTP 503)");
    }
    SECTION("the rest") {
        CHECK(Refusal(429, "Too many attempts. Please wait.").title == "Too many sign-in attempts");
        CHECK(Refusal(403, "Account suspended").title == "This account is suspended");
        CHECK(Refusal(418, "I'm a teapot").title == "Couldn't sign in");
        CHECK(Refusal(200, "").title == "Couldn't sign in");  // an answer without a sign-in in it
        CHECK(Refusal(0, "").title == "Couldn't sign in");
    }
}

TEST_CASE("service address: host shown, website derived", "[sign-in]") {
    CHECK(ServiceHost("http://127.0.0.1:3002/api") == "127.0.0.1:3002");
    CHECK(ServiceHost("https://cyxwiz.com/api") == "cyxwiz.com");
    CHECK(ServiceHost("https://cyxwiz.com:443/api") == "cyxwiz.com");
    CHECK(ServiceHost("http://192.168.10.16:3002/api") == "192.168.10.16:3002");
    CHECK(ServiceHost("  http://192.168.10.16:3002/api \n") == "192.168.10.16:3002");
    CHECK(WebsiteOf("https://cyxwiz.com/api") == "https://cyxwiz.com");
    CHECK(WebsiteOf("http://127.0.0.1:3002/api") == "http://127.0.0.1:3002");
    CHECK(WebsiteOf("") == "");
}

TEST_CASE("change the CyxWiz server", "[sign-in]") {
    using cyxwiz::protocol::ServerReach;
    using cyxwiz::protocol::ServiceReach;
    ServerReach up;
    up.central = up.api = ServiceReach::Reachable;

    const auto front = ShowTypedServer("http://localhost:8000", up);
    REQUIRE(front.view.rows.size() == 2);  // a node: central and sign-in
    CHECK(front.view.rows[0].name == "Central server");
    CHECK(front.view.rows[0].address == "localhost:8000");
    CHECK(front.view.rows[0].reach == ServiceReach::Reachable);
    CHECK(front.view.rows[1].address == "http://localhost:8000/api");
    CHECK(front.view.kind_line.find("front door without TLS") != std::string::npos);
    CHECK(front.view.usable);
    CHECK(front.problem.empty());

    const auto bad = ShowTypedServer("192.168.10.20:8000", up);
    CHECK_FALSE(bad.view.usable);
    CHECK(bad.view.rows.empty());  // no reach claim for an address that can't be used
    CHECK(bad.problem.find("can't be used") != std::string::npos);

    const auto blank = ShowTypedServer("  ", up);
    CHECK_FALSE(blank.view.usable);
    CHECK(blank.problem == "Enter the server address, for example http://localhost:8000.");

    const auto three = ShowTypedServer("192.168.10.20", ServerReach{});
    CHECK(three.view.usable);
    CHECK(three.view.rows[0].address == "192.168.10.20:50051");
    CHECK(three.view.rows[1].address == "http://192.168.10.20:3002/api");
    CHECK(three.view.rows[0].reach == ServiceReach::NotChecked);
}
