// Who gets in at the node's port for Engines: only whoever the central server gave a ticket.
#include "auth/p2p_jwt_validator.h"
#include "ticket_key.h"

#include <catch2/catch_test_macros.hpp>

#include <string>

using cyxwiz::P2PJwtValidator;

namespace {

// The ticket with another middle part, and the signature it had
std::string Changed(const std::string& ticket, const std::string& payload) {
    const auto first = ticket.find('.');
    const auto second = ticket.find('.', first + 1);
    const auto text = jwt::base::trim<jwt::alphabet::base64url>(jwt::base::encode<jwt::alphabet::base64url>(payload));
    return ticket.substr(0, first + 1) + text + ticket.substr(second);
}

}  // namespace

TEST_CASE("A ticket of the central server says who reserved this node until when", "[tickets]") {
    const TicketKey server;
    P2PJwtValidator tickets;
    tickets.SetKeys({server.checks});
    const auto claims = tickets.ValidateForJob(Ticket("job_1", "node_1").sign(SignedWith(server)), "job_1", "node_1");
    REQUIRE(claims);
    CHECK(claims->sub == "test_user");
    CHECK(claims->job_id == "job_1");
    CHECK(claims->node_id == "node_1");
    CHECK(claims->reservation_id == "job_1");
    CHECK(claims->reservation_expires == claims->exp);
    CHECK(claims->exp - claims->iat == 3600);
}

TEST_CASE("Nobody else makes a ticket", "[tickets]") {
    const TicketKey server, stranger;
    P2PJwtValidator tickets;
    tickets.SetKeys({server.checks});
    const auto good = Ticket("job_1", "node_1").sign(SignedWith(server));
    REQUIRE(tickets.ValidateToken(good));

    SECTION("with a key of their own") {
        CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1").sign(SignedWith(stranger))));
    }
    SECTION("with what every node knows") {  // the public key as the secret of another way to sign
        CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1").sign(jwt::algorithm::hs256{server.checks})));
    }
    SECTION("without signing it") {
        CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1").sign(jwt::algorithm::none{})));
    }
    SECTION("out of another one") {
        auto payload = jwt::decode<jwt::traits::nlohmann_json>(good).get_payload();
        const auto at = payload.find("test_user");
        REQUIRE(at != std::string::npos);
        payload.replace(at, 9, "some_body");
        CHECK_FALSE(tickets.ValidateToken(Changed(good, payload)));
    }
}

TEST_CASE("A ticket that says too little, or is over, counts for nothing", "[tickets]") {
    const TicketKey server;
    P2PJwtValidator tickets;
    tickets.SetKeys({server.checks});
    const auto signs = SignedWith(server);
    CHECK_FALSE(tickets.ValidateToken(""));
    CHECK_FALSE(tickets.ValidateToken("not.a.ticket"));
    CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1", std::chrono::seconds(-1)).sign(signs)));
    CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1").set_issuer("Somebody").sign(signs)));

    const auto now = std::chrono::system_clock::now();
    const auto bare = [&] {
        return jwt::create<jwt::traits::nlohmann_json>()
            .set_issuer("CyxWiz-Central-Server")
            .set_subject("test_user")
            .set_issued_at(now)
            .set_payload_claim("job_id", std::string("job_1"))
            .set_payload_claim("node_id", std::string("node_1"));
    };
    CHECK_FALSE(tickets.ValidateToken(bare().set_expires_at(now + std::chrono::hours(1)).sign(signs)));  // no reservation
    CHECK_FALSE(tickets.ValidateToken(bare()
                                          .set_payload_claim("reservation_id", std::string("job_1"))
                                          .set_payload_claim("reservation_expires",
                                                             jwt::basic_claim<jwt::traits::nlohmann_json>(std::int64_t{4102444800}))
                                          .sign(signs)));  // no end

    // Made by a server whose clock is a little before this node's, or far before it
    CHECK(tickets.ValidateToken(Ticket("job_1", "node_1").set_issued_at(now + std::chrono::seconds(60)).sign(signs)));
    CHECK_FALSE(tickets.ValidateToken(Ticket("job_1", "node_1").set_issued_at(now + std::chrono::seconds(600)).sign(signs)));

    // For another job or another node
    const auto good = Ticket("job_1", "node_1").sign(signs);
    CHECK(tickets.ValidateForJob(good, "job_1", "node_1"));
    CHECK_FALSE(tickets.ValidateForJob(good, "job_2", "node_1"));
    CHECK_FALSE(tickets.ValidateForJob(good, "job_1", "node_2"));

    // Far too long, though the server signed it
    CHECK(tickets.ValidateToken(Ticket(std::string(2000, 'j'), "node_1").sign(signs)));
    CHECK_FALSE(tickets.ValidateToken(Ticket(std::string(9000, 'j'), "node_1").sign(signs)));
}

TEST_CASE("The keys that the server named last are the ones that count", "[tickets]") {
    const TicketKey before, after;
    P2PJwtValidator tickets;
    const auto old_ticket = Ticket("job_1", "node_1").sign(SignedWith(before));
    const auto new_ticket = Ticket("job_1", "node_1").sign(SignedWith(after));
    CHECK_FALSE(tickets.ValidateToken(old_ticket));  // the node has not registered yet
    tickets.SetKeys({before.checks});
    CHECK(tickets.ValidateToken(old_ticket));
    CHECK_FALSE(tickets.ValidateToken(new_ticket));
    tickets.SetKeys({before.checks, after.checks});
    CHECK(tickets.ValidateToken(old_ticket));
    CHECK(tickets.ValidateToken(new_ticket));
    tickets.SetKeys({after.checks});
    CHECK_FALSE(tickets.ValidateToken(old_ticket));
    CHECK(tickets.ValidateToken(new_ticket));
    tickets.SetKeys({"no key at all", after.checks});
    CHECK(tickets.ValidateToken(new_ticket));
    tickets.SetKeys({});
    CHECK_FALSE(tickets.ValidateToken(new_ticket));
}
