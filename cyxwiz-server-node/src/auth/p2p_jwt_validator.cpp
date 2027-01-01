#include "p2p_jwt_validator.h"

#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <utility>

namespace cyxwiz {

namespace {

using jwt_traits = jwt::traits::nlohmann_json;

// A ticket has some 600 characters. What is much longer is none, and is not looked at.
constexpr std::size_t kLongestTicket = 8 * 1024;

int64_t UnixSeconds(const jwt::date& date) {
    return std::chrono::duration_cast<std::chrono::seconds>(date.time_since_epoch()).count();
}

// Throws when the ticket is not signed with `key`, is over, or lacks something
P2PAuthClaims Read(const jwt::decoded_jwt<jwt_traits>& ticket, const std::string& key) {
    jwt::verify<jwt_traits>(jwt::default_clock{})
        .allow_algorithm(jwt::algorithm::ed25519{key})
        .with_issuer("CyxWiz-Central-Server")
        .issued_at_leeway(kClocksApart)
        .verify(ticket);
    P2PAuthClaims claims;
    claims.sub = ticket.get_subject();
    claims.iss = ticket.get_issuer();
    claims.job_id = ticket.get_payload_claim("job_id").as_string();
    claims.node_id = ticket.get_payload_claim("node_id").as_string();
    // The node reports the reservation's end under its id, and enforces its end time (TOFIX118 gap 2)
    claims.reservation_id = ticket.get_payload_claim("reservation_id").as_string();
    claims.reservation_expires = ticket.get_payload_claim("reservation_expires").as_integer();
    claims.exp = UnixSeconds(ticket.get_expires_at());  // throws without one: no ticket is for ever
    claims.iat = UnixSeconds(ticket.get_issued_at());
    return claims;
}

}  // namespace

void P2PJwtValidator::SetKeys(std::vector<std::string> keys) {
    std::lock_guard<std::mutex> lock(mutex_);
    keys_ = std::move(keys);
}

std::optional<P2PAuthClaims> P2PJwtValidator::ValidateToken(const std::string& token) const {
    std::vector<std::string> keys;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        keys = keys_;
    }
    std::string why = "this node has no key of the central server yet";
    if (token.empty() || token.size() > kLongestTicket) {
        why = "it is none";
    } else if (!keys.empty()) {
        try {
            const auto ticket = jwt::decode<jwt_traits>(token);
            for (const auto& key : keys) {
                try {
                    return Read(ticket, key);
                } catch (const std::exception& e) {
                    why = e.what();
                }
            }
        } catch (const std::exception& e) {
            why = e.what();
        }
    }
    spdlog::warn("Ticket refused: {}", why);
    return std::nullopt;
}

std::optional<P2PAuthClaims> P2PJwtValidator::ValidateForJob(const std::string& token,
                                                             const std::string& expected_job_id,
                                                             const std::string& expected_node_id) const {
    auto claims = ValidateToken(token);
    if (!claims) return std::nullopt;
    if (claims->job_id != expected_job_id) {
        spdlog::warn("Ticket refused: it is for job '{}'", claims->job_id);
        return std::nullopt;
    }
    if (claims->node_id != expected_node_id) {
        spdlog::warn("Ticket refused: it is for node '{}', this is '{}'", claims->node_id, expected_node_id);
        return std::nullopt;
    }
    spdlog::info("Ticket accepted for job {} of user {}", expected_job_id, claims->sub);
    return claims;
}

}  // namespace cyxwiz
