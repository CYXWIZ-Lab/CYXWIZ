#pragma once

// Checks the tickets that Engines show this node.
//
// The central server signs a ticket for each reservation (its auth/ticket.rs): who reserved which
// node until when. This node has only the server's public key, which it gets when it registers: that
// checks a ticket and cannot make one.

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct P2PAuthClaims {
    std::string sub;       // the account that reserved
    std::string job_id;    // the reservation's first job
    std::string node_id;
    std::string reservation_id;
    int64_t reservation_expires = 0;  // when the reservation ends (Unix time)
    int64_t exp = 0;                  // when the ticket does
    int64_t iat = 0;                  // when the reservation was made
    std::string iss;       // "CyxWiz-Central-Server"
};

// How far the clocks of two machines may differ: the server writes the times in a ticket.
inline constexpr std::int64_t kClocksApart = 120;

class P2PJwtValidator {
public:
    // The server's public keys (Ed25519, PEM) that count from now on. None: every ticket is refused.
    void SetKeys(std::vector<std::string> keys);

    // What the ticket says, when the server signed it and it is not over; else nothing, and the log says why.
    std::optional<P2PAuthClaims> ValidateToken(const std::string& token) const;

    // The same for one job on one node
    std::optional<P2PAuthClaims> ValidateForJob(const std::string& token, const std::string& expected_job_id,
                                                const std::string& expected_node_id) const;

private:
    mutable std::mutex mutex_;
    std::vector<std::string> keys_;
};

}  // namespace cyxwiz
