// ticket_key.h - keys and tickets as the central server makes them, for the tests of the node
#pragma once

#include <jwt-cpp/jwt.h>
#include <jwt-cpp/traits/nlohmann-json/traits.h>
#include <openssl/evp.h>
#include <openssl/pem.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

// An Ed25519 key pair, new for each run
struct TicketKey {
    std::string signs;   // the server's half (PEM)
    std::string checks;  // the nodes' half

    TicketKey() {
        const std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key(EVP_PKEY_Q_keygen(nullptr, nullptr, "ED25519"),
                                                                      &EVP_PKEY_free);
        if (!key) throw std::runtime_error("no Ed25519 key");
        signs = Pem([&](BIO* out) { return PEM_write_bio_PrivateKey(out, key.get(), nullptr, nullptr, 0, nullptr, nullptr); });
        checks = Pem([&](BIO* out) { return PEM_write_bio_PUBKEY(out, key.get()); });
    }

private:
    template <class Write>
    static std::string Pem(Write write) {
        const std::unique_ptr<BIO, decltype(&BIO_free)> out(BIO_new(BIO_s_mem()), &BIO_free);
        if (!out || write(out.get()) != 1) throw std::runtime_error("a key that cannot be written");
        char* text = nullptr;
        const long size = BIO_get_mem_data(out.get(), &text);
        return std::string(text, static_cast<std::size_t>(size));
    }
};

// A ticket for a reservation that began now, not signed yet
inline auto Ticket(const std::string& job_id, const std::string& node_id, std::chrono::seconds valid_for = std::chrono::hours(1)) {
    using traits = jwt::traits::nlohmann_json;
    const auto now = std::chrono::system_clock::now();
    const auto until = std::chrono::duration_cast<std::chrono::seconds>((now + valid_for).time_since_epoch()).count();
    return jwt::create<traits>()
        .set_issuer("CyxWiz-Central-Server")
        .set_subject("test_user")
        .set_issued_at(now)
        .set_expires_at(now + valid_for)
        .set_payload_claim("job_id", job_id)
        .set_payload_claim("node_id", node_id)
        .set_payload_claim("reservation_id", job_id)
        .set_payload_claim("reservation_expires", jwt::basic_claim<traits>(static_cast<std::int64_t>(until)));
}

inline jwt::algorithm::ed25519 SignedWith(const TicketKey& key) { return jwt::algorithm::ed25519("", key.signs); }
