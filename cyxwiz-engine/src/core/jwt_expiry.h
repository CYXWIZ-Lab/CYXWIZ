#pragma once

// What a sign-in token (JWT) says, read without verifying it: clients use it to
// refresh before the central server starts refusing the token (TOFIX136 E2), and
// the server node to tell whose sign-in it got. Shared by the Engine and the node.

#include <nlohmann/json.hpp>

#include <string>

namespace cyxwiz {

// The token's claims; null when they cannot be read.
inline nlohmann::json JwtClaims(const std::string& token) {
    // header.payload.signature; the payload is base64url JSON without padding.
    const auto first = token.find('.');
    const auto second = first == std::string::npos ? std::string::npos : token.find('.', first + 1);
    if (second == std::string::npos) return nullptr;
    static const std::string kAlphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string decoded;
    int value = 0;
    int bits = -8;
    for (std::size_t i = first + 1; i < second; ++i) {
        const auto index = kAlphabet.find(token[i]);
        if (index == std::string::npos) return nullptr;
        value = (value << 6) + static_cast<int>(index);
        bits += 6;
        if (bits >= 0) {
            decoded.push_back(static_cast<char>((value >> bits) & 0xFF));
            bits -= 8;
        }
    }
    const auto claims = nlohmann::json::parse(decoded, nullptr, false);
    return claims.is_object() ? claims : nlohmann::json(nullptr);
}

// Unix seconds of a claim that is a time; 0 when it cannot be read.
inline long long JwtTime(const std::string& token, const char* claim) {
    const auto claims = JwtClaims(token);
    const auto time = claims.is_object() ? claims.find(claim) : claims.end();
    return time != claims.end() && time->is_number() ? time->get<long long>() : 0;
}

// When the token ends ("exp").
inline long long JwtExpiry(const std::string& token) { return JwtTime(token, "exp"); }

// The account the token belongs to ("sub"); empty when it cannot be read.
inline std::string JwtSubject(const std::string& token) {
    const auto claims = JwtClaims(token);
    const auto sub = claims.is_object() ? claims.find("sub") : claims.end();
    return sub != claims.end() && sub->is_string() ? sub->get<std::string>() : std::string();
}

// Clients refresh their token when less than this remains.
inline constexpr long long kJwtRefreshBeforeSeconds = 2 * 60 * 60;

}  // namespace cyxwiz
