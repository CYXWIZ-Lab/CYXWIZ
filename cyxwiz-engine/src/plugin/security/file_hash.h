#pragma once

// File hashing for the plugin loader: a library's SHA-512 (TweetNaCl's
// crypto_hash) and hex text. The loader keys its private copies of a
// plugin's libraries by them. Plugin trust is the installed add-ons' signed
// pack inventory (backend_pack_verifier), not a field of plugin.json.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::plugin::security {

// SHA-512 of a file's contents; empty when the file cannot be read.
std::vector<uint8_t> HashFile(const std::filesystem::path& path);

// Lower-case hex of the bytes.
std::string ToHex(const uint8_t* data, size_t len);

} // namespace cyxwiz::plugin::security
