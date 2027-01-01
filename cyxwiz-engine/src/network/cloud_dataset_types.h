#pragma once

// What the CyxCloud gateway says about datasets, without gRPC: the client
// (datastream_client.h) fills these and the screens' presentation models read
// them.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace network {

// Trust level enum matching proto definition
enum class TrustLevel {
    Self = 0,       // User's own uploads
    Signed = 1,     // Cryptographically signed
    Verified = 2,   // Hash verified
    Attested = 3,   // TEE/SGX attested
    Untrusted = 4   // Unknown source
};

// Display-friendly dataset info
struct CloudDatasetInfo {
    std::string id;
    std::string name;
    std::string owner_id;     // empty unless it is the caller's own
    std::string description;
    int64_t total_size_bytes = 0;
    int32_t file_count = 0;
    TrustLevel trust_level = TrustLevel::Untrusted;
    int32_t version = 1;
    int64_t created_at = 0;
    int64_t updated_at = 0;
    std::string schema_json;  // told by GetDatasetInfo only: no list has it
    std::vector<uint8_t> content_hash;
    std::string visibility;   // "private" or "public"; empty: an older gateway, which does not say
    std::string license;
    int64_t undo_until = 0;   // Unix time; 0: cannot be made private again, or is not public
    std::string published_by; // username
    int32_t share_count = 0;  // told to the owner only
    bool owned = false;       // the caller's own
    // Told to the owner only; not empty: made from files in the account's Drive.
    // "/": nobody recorded which, and only some of the files may be from there.
    std::string source_path;

    // Computed fields
    std::string GetSizeString() const;
    std::string GetTrustLevelString() const;
    std::string GetCreatedAtString() const;
};

// File info within a dataset
struct CloudFileInfo {
    std::string id;
    std::string path;
    int64_t size_bytes = 0;
    int32_t file_index = 0;
    std::vector<uint8_t> content_hash;
};

// A dataset every account can read
struct PublicDatasetInfo {
    std::string id;
    std::string name;
    std::string version;
    std::string official_url;
    std::string paper_url;
    std::string license;
    std::vector<std::string> verified_by;
    bool cached = false;             // CyxCloud holds the data
    std::string cached_dataset_id;
    std::string description;
    int64_t total_size_bytes = 0;
    int32_t file_count = 0;
    std::string published_by;        // username; empty: the account is gone, or an older gateway
};

// Verification result
struct DatasetVerificationResult {
    std::string dataset_id;
    bool manifest_valid = false;
    bool all_files_valid = false;
    TrustLevel computed_trust_level = TrustLevel::Untrusted;
    std::string message;
    std::string public_match_name;
    double public_match_confidence = 0.0;
};

// One person the owner shares a dataset with
struct DatasetShare {
    std::string id;
    std::string label;                     // what the owner typed: an email
    std::vector<std::string> permissions;  // "read", "stream"
    int64_t created_at = 0;
};

// What the account stores in CyxCloud. Both 0: an older gateway, which does not say.
struct CloudStorage {
    int64_t used_bytes = 0;
    int64_t limit_bytes = 0;
};

// The account's own datasets, then what others share with it. Each part keeps
// its order.
inline void OwnFirst(std::vector<CloudDatasetInfo>& datasets) {
    std::stable_partition(datasets.begin(), datasets.end(), [](const CloudDatasetInfo& d) { return d.owned; });
}

// The datasets the account can read, but not other people's public ones: the
// newest first, and at most kMost. What others share is left out first, and
// then its own come first. From an older gateway, which answers 100 at a time,
// it is the newest kMost, whoever owns them.
struct AccountDatasets {
    static constexpr size_t kMost = 5000;
    std::vector<CloudDatasetInfo> datasets;
    size_t left_out = 0;
    CloudStorage storage;
};

// How one call to CyxCloud (or to the accounts API) ended.
enum class CloudProblem {
    None,
    SignIn,       // no valid sign-in
    Unsupported,  // an older server without this call
    Refused,      // the server said no; its words say why
    Unreachable,  // no answer
    MayBeDone,    // no answer to a change that was sent: it may have been done all the same
    Other
};
struct CloudResult {
    CloudProblem problem = CloudProblem::None;
    std::string words;  // the server's own, may be empty
    explicit operator bool() const { return problem == CloudProblem::None; }
};

}  // namespace network
