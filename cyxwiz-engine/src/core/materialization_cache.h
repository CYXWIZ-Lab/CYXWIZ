#pragma once

#include "graph_model.h"

#include <arrow/api.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// 3: 128-bit keys, node display names left out of the key, content
// fingerprint for sources without a file identity.
// 4: a Text Tokenizer label column carries its class names (field metadata).
// 5: entries keep each row's Train / Validation / Test mark, sparse ones too
// (TOFIX178 S0-g3).
// 6: source modification times keep signed native file-clock ticks and their
// period instead of truncated, nonnegative seconds.
// 7: the tree model steps fit on the Train rows, and the columns model steps
// add carry the model-output mark (field metadata; TOFIX274 274.2a).
// 8: the columns the forecast steps add carry that mark too, so a later step
// with an empty column list leaves them out.
inline constexpr int kMaterializationCacheSchemaVersion = 8;

enum class MaterializationCacheMode {
    Disabled,
    Auto,
    Rebuild
};

enum class MaterializationCacheStatus {
    Disabled,
    Miss,
    Hit,
    Stale,
    Saved,
    SaveFailed,
    Corrupt,
    Unsupported
};

struct MaterializationCacheConfig {
    MaterializationCacheMode mode = MaterializationCacheMode::Disabled;
    std::filesystem::path cache_root;
    std::string artifact_format = "parquet";
    // Size policy applied after each save (0 = unlimited). Least recently
    // used entries are removed first; the entry just saved is always kept.
    uint64_t max_total_bytes = 0;
    int max_entries = 0;
};

struct MaterializationCacheDependencyIdentity {
    int node_id = -1;
    std::string role;
    std::string path;
    uint64_t byte_size = 0;
    std::string content_sha256;
};

struct MaterializationCacheKeyInput {
    std::string source_dataset_name;
    std::string source_identity;
    std::string source_file_path;
    uint64_t source_file_size = 0;
    // Raw file_time_type ticks; negative values are valid on some platforms.
    std::filesystem::file_time_type::duration::rep source_file_mtime = 0;
    std::string source_schema_fingerprint;
    // Row content fingerprint, used when the source has no file identity
    // (in-memory or derived datasets) so changed rows cannot hit a stale entry.
    std::string source_content_fingerprint;
    std::vector<MaterializationCacheDependencyIdentity> dependencies;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

struct MaterializationCacheManifest {
    std::string cache_key;
    std::string source_dataset_name;
    std::string effective_dataset_name;
    std::string artifact_path;
    std::string artifact_format = "parquet";
    int64_t row_count = 0;
    int64_t column_count = 0;
    std::string schema_fingerprint;
    std::vector<MaterializationCacheDependencyIdentity> dependencies;
    int operators_applied = 0;
    std::string engine_version;
    int materializer_cache_schema_version =
        kMaterializationCacheSchemaVersion;
    std::string created_at;
    std::string last_used_at;
    MaterializationCacheStatus cache_status = MaterializationCacheStatus::Miss;
    std::string stale_reason;
};

struct MaterializationCacheValidationResult {
    MaterializationCacheStatus status = MaterializationCacheStatus::Miss;
    bool usable = false;
    std::string message;
    MaterializationCacheManifest manifest;
};

const char* MaterializationCacheModeName(MaterializationCacheMode mode);
const char* MaterializationCacheStatusName(MaterializationCacheStatus status);

std::string ComputeSchemaFingerprint(
    const std::shared_ptr<arrow::Schema>& schema);
// Hash of the table's row count and column buffers (not the schema).
std::string ComputeTableContentFingerprint(
    const std::shared_ptr<arrow::Table>& table);
std::string ComputeMaterializationCacheKey(
    const MaterializationCacheKeyInput& input);
bool ResolveMaterializationCacheDependencyIdentity(
    int node_id,
    const std::string& role,
    const std::string& path,
    MaterializationCacheDependencyIdentity& identity,
    std::string* error = nullptr);

std::filesystem::path MaterializationCacheEntryDirectory(
    const MaterializationCacheConfig& config,
    const std::string& cache_key);
std::filesystem::path MaterializationCacheManifestPath(
    const MaterializationCacheConfig& config,
    const std::string& cache_key);
std::filesystem::path MaterializationCacheArtifactPath(
    const MaterializationCacheConfig& config,
    const std::string& cache_key);

bool WriteMaterializationCacheManifest(
    const MaterializationCacheManifest& manifest,
    const std::filesystem::path& manifest_path,
    std::string* error = nullptr);
bool ReadMaterializationCacheManifest(
    const std::filesystem::path& manifest_path,
    MaterializationCacheManifest& manifest,
    std::string* error = nullptr);

// Directory holding every cache entry: <cache_root>/cache/materialized.
std::filesystem::path MaterializationCacheDirectory(
    const MaterializationCacheConfig& config);

struct MaterializationCacheUsage {
    int entries = 0;
    uint64_t total_bytes = 0;
};

struct MaterializationCachePruneResult {
    int removed_entries = 0;
    uint64_t freed_bytes = 0;
    int remaining_entries = 0;
    uint64_t remaining_bytes = 0;
    std::string error;  // first removal error, if any
};

// Entries and bytes on disk under MaterializationCacheDirectory.
MaterializationCacheUsage MeasureMaterializationCache(
    const MaterializationCacheConfig& config);

// Removes entries from an older cache schema (never reusable), then least
// recently used entries until the cache fits max_total_bytes and max_entries
// (0 = no limit for that dimension). keep_key is never removed.
MaterializationCachePruneResult PruneMaterializationCache(
    const MaterializationCacheConfig& config,
    const std::string& keep_key = {});

// Removes every cache entry. Prepared datasets are rebuilt when next needed.
MaterializationCachePruneResult ClearMaterializationCache(
    const MaterializationCacheConfig& config);

MaterializationCacheValidationResult ValidateMaterializationCacheManifest(
    const MaterializationCacheManifest& manifest,
    const std::string& expected_cache_key,
    const std::string& expected_schema_fingerprint);

} // namespace cyxwiz
