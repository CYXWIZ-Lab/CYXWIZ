#pragma once

#include "backend_pack_payload.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::runtime {

enum class BackendPackSupportStatus {
    Supported,
    Diagnostic,
    Blocked,
    Revoked
};

enum class BackendPackManifestKind {
    BackendPack,
    Base,
    // Manifest schema 2: an Engine plugin with its own runtime. No backend,
    // ArrayFire identity or device compatibility; support status only.
    PluginPack
};

// Catalog discovery may authenticate other targets, but delivery must use
// CurrentClient (the default) before any package is installed.
enum class BackendPackManifestTargetScope {
    CurrentClient,
    CatalogDiscovery
};

enum class TrustedMetadataRole {
    Catalog,
    Pack,
    Installer
};

struct BackendPackCatalogEntry {
    std::string pack_id;
    std::string manifest_url;
    std::string manifest_sha256;
    std::string signing_key_id;
    BackendPackSupportStatus support_status =
        BackendPackSupportStatus::Blocked;
};

struct VerifiedBackendPackCatalog {
    std::string catalog_id;
    std::string generated_utc;
    std::string expires_utc;
    std::string minimum_client_version;
    std::vector<BackendPackCatalogEntry> packs;
};

struct BackendPackCompatibility {
    std::vector<std::string> device_kinds;
    std::vector<std::string> cpu_features;
    std::vector<std::string> provider_types;
    std::map<std::string, std::string> minimum_driver_versions;
    std::map<std::string, std::string> tested_driver_ranges;
    std::string minimum_identity_confidence;
    std::vector<std::string> recommendation_targets;
    std::string operation_matrix_id;
    std::vector<std::string> training_scope;
    BackendPackSupportStatus support_status =
        BackendPackSupportStatus::Blocked;
};

// The limits of a plugin pack's signed name and description, in UTF-8 bytes.
inline constexpr std::size_t kMaximumPluginNameBytes = 128;
inline constexpr std::size_t kMaximumPluginDescriptionBytes = 512;

// Whether `text` may be a plugin's signed name or description: well-formed
// UTF-8 of 1 to maximum_bytes bytes, not blank (something other than spaces),
// with no control character (C0, DEL, C1), no format character (Unicode Cf:
// zero-width, direction marks and overrides, tags) and no line or paragraph
// separator. The rules are a fixed list shared with packaging
// (display_text in redist/scripts/backend_pack_contract.py); both suites run
// redist/tests/fixtures/plugin_display_text_cases.json.
bool IsPluginDisplayText(std::string_view text, std::size_t maximum_bytes);

struct BackendPackArchiveIdentity {
    std::string file_name;
    std::uint64_t size = 0;
    std::string sha256;
};

struct VerifiedBackendPackManifest {
    BackendPackManifestKind kind = BackendPackManifestKind::BackendPack;
    std::string pack_id;
    std::string backend;
    std::string plugin_id;
    // A plugin pack's own words from its plugin.json, as signed; empty for a
    // pack made before the manifest carried them.
    std::string plugin_name;
    std::string plugin_description;
    // The plugin ids of the add-ons a plugin pack needs, from its plugin.json:
    // sorted, each once, never its own. Empty when it needs none. Ids only:
    // the Engine checks the versions when the plugin starts.
    std::vector<std::string> plugin_requires;
    std::string package_version;
    std::string platform;
    std::string architecture;
    std::string runtime_set_id;
    std::string minimum_cyxwiz_release;
    std::string maximum_cyxwiz_release;
    std::string arrayfire_version;
    std::string arrayfire_abi;
    std::string companion_base_id;
    std::vector<std::string> conflicts;
    BackendPackCompatibility compatibility;
    std::vector<VerifiedPackComponent> components;
    std::vector<std::string> licenses;
    BackendPackArchiveIdentity archive;
    std::string generated_utc;

    VerifiedBackendPackPayload BindExtractedDirectory(
        std::filesystem::path source_directory) const;
};

class BackendPackTrustStore {
public:
    struct Key {
        std::string key_id;
        std::vector<unsigned char> public_key;
        bool catalog = false;
        bool pack = false;
        bool installer = false;
        bool revoked = false;
    };

    static std::optional<BackendPackTrustStore> Load(
        const std::filesystem::path& path,
        std::string& error);
    static std::optional<BackendPackTrustStore> LoadJson(
        std::string_view bytes,
        std::string& error);
    const Key* Find(const std::string& key_id) const;
    bool VerifySignedDocument(
        const std::filesystem::path& path,
        const std::string& expected_kind,
        TrustedMetadataRole role,
        std::string& canonical_signed_body,
        std::string& error) const;

private:
    std::vector<Key> keys_;
};

class BackendPackMetadataVerifier {
public:
    BackendPackMetadataVerifier(
        BackendPackTrustStore trust_store,
        std::string client_version,
        std::string platform,
        std::string architecture);

    bool VerifyCatalog(
        const std::filesystem::path& catalog_path,
        const std::string& current_utc,
        VerifiedBackendPackCatalog& output,
        std::string& error) const;

    bool VerifyManifest(
        const std::filesystem::path& manifest_path,
        const BackendPackCatalogEntry& catalog_entry,
        VerifiedBackendPackManifest& output,
        std::string& error,
        BackendPackManifestKind expected_kind =
            BackendPackManifestKind::BackendPack,
        BackendPackManifestTargetScope target_scope =
            BackendPackManifestTargetScope::CurrentClient) const;

    // Historical signed identity only. Never authorizes delivery or activation.
    // No current-catalog/time requirement; current trust revocations still apply.
    bool VerifyInstalledManifest(const std::filesystem::path& manifest_path,
        const std::string& pack_id, BackendPackManifestKind kind,
        VerifiedBackendPackManifest& output, std::string& error) const;

private:
    bool VerifyManifestInternal(
        const std::filesystem::path& manifest_path,
        const BackendPackCatalogEntry& catalog_entry,
        VerifiedBackendPackManifest& output, std::string& error,
        BackendPackManifestKind expected_kind,
        BackendPackManifestTargetScope target_scope, bool installed_evidence) const;

    BackendPackTrustStore trust_store_;
    std::string client_version_;
    std::string platform_;
    std::string architecture_;
};

const char* BackendPackSupportStatusName(BackendPackSupportStatus status);

// A verifier for this platform and architecture from a trusted-keys.json
// (an installation's runtime/trust/trusted-keys.json), or nothing with
// `error` when the file cannot be read.
std::optional<BackendPackMetadataVerifier> LoadBackendPackMetadataVerifier(
    const std::filesystem::path& trusted_keys,
    std::string client_version,
    std::string& error);

}  // namespace cyxwiz::runtime
