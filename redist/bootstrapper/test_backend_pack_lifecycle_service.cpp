#include "backend_pack_hash.h"
#include "backend_pack_installed_files.h"
#include "backend_pack_installed_metadata.h"
#include "backend_pack_lifecycle_service.h"
#include "backend_pack_metadata_cache.h"
#include "backend_pack_metadata_refresh.h"
#include "backend_pack_platform.h"
#include "runtime_operation_lock.h"

#include <archive.h>
#include <archive_entry.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#else
#include <unistd.h>
#endif

namespace {

using Json = nlohmann::json;
using namespace cyxwiz::runtime;

constexpr const char* kZeroByteSha256 =
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d";

struct KeyPair {
    explicit KeyPair(EVP_PKEY* key) : key(key, EVP_PKEY_free) {}
    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key;
};

KeyPair GenerateKey() {
    std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> context(
        EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, nullptr), EVP_PKEY_CTX_free);
    EVP_PKEY* key = nullptr;
    if (!context || EVP_PKEY_keygen_init(context.get()) != 1 ||
        EVP_PKEY_keygen(context.get(), &key) != 1) {
        return KeyPair(nullptr);
    }
    return KeyPair(key);
}

std::string Base64Url(const unsigned char* bytes, std::size_t size) {
    std::string output(4 * ((size + 2) / 3), '\0');
    const auto written = EVP_EncodeBlock(
        reinterpret_cast<unsigned char*>(output.data()), bytes,
        static_cast<int>(size));
    output.resize(static_cast<std::size_t>(written));
    while (!output.empty() && output.back() == '=') output.pop_back();
    std::replace(output.begin(), output.end(), '+', '-');
    std::replace(output.begin(), output.end(), '/', '_');
    return output;
}

std::string PublicKey(const KeyPair& key) {
    std::array<unsigned char, 32> bytes{};
    std::size_t size = bytes.size();
    if (!key.key || EVP_PKEY_get_raw_public_key(
            key.key.get(), bytes.data(), &size) != 1) {
        return {};
    }
    return Base64Url(bytes.data(), size);
}

std::string Sign(const Json& body, const KeyPair& key) {
    const auto bytes = body.dump();
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    std::array<unsigned char, 64> signature{};
    std::size_t size = signature.size();
    if (!context || !key.key || EVP_DigestSignInit(
            context.get(), nullptr, nullptr, nullptr, key.key.get()) != 1 ||
        EVP_DigestSign(
            context.get(), signature.data(), &size,
            reinterpret_cast<const unsigned char*>(bytes.data()),
            bytes.size()) != 1) {
        return {};
    }
    return Base64Url(signature.data(), size);
}

std::string Hash(const std::string& bytes) {
    std::string digest;
    std::string error;
    return Sha256Bytes(bytes, digest, error) ? digest : "";
}

std::string WriteJson(const std::filesystem::path& path, const Json& value) {
    std::filesystem::create_directories(path.parent_path());
    const auto bytes = value.dump(2) + "\n";
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
    return bytes;
}

Json Envelope(
    const char* kind,
    Json body,
    const char* key_id,
    const KeyPair& key,
    std::uint64_t schema_version = 1) {
    return {
        {"schema_version", schema_version},
        {"kind", kind},
        {"signed", body},
        {"signatures", Json::array({{{"key_id", key_id},
             {"algorithm", "ed25519"}, {"value", Sign(body, key)}}})}};
}

bool WriteZip(
    const std::filesystem::path& path,
    const std::vector<std::string>& entries = {
        CurrentArrayFireBackendPluginRelativePath("opencl"),
        "THIRD_PARTY_LICENSES/ArrayFire/LICENSE.txt"}) {
    std::filesystem::create_directories(path.parent_path());
    archive* writer = archive_write_new();
    if (!writer || archive_write_set_format_zip(writer) != ARCHIVE_OK ||
#ifdef _WIN32
        archive_write_open_filename_w(writer, path.c_str()) != ARCHIVE_OK) {
#else
        archive_write_open_filename(writer, path.c_str()) != ARCHIVE_OK) {
#endif
        if (writer) archive_write_free(writer);
        return false;
    }
    for (const auto& entry_path : entries) {
        archive_entry* entry = archive_entry_new();
        archive_entry_set_pathname_utf8(entry, entry_path.c_str());
        archive_entry_set_filetype(entry, AE_IFREG);
        archive_entry_set_perm(entry, 0644);
        archive_entry_set_size(entry, 1);
        const char value = '\0';
        const bool wrote = archive_write_header(writer, entry) == ARCHIVE_OK &&
            archive_write_data(writer, &value, 1) == 1;
        archive_entry_free(entry);
        if (!wrote) {
            archive_write_free(writer);
            return false;
        }
    }
    const int closed = archive_write_close(writer);
    archive_write_free(writer);
    return closed == ARCHIVE_OK;
}

// Denies (and gives back) the right to list a folder, to stand in for a
// folder the process cannot read.
#ifdef _WIN32
bool SetListing(const std::filesystem::path& folder, ACCESS_MODE mode) {
    EXPLICIT_ACCESS_W access{};
    access.grfAccessPermissions = FILE_LIST_DIRECTORY;
    access.grfAccessMode = mode;
    access.grfInheritance = NO_INHERITANCE;
    access.Trustee.TrusteeForm = TRUSTEE_IS_NAME;
    access.Trustee.TrusteeType = TRUSTEE_IS_USER;
    access.Trustee.ptstrName = const_cast<wchar_t*>(L"CURRENT_USER");
    PACL current = nullptr;
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    if (GetNamedSecurityInfoW(folder.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr,
                              &current, nullptr, &descriptor) != ERROR_SUCCESS) {
        return false;
    }
    PACL updated = nullptr;
    bool ok = SetEntriesInAclW(1, &access, current, &updated) == ERROR_SUCCESS &&
              SetNamedSecurityInfoW(const_cast<wchar_t*>(folder.c_str()), SE_FILE_OBJECT,
                                    DACL_SECURITY_INFORMATION, nullptr, nullptr, updated,
                                    nullptr) == ERROR_SUCCESS;
    if (updated) LocalFree(updated);
    LocalFree(descriptor);
    return ok;
}
bool DenyListing(const std::filesystem::path& folder) {
    if (!SetListing(folder, DENY_ACCESS)) return false;
    // An administrator who holds the backup privilege, as in an ssh session, lists it all the same.
    std::error_code error;
    const std::filesystem::directory_iterator listed(folder, error);
    if (error) return true;
    SetListing(folder, REVOKE_ACCESS);
    return false;
}
void AllowListing(const std::filesystem::path& folder) {
    // REVOKE_ACCESS removes the deny entry for CURRENT_USER.
    SetListing(folder, REVOKE_ACCESS);
}
#else
bool DenyListing(const std::filesystem::path& folder) {
    if (::geteuid() == 0) return false;  // root lists anything
    std::error_code error;
    std::filesystem::permissions(folder, std::filesystem::perms::none, error);
    return !error;
}
void AllowListing(const std::filesystem::path& folder) {
    std::error_code error;
    std::filesystem::permissions(folder, std::filesystem::perms::owner_all, error);
}
#endif

class Fixture {
public:
    Fixture()
        : catalog_key_(GenerateKey()), pack_key_(GenerateKey()) {
        root = std::filesystem::temp_directory_path() /
            ("cyxwiz-pack-lifecycle-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        runtime = root / "runtime-root";
        archive = root / "opencl-v1.zip";
        catalog_path = root / "catalog.json";
        manifest_path = root / "manifest.json";
        trust_path = root / "trusted-keys.json";
        Touch(runtime / "base" / "base-v1" / CurrentEngineExecutableName());
        ActiveRuntimeState active;
        active.runtime_set_id = "set-v1";
        active.generation = 1;
        active.base_pack_id = "base-v1";
        std::string error;
        if (!SaveActiveRuntimeStateAtomic(
                runtime / "active-runtime.json", active, error) ||
            !WriteZip(archive)) {
            throw std::runtime_error(error.empty() ?
                "Cannot create lifecycle fixture" : error);
        }
        WriteJson(trust_path, {
            {"schema_version", std::uint64_t{1}},
            {"keys", Json::array({{
                {"key_id", "catalog-2026"}, {"algorithm", "ed25519"},
                {"public_key", PublicKey(catalog_key_)},
                {"roles", Json::array({"catalog"})}, {"revoked", false}}, {
                {"key_id", "pack-2026"}, {"algorithm", "ed25519"},
                {"public_key", PublicKey(pack_key_)},
                {"roles", Json::array({"pack"})}, {"revoked", false}}})}});
        WriteMetadata("supported");
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
        // All fixture services/owners have already been destroyed.
        std::filesystem::remove(RuntimeOperationLock::LocationLockPath(runtime), error);
    }

    void WriteMetadata(const std::string& support) {
        std::error_code filesystem_error;
        const auto archive_size =
            std::filesystem::file_size(archive, filesystem_error);
        std::string archive_hash;
        std::string error;
        Sha256File(archive, archive_hash, error);
        Json body = {
            {"pack_id", "opencl-v1"}, {"pack_kind", "backend_pack"},
            {"backend", "opencl"}, {"package_version", "1.0.0"},
            {"platform", "win64"}, {"architecture", "x86_64"},
            {"runtime_set_id", "set-v1"},
            {"cyxwiz_release", {{"minimum", "0.2.0"}, {"maximum", "0.2.x"}}},
            {"arrayfire", {{"version", "3.10.0"}, {"abi", "arrayfire-3.10"}}},
            {"companion_base_id", "base-v1"}, {"conflicts", Json::array()},
            {"compatibility", {
                {"device_kinds", Json::array({"gpu"})},
                {"cpu_features", Json::array()},
                {"provider_types", Json::array({"opencl-icd"})},
                {"minimum_driver_versions", {{"intel", "31.0.101.2115"}}},
                {"tested_driver_ranges", {{"intel", ">=31.0.101.2115"}}},
                {"minimum_identity_confidence", "stable_hardware"},
                {"recommendation_targets", Json::array({"cpu"})},
                {"operation_matrix_id", "matrix-v1"},
                {"training_scope", Json::array({"dense"})},
                {"support_status", support}}},
            {"components", Json::array({{
                {"path", CurrentArrayFireBackendPluginRelativePath("opencl")},
                {"size", std::uint64_t{1}},
                {"sha256", kZeroByteSha256}, {"source", "arrayfire"},
                {"executable", true}}, {
                {"path", "THIRD_PARTY_LICENSES/ArrayFire/LICENSE.txt"},
                {"size", std::uint64_t{1}}, {"sha256", kZeroByteSha256},
                {"source", "arrayfire-license"}, {"executable", false}}})},
            {"licenses", Json::array({{{"component", "arrayfire"},
                {"path", "THIRD_PARTY_LICENSES/ArrayFire/LICENSE.txt"}}})},
            {"archive", {{"file_name", "opencl-v1.zip"},
                {"size", archive_size}, {"sha256", archive_hash}}},
            {"generated_utc", "2026-08-13T20:00:00Z"}};
        const auto manifest_bytes = WriteJson(
            manifest_path, Envelope(
                "cyxwiz-backend-pack-manifest", std::move(body),
                "pack-2026", pack_key_));
        Json catalog = {
            {"catalog_id", "production-2026-08"},
            {"generated_utc", "2026-08-13T20:00:00Z"},
            {"expires_utc", "2026-09-13T20:00:00Z"},
            {"minimum_client_version", "0.2.0"},
            {"packs", Json::array({{{"pack_id", "opencl-v1"},
                {"manifest_url", "https://downloads.cyxwiz.com/opencl-v1.json"},
                {"manifest_sha256", Hash(manifest_bytes)},
                {"signing_key_id", "pack-2026"},
                {"support_status", support}}})}};
        WriteJson(catalog_path, Envelope(
            "cyxwiz-backend-pack-catalog", std::move(catalog),
            "catalog-2026", catalog_key_));
    }

    void PrepareBase(
        const std::string& pack_id = "base-v1",
        const std::string& runtime_set_id = "set-v1",
        bool fresh = true, const std::string& revision = "1.0.0") {
        std::error_code error;
        if (fresh) {
            std::filesystem::remove(runtime / "active-runtime.json", error);
        }
        std::filesystem::remove_all(
            runtime / "base" / pack_id, error);
        archive = root / (pack_id + ".zip");
        manifest_path = root / "base-manifest.json";
        catalog_path = root / "base-catalog.json";
        const std::string engine(CurrentEngineExecutableName());
        const std::string launcher(
            CurrentRuntimeBootstrapperExecutableName());
        const std::string finalizer(
            CurrentProductRemovalFinalizerExecutableName());
        if (!WriteZip(
                archive, {engine, launcher, finalizer, "LICENSE"})) {
            throw std::runtime_error("Cannot create base archive");
        }
        const auto archive_size = std::filesystem::file_size(archive);
        std::string archive_hash;
        std::string hash_error;
        if (!Sha256File(archive, archive_hash, hash_error)) {
            throw std::runtime_error(hash_error);
        }
        Json body = {
            {"pack_id", pack_id}, {"pack_kind", "base"},
            {"backend", "cpu"}, {"package_version", revision},
            {"platform", "win64"}, {"architecture", "x86_64"},
            {"runtime_set_id", runtime_set_id},
            {"cyxwiz_release", {{"minimum", "0.2.0"}, {"maximum", "0.2.0"}}},
            {"arrayfire", {{"version", "3.10.0"}, {"abi", "arrayfire-3.10"}}},
            {"companion_base_id", nullptr}, {"conflicts", Json::array()},
            {"compatibility", {
                {"device_kinds", Json::array({"cpu"})},
                {"cpu_features", Json::array()},
                {"provider_types", Json::array()},
                {"minimum_driver_versions", Json::object()},
                {"tested_driver_ranges", Json::object()},
                {"minimum_identity_confidence", "backend_local"},
                {"recommendation_targets", Json::array({"cpu"})},
                {"operation_matrix_id", "matrix-v1"},
                {"training_scope", Json::array({"dense"})},
                {"support_status", "supported"}}},
            {"components", Json::array({{
                {"path", engine}, {"size", std::uint64_t{1}},
                {"sha256", kZeroByteSha256}, {"source", "cyxwiz"},
                {"executable", true}}, {
                {"path", launcher}, {"size", std::uint64_t{1}},
                {"sha256", kZeroByteSha256}, {"source", "cyxwiz"},
                {"executable", true}}, {
                {"path", finalizer}, {"size", std::uint64_t{1}},
                {"sha256", kZeroByteSha256}, {"source", "cyxwiz"},
                {"executable", true}}, {
                {"path", "LICENSE"}, {"size", std::uint64_t{1}},
                {"sha256", kZeroByteSha256}, {"source", "cyxwiz-license"},
                {"executable", false}}})},
            {"licenses", Json::array({{{"component", "cyxwiz"},
                {"path", "LICENSE"}}})},
            {"archive", {{"file_name", pack_id + ".zip"},
                {"size", archive_size}, {"sha256", archive_hash}}},
            {"generated_utc", "2026-08-13T20:00:00Z"}};
        const auto manifest_bytes = WriteJson(
            manifest_path, Envelope(
                "cyxwiz-backend-pack-manifest", std::move(body),
                "pack-2026", pack_key_));
        Json catalog = {
            {"catalog_id", "production-2026-08"},
            {"generated_utc", "2026-08-13T20:00:00Z"},
            {"expires_utc", "2026-09-13T20:00:00Z"},
            {"minimum_client_version", "0.2.0"},
            {"packs", Json::array({{{"pack_id", pack_id},
                {"manifest_url", "https://downloads.cyxwiz.com/" + pack_id + ".json"},
                {"manifest_sha256", Hash(manifest_bytes)},
                {"signing_key_id", "pack-2026"},
                {"support_status", "supported"}}})}};
        WriteJson(catalog_path, Envelope(
            "cyxwiz-backend-pack-catalog", std::move(catalog),
            "catalog-2026", catalog_key_));
    }

    // A signed schema-2 plugin pack for base-v1, delivered beside its manifest.
    void PreparePlugin(const std::string& support = "supported") {
        archive = root / "mujoco-v1.zip";
        manifest_path = root / "plugin-manifest.json";
        catalog_path = root / "plugin-catalog.json";
        if (!WriteZip(archive, {"plugin.json", "bin/mujoco.dll",
                                "THIRD_PARTY_LICENSES/MuJoCo/LICENSE.txt"})) {
            throw std::runtime_error("Cannot create plugin archive");
        }
        std::string archive_hash;
        std::string error;
        if (!Sha256File(archive, archive_hash, error)) throw std::runtime_error(error);
        const auto component = [](const char* path, const char* source) {
            return Json{{"path", path}, {"size", std::uint64_t{1}},
                        {"sha256", kZeroByteSha256}, {"source", source},
                        {"executable", false}};
        };
        Json body = {
            {"pack_id", "mujoco-v1"}, {"pack_kind", "plugin_pack"},
            {"plugin_id", "com.cyxwiz.simulation.mujoco"},
            {"plugin_name", "Simulation (MuJoCo)"},
            {"plugin_description", "Physics simulation for robotics and RL training."},
            {"package_version", "1.0.0"},
            {"platform", "win64"}, {"architecture", "x86_64"},
            {"cyxwiz_release", {{"minimum", "0.2.0"}, {"maximum", "0.2.x"}}},
            {"companion_base_id", "base-v1"}, {"conflicts", Json::array()},
            {"support_status", support},
            {"components", Json::array({component("plugin.json", "cyxwiz-plugin"),
                                        component("bin/mujoco.dll", "mujoco"),
                                        component("THIRD_PARTY_LICENSES/MuJoCo/LICENSE.txt",
                                                  "mujoco-license")})},
            {"licenses", Json::array({{{"component", "mujoco"},
                {"path", "THIRD_PARTY_LICENSES/MuJoCo/LICENSE.txt"}}})},
            {"archive", {{"file_name", "mujoco-v1.zip"},
                {"size", std::filesystem::file_size(archive)}, {"sha256", archive_hash}}},
            {"generated_utc", "2026-08-13T20:00:00Z"}};
        const auto manifest_bytes = WriteJson(
            manifest_path, Envelope("cyxwiz-backend-pack-manifest", std::move(body),
                                    "pack-2026", pack_key_, 2));
        Json catalog = {
            {"catalog_id", "production-2026-08"},
            {"generated_utc", "2026-08-13T20:00:00Z"},
            {"expires_utc", "2026-09-13T20:00:00Z"},
            {"minimum_client_version", "0.2.0"},
            {"packs", Json::array({{{"pack_id", "mujoco-v1"},
                {"manifest_url", "https://downloads.cyxwiz.com/mujoco-v1.json"},
                {"manifest_sha256", Hash(manifest_bytes)},
                {"signing_key_id", "pack-2026"},
                {"support_status", support}}})}};
        WriteJson(catalog_path, Envelope("cyxwiz-backend-pack-catalog", std::move(catalog),
                                         "catalog-2026", catalog_key_));
    }

    static std::string ReadBytes(const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    }

    // A signed catalog of these manifests (pack id, manifest file), each
    // named by its SHA-256 and served from downloads.cyxwiz.com/<id>.json.
    void WriteCatalogOf(
        const std::filesystem::path& path,
        const std::vector<std::pair<std::string, std::filesystem::path>>& packs,
        const std::set<std::string>& revoked = {}) const {
        Json entries = Json::array();
        for (const auto& [pack_id, manifest] : packs) {
            entries.push_back({{"pack_id", pack_id},
                {"manifest_url", "https://downloads.cyxwiz.com/" + pack_id + ".json"},
                {"manifest_sha256", Hash(ReadBytes(manifest))},
                {"signing_key_id", "pack-2026"},
                {"support_status", revoked.contains(pack_id) ? "revoked" : "supported"}});
        }
        Json catalog = {
            {"catalog_id", "production-2026-08"},
            {"generated_utc", "2026-08-13T20:00:00Z"},
            {"expires_utc", "2026-09-13T20:00:00Z"},
            {"minimum_client_version", "0.2.0"},
            {"packs", std::move(entries)}};
        WriteJson(path, Envelope("cyxwiz-backend-pack-catalog", std::move(catalog),
                                 "catalog-2026", catalog_key_));
    }

    // The manifest `source` as another pack, validly signed in an envelope
    // schema this client does not know (a later release's format).
    void WriteNewerSchemaManifest(
        const std::filesystem::path& source, const std::filesystem::path& destination,
        const std::string& pack_id) const {
        Json body = Json::parse(ReadBytes(source)).at("signed");
        body["pack_id"] = pack_id;
        WriteJson(destination, Envelope("cyxwiz-backend-pack-manifest", std::move(body),
                                        "pack-2026", pack_key_, 3));
    }

    BackendPackMetadataVerifier Verifier() const {
        std::string error;
        auto trust = BackendPackTrustStore::Load(trust_path, error);
        if (!trust) throw std::runtime_error(error);
        return BackendPackMetadataVerifier(
            std::move(*trust), "0.2.0", "win64", "x86_64");
    }

    BackendPackDeliveryRequest Request() const {
        BackendPackDeliveryRequest request;
        request.catalog_path = catalog_path;
        request.manifest_path = manifest_path;
        request.current_utc = "2026-08-14T12:00:00Z";
        request.pack_id = "opencl-v1";
        request.acquisition_disk_budget_bytes = 1024 * 1024;
        request.extraction_disk_budget_bytes = 1024;
        request.installation_disk_budget_bytes = 1024;
        return request;
    }

    void PublishCatalogCache() const {
        const auto cached_catalog =
            BackendPackCurrentCatalogPath(runtime);
        const auto cached_manifest =
            BackendPackCachedManifestPath(runtime, "opencl-v1");
        std::filesystem::create_directories(cached_catalog.parent_path());
        std::filesystem::create_directories(cached_manifest.parent_path());
        std::filesystem::copy_file(
            catalog_path, cached_catalog,
            std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy_file(
            manifest_path, cached_manifest,
            std::filesystem::copy_options::overwrite_existing);
    }

    ActiveRuntimeState Active() const {
        ActiveRuntimeState state;
        std::string error;
        if (!LoadActiveRuntimeState(
                runtime / "active-runtime.json", state, error)) {
            throw std::runtime_error(error);
        }
        return state;
    }

    static void Touch(const std::filesystem::path& path, char value = '\0') {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary).put(value);
    }

    static char ReadByte(const std::filesystem::path& path) {
        char value = '\xff';
        std::ifstream(path, std::ios::binary).get(value);
        return value;
    }

    std::filesystem::path root;
    std::filesystem::path runtime;
    std::filesystem::path archive;
    std::filesystem::path catalog_path;
    std::filesystem::path manifest_path;
    std::filesystem::path trust_path;

private:
    KeyPair catalog_key_;
    KeyPair pack_key_;
};

bool Expect(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

bool HasPack(const ActiveRuntimeState& state) {
    return state.packs.size() == 1 &&
           state.packs.front().backend == "opencl" &&
           state.packs.front().pack_id == "opencl-v1";
}

class FixtureMetadataSource final : public BackendPackMetadataSource {
public:
    void Set(std::string url, std::filesystem::path source) {
        for (auto& entry : documents_) {
            if (entry.first == url) {
                entry.second = std::move(source);
                return;
            }
        }
        documents_.emplace_back(std::move(url), std::move(source));
    }

    bool Fetch(
        const std::string& url,
        const std::filesystem::path& destination,
        std::uint64_t maximum_bytes,
        std::string& error) override {
        const auto entry = std::find_if(
            documents_.begin(), documents_.end(),
            [&](const auto& candidate) { return candidate.first == url; });
        if (entry == documents_.end()) {
            error = "Fixture URL is unavailable";
            return false;
        }
        std::error_code filesystem_error;
        const auto size = std::filesystem::file_size(
            entry->second, filesystem_error);
        if (filesystem_error || size == 0 || size > maximum_bytes) {
            error = "Fixture document violates its byte bound";
            return false;
        }
        std::filesystem::create_directories(
            destination.parent_path(), filesystem_error);
        if (filesystem_error || !std::filesystem::copy_file(
                entry->second, destination,
                std::filesystem::copy_options::none, filesystem_error)) {
            error = "Cannot copy fixture metadata document";
            return false;
        }
        return true;
    }

private:
    std::vector<std::pair<std::string, std::filesystem::path>> documents_;
};

}  // namespace

int main() {
    int failures = 0;
    for (const bool prior_tools : {false, true}) {
        Fixture fixture;
        fixture.PrepareBase();
        const auto launcher = fixture.root / std::string(CurrentRuntimeBootstrapperExecutableName());
        const auto finalizer = fixture.root / std::string(CurrentProductRemovalFinalizerExecutableName());
        bool rejected_after_publication = false;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(),
            [&] {
                const bool published = std::filesystem::is_regular_file(launcher) &&
                    std::filesystem::is_regular_file(finalizer) &&
                    Fixture::ReadByte(launcher) == '\0' && Fixture::ReadByte(finalizer) == '\0';
                rejected_after_publication = rejected_after_publication || published;
                return published;
            },
            [&](const auto&, const auto&, const auto&) {
                // Seed prior tools after fresh-target inspection, before publication.
                if (prior_tools) {
                    std::ofstream(launcher, std::ios::binary).put('p');
                    std::ofstream(finalizer, std::ios::binary).put('p');
                }
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified, "Fixture qualified"};
            });
        auto request = fixture.Request();
        request.pack_id = "base-v1";
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.DeliverBase(request, source);
        const bool restored = prior_tools
            ? (Fixture::ReadByte(launcher) == 'p' && Fixture::ReadByte(finalizer) == 'p')
            : (!std::filesystem::exists(launcher) && !std::filesystem::exists(finalizer));
        failures += !Expect(rejected_after_publication && restored &&
                result.status == BackendPackLifecycleStatus::ActivationFailure &&
                !std::filesystem::exists(fixture.runtime / "active-runtime.json"),
            "Real activation rejection after tool publication must restore both prior tool states");
    }
    {
        Fixture fixture;
        constexpr const char* catalog_url =
            "https://downloads.cyxwiz.com/catalogs/current.json";
        constexpr const char* manifest_url =
            "https://downloads.cyxwiz.com/opencl-v1.json";
        FixtureMetadataSource source;
        source.Set(catalog_url, fixture.catalog_path);
        source.Set(manifest_url, fixture.manifest_path);
        const auto destination = fixture.root / "refreshed-metadata";
        BackendPackMetadataRefreshRequest request;
        request.catalog_url = catalog_url;
        request.trusted_keys_path = fixture.trust_path;
        request.destination_root = destination;
        request.current_utc = "2026-08-14T12:00:00Z";
        const auto refreshed = RefreshBackendPackMetadata(
            request, fixture.Verifier(), source);

        BackendPackLifecycleService reader(
            destination, fixture.Verifier());
        VerifiedBackendPackCatalogSnapshot snapshot;
        std::string read_error;
        const bool readable = reader.ReadCatalogSnapshot(
            request.current_utc, snapshot, read_error);
        failures += !Expect(
            refreshed.status == BackendPackMetadataRefreshStatus::Refreshed &&
                refreshed.verified_pack_count == 1 && readable &&
                snapshot.catalog.catalog_id == "production-2026-08" &&
                snapshot.records.size() == 1 &&
                snapshot.records.front().manifest.has_value(),
            "remote metadata refresh must verify and atomically publish a complete catalog snapshot");

        // A corrupt remote manifest costs only its entry in that refresh and
        // is never published: the manifest verified before stays the cached
        // one, so the pack is still offered from verified bytes only.
        const auto cached = BackendPackCachedManifestPath(destination, "opencl-v1");
        const auto cached_before = Fixture::ReadBytes(cached);
        const auto corrupt = fixture.root / "corrupt-manifest.json";
        std::ofstream(corrupt, std::ios::binary | std::ios::trunc)
            << "{\"corrupt\":true}";
        source.Set(manifest_url, corrupt);
        const auto rejected = RefreshBackendPackMetadata(
            request, fixture.Verifier(), source);
        snapshot = {};
        read_error.clear();
        const bool previous_remains = reader.ReadCatalogSnapshot(
            request.current_utc, snapshot, read_error);
        failures += !Expect(
            rejected.status == BackendPackMetadataRefreshStatus::Refreshed &&
                rejected.verified_pack_count == 0 && rejected.mismatched_pack_count == 1 &&
                rejected.message.find("did not match the signed catalog") != std::string::npos &&
                previous_remains &&
                snapshot.catalog.catalog_id == "production-2026-08" &&
                snapshot.records.front().manifest.has_value() &&
                !cached_before.empty() && Fixture::ReadBytes(cached) == cached_before,
            "a corrupt remote manifest must not be published; the verified one stays (" +
                rejected.message + ")");
    }
    {
        // Whoever controls the mirror, without a key, damages or withholds
        // one manifest of a newly signed catalog that also revokes a pack.
        // The catalog still reaches the client with its revocation; only the
        // touched entry is not offered, and nothing unverified is.
        for (const bool withheld : {false, true}) {
            Fixture fixture;
            const auto opencl_manifest = fixture.manifest_path;
            fixture.PreparePlugin();
            const auto plugin_manifest = fixture.manifest_path;
            constexpr const char* catalog_url = "https://downloads.cyxwiz.com/catalogs/current.json";
            constexpr const char* opencl_url = "https://downloads.cyxwiz.com/opencl-v1.json";
            constexpr const char* plugin_url = "https://downloads.cyxwiz.com/mujoco-v1.json";
            const auto catalog = fixture.root / "first-catalog.json";
            fixture.WriteCatalogOf(catalog, {{"opencl-v1", opencl_manifest}, {"mujoco-v1", plugin_manifest}});
            FixtureMetadataSource source;
            source.Set(catalog_url, catalog);
            source.Set(opencl_url, opencl_manifest);
            source.Set(plugin_url, plugin_manifest);
            const auto destination = fixture.root / "refreshed-under-attack";
            BackendPackMetadataRefreshRequest request;
            request.catalog_url = catalog_url;
            request.trusted_keys_path = fixture.trust_path;
            request.destination_root = destination;
            request.current_utc = "2026-08-14T12:00:00Z";
            const auto first = RefreshBackendPackMetadata(request, fixture.Verifier(), source);

            // The next catalog revokes the plugin pack and renews the OpenCL
            // manifest (new bytes, so the cached one no longer matches).
            const auto renewed_manifest = fixture.root / "opencl-renewed.json";
            std::ofstream(renewed_manifest, std::ios::binary | std::ios::trunc)
                << Fixture::ReadBytes(opencl_manifest) << "\n";
            const auto next_catalog = fixture.root / "next-catalog.json";
            fixture.WriteCatalogOf(next_catalog,
                                   {{"opencl-v1", renewed_manifest}, {"mujoco-v1", plugin_manifest}},
                                   {"mujoco-v1"});
            source.Set(catalog_url, next_catalog);
            const auto bad = fixture.root / "attacked-manifest.json";
            if (withheld) {
                source.Set(opencl_url, fixture.root / "no-such-manifest.json");
            } else {
                std::ofstream(bad, std::ios::binary | std::ios::trunc) << "{\"not\":\"the manifest\"}";
                source.Set(opencl_url, bad);
            }
            const auto attacked = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
            BackendPackLifecycleService reader(destination, fixture.Verifier());
            VerifiedBackendPackCatalogSnapshot snapshot;
            std::string read_error;
            const bool readable = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
            const auto record = [&](const char* pack_id) -> const VerifiedBackendPackCatalogRecord* {
                for (const auto& candidate : snapshot.records)
                    if (candidate.catalog_entry.pack_id == pack_id) return &candidate;
                return nullptr;
            };
            const std::string label = withheld ? "withheld" : "corrupted";
            failures += !Expect(
                first.status == BackendPackMetadataRefreshStatus::Refreshed && first.verified_pack_count == 2 &&
                    attacked.status == BackendPackMetadataRefreshStatus::Refreshed &&
                    attacked.verified_pack_count == 0 && attacked.refused_pack_count == 0 &&
                    attacked.unfetched_pack_count == (withheld ? 1u : 0u) &&
                    attacked.mismatched_pack_count == (withheld ? 0u : 1u) &&
                    attacked.message.find("1 entry is not offered") != std::string::npos &&
                    attacked.message.find(withheld ? "could not be downloaded"
                                                   : "did not match the signed catalog") != std::string::npos,
                "a " + label + " manifest must cost only its entry (" +
                    std::string(BackendPackMetadataRefreshStatusName(attacked.status)) + ": " +
                    attacked.message + ")");
            failures += !Expect(
                readable && snapshot.records.size() == 2 && record("mujoco-v1") &&
                    record("mujoco-v1")->catalog_entry.support_status == BackendPackSupportStatus::Revoked &&
                    !record("mujoco-v1")->manifest,
                "the revocation in the catalog must be published although another manifest was " + label);
            failures += !Expect(
                readable && record("opencl-v1") && !record("opencl-v1")->manifest &&
                    !record("opencl-v1")->manifest_error.empty() &&
                    Fixture::ReadBytes(BackendPackCachedManifestPath(destination, "opencl-v1")) ==
                        Fixture::ReadBytes(opencl_manifest),
                "the " + label + " entry must not be offered, and its bad manifest never published");

            // The mirror serves the right manifest again: the next refresh heals the entry
            source.Set(opencl_url, renewed_manifest);
            const auto healed = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
            snapshot = {};
            const bool healed_readable = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
            failures += !Expect(
                healed.status == BackendPackMetadataRefreshStatus::Refreshed && healed.verified_pack_count == 1 &&
                    healed.unfetched_pack_count + healed.mismatched_pack_count == 0 && healed_readable &&
                    record("opencl-v1") && record("opencl-v1")->manifest &&
                    record("mujoco-v1")->catalog_entry.support_status == BackendPackSupportStatus::Revoked,
                "a later refresh must heal a " + label + " entry (" + healed.message + ")");

            // An unverified catalog still publishes nothing
            const auto forged = fixture.root / "forged-catalog.json";
            Json forged_document = Json::parse(Fixture::ReadBytes(catalog));
            forged_document["signed"]["catalog_id"] = "forged-2026-08";
            std::ofstream(forged, std::ios::binary | std::ios::trunc) << forged_document.dump();
            source.Set(catalog_url, forged);
            const auto refused = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
            snapshot = {};
            const bool kept = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
            failures += !Expect(
                refused.status == BackendPackMetadataRefreshStatus::VerificationFailure && kept &&
                    record("mujoco-v1")->catalog_entry.support_status == BackendPackSupportStatus::Revoked,
                "a catalog whose signature does not hold must publish nothing");
        }
    }
    {
        // A catalog that lists a plugin pack refreshes online, as it reads
        // locally: the refresh knows the three kinds of manifest.
        Fixture fixture;
        const auto opencl_manifest = fixture.manifest_path;
        fixture.PreparePlugin();
        const auto plugin_manifest = fixture.manifest_path;
        const auto future_manifest = fixture.root / "future-manifest.json";
        fixture.WriteNewerSchemaManifest(plugin_manifest, future_manifest, "future-v1");
        const auto catalog = fixture.root / "mixed-catalog.json";
        fixture.WriteCatalogOf(catalog, {{"opencl-v1", opencl_manifest}, {"mujoco-v1", plugin_manifest}});
        constexpr const char* catalog_url = "https://downloads.cyxwiz.com/catalogs/current.json";
        FixtureMetadataSource source;
        source.Set(catalog_url, catalog);
        source.Set("https://downloads.cyxwiz.com/opencl-v1.json", opencl_manifest);
        source.Set("https://downloads.cyxwiz.com/mujoco-v1.json", plugin_manifest);
        source.Set("https://downloads.cyxwiz.com/future-v1.json", future_manifest);
        const auto destination = fixture.root / "refreshed-with-plugin";
        BackendPackMetadataRefreshRequest request;
        request.catalog_url = catalog_url;
        request.trusted_keys_path = fixture.trust_path;
        request.destination_root = destination;
        request.current_utc = "2026-08-14T12:00:00Z";
        const auto refreshed = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
        BackendPackLifecycleService reader(destination, fixture.Verifier());
        VerifiedBackendPackCatalogSnapshot snapshot;
        std::string read_error;
        const bool readable = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
        const auto record = [&](const char* pack_id) -> const VerifiedBackendPackCatalogRecord* {
            for (const auto& candidate : snapshot.records)
                if (candidate.catalog_entry.pack_id == pack_id) return &candidate;
            return nullptr;
        };
        failures += !Expect(
            refreshed.status == BackendPackMetadataRefreshStatus::Refreshed &&
                refreshed.verified_pack_count == 2 && refreshed.refused_pack_count == 0 && readable &&
                snapshot.records.size() == 2 && record("opencl-v1") && record("opencl-v1")->manifest &&
                record("mujoco-v1") && record("mujoco-v1")->manifest &&
                record("mujoco-v1")->manifest->kind == BackendPackManifestKind::PluginPack &&
                record("mujoco-v1")->manifest->plugin_name == "Simulation (MuJoCo)",
            "a catalog that lists a plugin pack must refresh online (" +
                std::string(BackendPackMetadataRefreshStatusName(refreshed.status)) + ": " +
                refreshed.message + ")");

        // An entry whose manifest is the one the signed catalog names, in a
        // format this client does not know: only that entry is refused. The
        // catalog and its other packs are published; the refused manifest is
        // not, so the entry cannot be delivered.
        fixture.WriteCatalogOf(catalog, {{"opencl-v1", opencl_manifest}, {"mujoco-v1", plugin_manifest},
                                         {"future-v1", future_manifest}});
        const auto partly = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
        snapshot = {};
        read_error.clear();
        const bool partly_readable = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
        failures += !Expect(
            partly.status == BackendPackMetadataRefreshStatus::Refreshed &&
                partly.verified_pack_count == 2 && partly.refused_pack_count == 1 &&
                partly.message.find("1 entry is not offered") != std::string::npos && partly_readable &&
                snapshot.records.size() == 3 && record("opencl-v1")->manifest &&
                record("mujoco-v1")->manifest && record("future-v1") && !record("future-v1")->manifest &&
                !record("future-v1")->manifest_error.empty() &&
                !std::filesystem::exists(BackendPackCachedManifestPath(destination, "future-v1")),
            "an entry this client cannot read must be refused alone, unpublished (" +
                std::string(BackendPackMetadataRefreshStatusName(partly.status)) + ": " + partly.message + ")");

        // Bytes other than the ones the signed catalog names are never
        // published: the plugin stays offered from the manifest verified before.
        const auto tampered = fixture.root / "tampered-plugin-manifest.json";
        std::ofstream(tampered, std::ios::binary | std::ios::trunc)
            << Fixture::ReadBytes(plugin_manifest) << " ";
        source.Set("https://downloads.cyxwiz.com/mujoco-v1.json", tampered);
        const auto rejected = RefreshBackendPackMetadata(request, fixture.Verifier(), source);
        snapshot = {};
        read_error.clear();
        const bool kept = reader.ReadCatalogSnapshot(request.current_utc, snapshot, read_error);
        failures += !Expect(
            rejected.status == BackendPackMetadataRefreshStatus::Refreshed &&
                rejected.mismatched_pack_count == 1 && rejected.refused_pack_count == 1 &&
                rejected.verified_pack_count == 1 && kept &&
                snapshot.records.size() == 3 && record("mujoco-v1")->manifest &&
                Fixture::ReadBytes(BackendPackCachedManifestPath(destination, "mujoco-v1")) ==
                    Fixture::ReadBytes(plugin_manifest),
            "a plugin manifest that is not the catalog's must not be published (" + rejected.message + ")");
    }
    {
        Fixture fixture;
        fixture.PrepareBase();
        bool saw_candidate = false;
        bool used_acquisition_verified_archive = false;
        bool verified_components_during_extraction = false;
        bool adopted_verified_private_extraction = false;
        bool repeated_staged_component_hashes = false;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto& manifest, const auto& installed,
                const ActiveRuntimeState& candidate) {
                saw_candidate =
                    manifest.kind == BackendPackManifestKind::Base &&
                    manifest.backend == "cpu" &&
                    std::filesystem::is_directory(installed) &&
                    candidate.generation == 1 &&
                    candidate.base_pack_id == "base-v1" &&
                    candidate.packs.empty();
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "CPU base qualified"};
            },
            [&](const BackendPackLifecycleProgress& progress) {
                used_acquisition_verified_archive =
                    used_acquisition_verified_archive ||
                    progress.message ==
                        "Using archive identity verified during acquisition";
                verified_components_during_extraction =
                    verified_components_during_extraction ||
                    progress.message ==
                        "Signed component hashes verified during extraction";
                adopted_verified_private_extraction =
                    adopted_verified_private_extraction ||
                    progress.message ==
                        "Adopting private extraction into versioned staging";
                repeated_staged_component_hashes =
                    repeated_staged_component_hashes ||
                    progress.message == "Verifying staged component hashes";
            });
        auto request = fixture.Request();
        request.pack_id = "base-v1";
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.DeliverBase(request, source);
        const auto active = fixture.Active();
        failures += !Expect(
            result.status ==
                    BackendPackLifecycleStatus::InstalledAndActivated &&
                saw_candidate && active.generation == 1 &&
                active.base_pack_id == "base-v1" && active.packs.empty() &&
                std::filesystem::is_regular_file(
                    fixture.root /
                    std::string(CurrentRuntimeBootstrapperExecutableName())) &&
                std::filesystem::is_regular_file(
                    fixture.root /
                    std::string(CurrentProductRemovalFinalizerExecutableName())) &&
                Fixture::ReadByte(
                    fixture.root /
                    std::string(CurrentRuntimeBootstrapperExecutableName())) ==
                    '\0' &&
                Fixture::ReadByte(
                    fixture.root /
                    std::string(CurrentProductRemovalFinalizerExecutableName())) ==
                    '\0' && used_acquisition_verified_archive &&
                verified_components_during_extraction &&
                adopted_verified_private_extraction &&
                !repeated_staged_component_hashes,
            "fresh base delivery must hash components once during extraction, adopt the verified private payload, publish stable tools, qualify, and initialize generation 1");
    }
    {
        Fixture fixture;
        fixture.PrepareBase();
        bool inspecting_repair = false;
        bool observed_locked_stage = false;
        bool lost_ownership = false;
        BackendPackLifecycleService service(fixture.runtime, fixture.Verifier(), [] { return false; }, {},
            [&](const BackendPackLifecycleProgress& progress) {
                if (!inspecting_repair || (progress.stage != BackendPackLifecycleStage::Acquiring &&
                        progress.stage != BackendPackLifecycleStage::Installing &&
                        progress.stage != BackendPackLifecycleStage::Complete)) return;
                RuntimeOperationLock contender;
                std::string lock_error;
                observed_locked_stage = true;
                lost_ownership |= contender.Acquire(fixture.runtime, lock_error) !=
                    RuntimeOperationLockStatus::Busy;
            });
        auto request = fixture.Request();
        request.pack_id = "base-v1";
        request.route_verification = BackendPackRouteVerificationPolicy::DeferredToEngine;
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto installed = service.DeliverBase(request, source);
        const auto engine = fixture.runtime / "base/base-v1" / CurrentEngineExecutableName();
        Fixture::Touch(engine, 'x');
        inspecting_repair = true;
        request.discard_artifact_on_success = true;
        {
            RuntimeOperationLock helper;
            RuntimeOperationLock unowned;
            std::string ownership_error;
            failures += !Expect(helper.Acquire(fixture.runtime, ownership_error) ==
                    RuntimeOperationLockStatus::Acquired,
                "Helper fixture must own the repair runtime");
            failures += !Expect(service.DeliverBaseRepair(request, source).status ==
                    BackendPackLifecycleStatus::Busy && Fixture::ReadByte(engine) == 'x',
                "Repair must reject an overlapping helper before changing files");
            failures += !Expect(service.DeliverBaseRepair(request, source, &unowned).status ==
                    BackendPackLifecycleStatus::InvalidRequest,
                "An unowned lock must not bypass repair exclusion");
            RuntimeOperationLock wrong_root;
            failures += !Expect(wrong_root.Acquire(fixture.root / "other-product/runtime", ownership_error) ==
                    RuntimeOperationLockStatus::Acquired &&
                service.DeliverBaseRepair(request, source, &wrong_root).status ==
                    BackendPackLifecycleStatus::InvalidRequest,
                "A lock for another runtime must not authorize repair");
            failures += !Expect(service.DeliverBaseRepair(request, source, &helper).status ==
                    BackendPackLifecycleStatus::InstalledAndActivated && helper.Owns(fixture.runtime),
                "Repair borrows live helper ownership without deadlock or releasing it");
        }
        Fixture::Touch(engine, 'x');
        const auto repaired = service.DeliverBaseRepair(request, source);
        failures += !Expect(installed.status == BackendPackLifecycleStatus::InstalledAndActivated &&
                repaired.status == BackendPackLifecycleStatus::InstalledAndActivated &&
                Fixture::ReadByte(engine) == '\0' && fixture.Active().generation == 3 &&
                !std::filesystem::exists(fixture.runtime / "cache/artifacts/base-v1/base-v1.zip") &&
                observed_locked_stage && !lost_ownership,
            "Signed CPU repair must restore the exact installed package via verified extraction");
        fixture.PrepareBase("base-other", "set-other", false, "2.0.0");
        auto wrong = fixture.Request();
        wrong.pack_id = "base-other";
        wrong.route_verification = BackendPackRouteVerificationPolicy::DeferredToEngine;
        OfflineBackendPackArtifactSource missing(fixture.root / "missing.zip");
        failures += !Expect(service.DeliverBaseRepair(wrong, missing).status ==
                BackendPackLifecycleStatus::PolicyRejected && fixture.Active().generation == 3,
            "Repair must reject a different signed package before acquisition");
        std::filesystem::remove(fixture.runtime / "active-runtime.json");
        failures += !Expect(service.DeliverBaseRepair(wrong, missing).status ==
                BackendPackLifecycleStatus::PolicyRejected,
            "Repair must not guess an installation identity when activation is missing");
    }
    for (const bool reject_activation : {false, true}) {
        Fixture fixture;
        fixture.PrepareBase();
        BackendPackLifecycleService initial_service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [](const auto&, const auto&, const auto&) {
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "Initial CPU base qualified"};
            });
        auto initial_request = fixture.Request();
        initial_request.pack_id = "base-v1";
        OfflineBackendPackArtifactSource initial_source(fixture.archive);
        const auto initial =
            initial_service.DeliverBase(initial_request, initial_source);

        const auto stable_launcher = fixture.root /
            std::string(CurrentRuntimeBootstrapperExecutableName());
        std::ofstream(stable_launcher, std::ios::binary | std::ios::trunc)
            .put('p');
        const auto stable_finalizer = fixture.root /
            std::string(CurrentProductRemovalFinalizerExecutableName());
        std::ofstream(stable_finalizer, std::ios::binary | std::ios::trunc).put('p');
        fixture.PrepareBase("base-v2", "set-v2", false, "2.0.0");
        bool saw_update_candidate = false;
        bool rejected_after_publication = false;
        BackendPackLifecycleService update_service(
            fixture.runtime, fixture.Verifier(), [&] {
                const bool block = reject_activation &&
                    Fixture::ReadByte(stable_launcher) == '\0' &&
                    Fixture::ReadByte(stable_finalizer) == '\0';
                rejected_after_publication = rejected_after_publication || block;
                return block;
            },
            [&](const auto& manifest, const auto&, const auto& candidate) {
                saw_update_candidate =
                    manifest.pack_id == "base-v2" &&
                    candidate.runtime_set_id == "set-v2" &&
                    candidate.base_pack_id == "base-v2" &&
                    candidate.generation == 2 && candidate.packs.empty();
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "CPU base update qualified"};
            });
        auto update_request = fixture.Request();
        update_request.pack_id = "base-v2";
        OfflineBackendPackArtifactSource update_source(fixture.archive);
        const auto updated = update_service.DeliverBaseUpdate(
            update_request, update_source);
        const auto active = fixture.Active();
        if (reject_activation) {
            failures += !Expect(
                initial.status == BackendPackLifecycleStatus::InstalledAndActivated &&
                    saw_update_candidate && rejected_after_publication &&
                    updated.status == BackendPackLifecycleStatus::ActivationFailure &&
                    active.runtime_set_id == "set-v1" && active.base_pack_id == "base-v1" &&
                    active.generation == 1 &&
                    Fixture::ReadByte(stable_launcher) == 'p' &&
                    Fixture::ReadByte(stable_finalizer) == 'p',
                "Rejected base update must restore both tools and preserve the previous active runtime");
            failures += !Expect(std::filesystem::is_directory(
                    fixture.runtime / "base/base-v2"),
                "Rejected activation must retain the completed update candidate for retry");
            BackendPackLifecycleService retry_service(
                fixture.runtime, fixture.Verifier(), [] { return false; },
                [](const auto&, const auto&, const auto&) {
                    return BackendPackQualificationDecision{
                        BackendPackQualificationDisposition::Qualified, "Retry qualified"};
                });
            OfflineBackendPackArtifactSource retry_source(fixture.archive);
            const auto retried = retry_service.DeliverBaseUpdate(update_request, retry_source);
            failures += !Expect(
                retried.status == BackendPackLifecycleStatus::InstalledAndActivated &&
                    fixture.Active().base_pack_id == "base-v2" &&
                    fixture.Active().generation == 2 &&
                    Fixture::ReadByte(stable_launcher) == '\0' &&
                    Fixture::ReadByte(stable_finalizer) == '\0',
                "New lifecycle service must complete retry with the previous candidate already on disk");
            continue;
        }
        failures += !Expect(
            initial.status ==
                    BackendPackLifecycleStatus::InstalledAndActivated &&
                updated.status ==
                    BackendPackLifecycleStatus::InstalledAndActivated &&
                saw_update_candidate && active.runtime_set_id == "set-v2" &&
                active.base_pack_id == "base-v2" &&
                active.generation == 2 && active.packs.empty() &&
                std::filesystem::is_regular_file(
                    fixture.runtime / "rollback" / "set-v2" /
                    "previous-active-runtime.json") &&
                Fixture::ReadByte(stable_launcher) == '\0' &&
                Fixture::ReadByte(stable_finalizer) == '\0',
            "base update must refresh both stable tools and activate the new CPU runtime");

        VerifiedBackendPackManifest retained;
        std::string evidence_error;
        failures += !Expect(ReadInstalledBackendPackMetadata(
            fixture.runtime, "base-v1", BackendPackManifestKind::Base,
            fixture.Verifier(), retained, evidence_error) && retained.package_version == "1.0.0",
            "Catalog replacement must not erase the previous signed installed-version evidence");
        failures += !Expect(update_service.DeliverBaseUpdate(update_request, update_source).status ==
                BackendPackLifecycleStatus::PolicyRejected && fixture.Active().generation == 2,
            "Repeated same-ID base update must be a no-op rejection");
        bool repeated_acquisition = false;
        BackendPackLifecycleService repeated_service(
            fixture.runtime, fixture.Verifier(), [] { return false; }, {},
            [&](const BackendPackLifecycleProgress& progress) {
                repeated_acquisition = repeated_acquisition ||
                    progress.stage == BackendPackLifecycleStage::Acquiring;
            });
        failures += !Expect(repeated_service.DeliverBase(update_request, update_source).status ==
                BackendPackLifecycleStatus::PolicyRejected && !repeated_acquisition &&
                fixture.Active().generation == 2,
            "Fresh-install entry point must not redownload or replace an existing installation");

        for (const auto& revision : {"1.0.0", "2.0.0", "3.0.0"}) {
            fixture.PrepareBase("base-replacement", "set-replacement", false, revision);
            auto replacement = fixture.Request();
            replacement.pack_id = "base-replacement";
            // Deliberately missing source: a policy rejection must happen before acquisition.
            OfflineBackendPackArtifactSource missing_source(fixture.root / "missing.zip");
            bool acquired = false;
            BackendPackLifecycleService checked_service(
                fixture.runtime, fixture.Verifier(), [] { return false; }, {},
                [&](const BackendPackLifecycleProgress& progress) {
                    acquired = acquired || progress.stage == BackendPackLifecycleStage::Acquiring;
                });
            if (std::string(revision) == "3.0.0") {
                std::ofstream(fixture.runtime / "installed-metadata/base-v2.json",
                              std::ios::trunc) << "{}";
            }
            const auto rejected = checked_service.DeliverBaseUpdate(replacement, missing_source);
            failures += !Expect(rejected.status == BackendPackLifecycleStatus::PolicyRejected &&
                    !acquired && fixture.Active().generation == 2 &&
                    fixture.Active().base_pack_id == "base-v2",
                "Downgrade, equal-version replacement, or untrusted installed evidence must reject before download");
        }
    }
    {
        Fixture fixture;
        fixture.PrepareBase();
        const auto published_launcher = fixture.root /
            std::string(CurrentRuntimeBootstrapperExecutableName());
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto&, const auto& installed, const auto&) {
                std::ofstream(published_launcher, std::ios::binary | std::ios::trunc)
                    .put('p');
                std::ofstream(
                    installed /
                        std::string(
                            CurrentRuntimeBootstrapperExecutableName()),
                    std::ios::binary | std::ios::trunc)
                    .put('x');
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "CPU base qualified before launcher tamper"};
            });
        auto request = fixture.Request();
        request.pack_id = "base-v1";
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.DeliverBase(request, source);
        std::error_code active_error;
        failures += !Expect(
            result.status == BackendPackLifecycleStatus::InstallationFailure &&
                !std::filesystem::exists(
                    fixture.runtime / "active-runtime.json", active_error) &&
                !active_error && Fixture::ReadByte(published_launcher) == 'p',
            "post-qualification launcher tampering must block activation and preserve the previous app-level launcher");
    }
    {
        Fixture fixture;
        fixture.PrepareBase();
        const auto retained_file = fixture.runtime / "base" / "incomplete-base" / "user-data.txt";
        Fixture::Touch(retained_file);
        bool acquired = false;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; }, {},
            [&](const BackendPackLifecycleProgress& progress) {
                acquired = acquired || progress.stage == BackendPackLifecycleStage::Acquiring;
            });
        auto request = fixture.Request();
        request.pack_id = "base-v1";
        OfflineBackendPackArtifactSource source(fixture.root / "missing.zip");
        const auto rejected = service.DeliverBase(request, source);
        failures += !Expect(rejected.status == BackendPackLifecycleStatus::PolicyRejected &&
                rejected.message.find("Recovery required") != std::string::npos && !acquired &&
                Fixture::ReadByte(retained_file) == '\0' &&
                !std::filesystem::exists(fixture.runtime / "active-runtime.json"),
            "Missing activation with installed files must require recovery before acquisition, without deleting data");
    }
    {
        Fixture fixture;
        fixture.PublishCatalogCache();
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; });
        VerifiedBackendPackCatalogSnapshot snapshot;
        std::string error;
        const bool read = service.ReadCatalogSnapshot(
            "2026-08-14T12:00:00Z", snapshot, error);
        failures += !Expect(
            read && error.empty() &&
                snapshot.catalog.catalog_id == "production-2026-08" &&
                snapshot.catalog_path ==
                    BackendPackCurrentCatalogPath(fixture.runtime) &&
                snapshot.records.size() == 1 &&
                snapshot.records.front().manifest.has_value() &&
                snapshot.records.front().manifest->licenses ==
                    std::vector<std::string>{"arrayfire"} &&
                snapshot.records.front().manifest->compatibility.
                    provider_types ==
                    std::vector<std::string>{"opencl-icd"} &&
                snapshot.records.front().manifest_path ==
                    BackendPackCachedManifestPath(
                        fixture.runtime, "opencl-v1"),
            "the catalog snapshot must verify deterministic cached metadata and preserve consent details");

        std::ofstream(
            BackendPackCachedManifestPath(
                fixture.runtime, "opencl-v1"),
            std::ios::binary | std::ios::app)
            .put('x');
        const bool reread = service.ReadCatalogSnapshot(
            "2026-08-14T12:00:00Z", snapshot, error);
        failures += !Expect(
            reread && error.empty() && snapshot.records.size() == 1 &&
                !snapshot.records.front().manifest.has_value() &&
                !snapshot.records.front().manifest_error.empty(),
            "an invalid cached manifest must disable only its catalog entry");
    }
    {
        Fixture fixture;
        fixture.PublishCatalogCache();
        BackendPackLifecycleService source_service(
            fixture.runtime, fixture.Verifier(), [] { return false; });
        VerifiedBackendPackCatalogSnapshot snapshot;
        std::string error;
        const auto destination = fixture.root / "published-runtime";
        const bool read = source_service.ReadCatalogSnapshot(
            "2026-08-14T12:00:00Z", snapshot, error);
        const bool published = read && PublishVerifiedBackendPackMetadata(
            fixture.trust_path, snapshot, destination, error);
        auto trust = BackendPackTrustStore::Load(
            destination / "trust" / "trusted-keys.json", error);
        bool reread = false;
        VerifiedBackendPackCatalogSnapshot installed_snapshot;
        if (trust) {
            BackendPackLifecycleService installed_service(
                destination,
                BackendPackMetadataVerifier(
                    std::move(*trust), "0.2.0", "win64", "x86_64"),
                [] { return false; });
            reread = installed_service.ReadCatalogSnapshot(
                "2026-08-14T12:00:00Z", installed_snapshot, error);
        }
        failures += !Expect(
            published && reread && installed_snapshot.records.size() == 1 &&
                installed_snapshot.records.front().manifest.has_value() &&
                !PublishVerifiedBackendPackMetadata(
                    fixture.trust_path, snapshot,
                    std::filesystem::path("relative-runtime"), error),
            "verified setup metadata must publish atomically into a distinct absolute runtime cache");
    }
    {
        Fixture fixture;
        bool saw_candidate = false;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto&, const auto& installed,
                const ActiveRuntimeState& candidate) {
                saw_candidate = std::filesystem::is_directory(installed) &&
                    candidate.generation == 2 && HasPack(candidate);
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "exact candidate qualified"};
            });
        auto request = fixture.Request();
        request.source = BackendPackDeliverySource::OfflineSibling;
        const auto result = service.Deliver(request);
        failures += !Expect(
            result.status == BackendPackLifecycleStatus::
                                 InstalledAndActivated &&
                saw_candidate && fixture.Active().generation == 2 &&
                HasPack(fixture.Active()) &&
                service.GetProgress().stage ==
                    BackendPackLifecycleStage::Complete,
            "verified delivery must qualify the prospective identity before activation (" +
                std::string(BackendPackLifecycleStatusName(result.status)) +
                ": " + result.message + ")");
        const auto rollback = service.Rollback();
        const auto removal = service.Remove("opencl", "opencl-v1");
        failures += !Expect(
            rollback.status == BackendPackLifecycleStatus::RolledBack &&
                fixture.Active().packs.empty() &&
                removal.status == BackendPackLifecycleStatus::Removed &&
                !std::filesystem::exists(
                    fixture.runtime / "packs" / "opencl" / "opencl-v1"),
            "the lifecycle facade must expose shared rollback and removal workflows (rollback=" +
                std::string(BackendPackLifecycleStatusName(rollback.status)) +
                ": " + rollback.message + ", removal=" +
                BackendPackLifecycleStatusName(removal.status) + ": " +
                removal.message + ")");
    }
    {
        Fixture fixture;
        bool qualification_called = false;
        bool qualifying_stage_seen = false;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto&, const auto&, const auto&) {
                qualification_called = true;
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "unexpected qualification"};
            },
            [&](const BackendPackLifecycleProgress& progress) {
                qualifying_stage_seen = qualifying_stage_seen ||
                    progress.stage == BackendPackLifecycleStage::Qualifying;
            });
        auto request = fixture.Request();
        request.route_verification =
            BackendPackRouteVerificationPolicy::DeferredToEngine;
        request.discard_artifact_on_success = true;
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(request, source);
        failures += !Expect(
            result.status ==
                    BackendPackLifecycleStatus::InstalledAndActivated &&
                !qualification_called && !qualifying_stage_seen &&
                !result.qualification.has_value() &&
                fixture.Active().generation == 2 &&
                HasPack(fixture.Active()) &&
                !std::filesystem::exists(
                    fixture.runtime / "cache" / "artifacts" /
                    "opencl-v1") &&
                result.message.find("CyxWiz Engine Devices") !=
                    std::string::npos,
            "deferred installer delivery must activate only integrity-verified files without running route qualification and discard its verified archive cache");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; });
        auto request = fixture.Request();
        request.repair = true;
        request.route_verification =
            BackendPackRouteVerificationPolicy::DeferredToEngine;
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(request, source);
        failures += !Expect(
            result.status == BackendPackLifecycleStatus::InvalidRequest &&
                fixture.Active().generation == 1 &&
                fixture.Active().packs.empty() &&
                !std::filesystem::exists(
                    fixture.runtime / "cache" / "artifacts"),
            "repair must reject deferred route verification before acquiring package data");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [](const auto&, const auto&, const auto&) {
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::InstalledUnqualified,
                    "operation matrix failed"};
            });
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(fixture.Request(), source);
        failures += !Expect(
            result.status ==
                    BackendPackLifecycleStatus::InstalledUnqualified &&
                fixture.Active().generation == 1 &&
                fixture.Active().packs.empty() &&
                std::filesystem::is_directory(
                    fixture.runtime / "packs" / "opencl" / "opencl-v1"),
            "failed qualification must leave a complete installed pack inactive");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [](const auto&, const auto&, const auto&) {
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::RollbackRequired,
                    "release policy requires rollback"};
            });
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(fixture.Request(), source);
        failures += !Expect(
            result.status == BackendPackLifecycleStatus::RolledBack &&
                fixture.Active().generation == 1 &&
                fixture.Active().packs.empty() &&
                !std::filesystem::exists(
                    fixture.runtime / "packs" / "opencl" / "opencl-v1"),
            "rollback-required qualification must remove a new inactive candidate and retain the old runtime");
    }
    {
        Fixture fixture;
        fixture.WriteMetadata("diagnostic");
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [](const auto&, const auto&, const auto&) {
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "diagnostic route passed"};
            });
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(fixture.Request(), source);
        failures += !Expect(
            result.status ==
                    BackendPackLifecycleStatus::InstalledUnqualified &&
                fixture.Active().packs.empty(),
            "diagnostic catalog policy must prevent normal activation even when a local probe passes");
    }
    {
        Fixture fixture;
        fixture.WriteMetadata("blocked");
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; });
        VerifiedBackendPackCatalog catalog;
        std::string error;
        const bool read = service.ReadCatalog(
            fixture.catalog_path, "2026-08-14T12:00:00Z", catalog, error);
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(fixture.Request(), source);
        failures += !Expect(
            read && catalog.packs.size() == 1 &&
                result.status ==
                    BackendPackLifecycleStatus::PolicyRejected &&
                !std::filesystem::exists(
                    fixture.runtime / "cache" / "artifacts"),
            "verified blocked catalog entries must remain browsable but must not acquire or install artifacts");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [](const auto&, const auto&, const auto&) {
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "candidate qualified"};
            });
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto installed = service.Deliver(fixture.Request(), source);
        const auto installed_file = fixture.runtime / "packs" / "opencl" /
            "opencl-v1" / "runtime" /
            CurrentArrayFireBackendPluginName("opencl");
        std::ofstream(installed_file, std::ios::binary | std::ios::trunc)
            .put('x');
        auto repair_request = fixture.Request();
        repair_request.repair = true;
        const auto repaired = service.Deliver(repair_request, source);
        failures += !Expect(
            installed.status == BackendPackLifecycleStatus::
                                    InstalledAndActivated &&
                repaired.status == BackendPackLifecycleStatus::
                                   InstalledAndActivated &&
                fixture.Active().generation == 4 &&
                HasPack(fixture.Active()) &&
                Fixture::ReadByte(installed_file) == '\0',
            "lifecycle repair must replace a corrupt active pack through a CPU-only intermediate state and requalify before reactivation (" +
                std::string(BackendPackLifecycleStatusName(repaired.status)) +
                ": " + repaired.message + ")");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto&, const auto&, const auto&) {
                auto changed = fixture.Active();
                ++changed.generation;
                std::string error;
                SaveActiveRuntimeStateAtomic(
                    fixture.runtime / "active-runtime.json", changed, error);
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified,
                    "candidate qualified before concurrent state change"};
            });
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(fixture.Request(), source);
        failures += !Expect(
            result.status ==
                    BackendPackLifecycleStatus::InstalledUnqualified &&
                fixture.Active().generation == 2 &&
                fixture.Active().packs.empty(),
            "runtime changes during qualification must make evidence stale and block activation (" +
                std::string(BackendPackLifecycleStatusName(result.status)) +
                ": " + result.message + ")");
    }
    {
        Fixture fixture;
        BackendPackLifecycleService* active_service = nullptr;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; }, {},
            [&](const BackendPackLifecycleProgress& progress) {
                if (active_service &&
                    progress.stage == BackendPackLifecycleStage::Acquiring &&
                    progress.completed_bytes > 0) {
                    active_service->Cancel();
                }
            });
        active_service = &service;
        auto request = fixture.Request();
        request.discard_operation_data_on_cancel = true;
        OfflineBackendPackArtifactSource source(fixture.archive);
        const auto result = service.Deliver(request, source);
        const auto artifact = fixture.runtime / "cache" / "artifacts" /
            "opencl-v1" / "opencl-v1.zip";
        auto partial = artifact;
        partial += ".part";
        failures += !Expect(
            result.status == BackendPackLifecycleStatus::Interrupted &&
                !std::filesystem::exists(artifact) &&
                !std::filesystem::exists(partial) &&
                !std::filesystem::exists(
                    fixture.runtime / "packs" / "opencl" / "opencl-v1") &&
                fixture.Active().packs.empty(),
            "explicit installer cancellation must discard partial, cached, staged, and unpublished pack data");
    }

    {
        // Plugin pack: signed offline delivery, activation without route
        // qualification, active-runtime.json byte-identical, then removal.
        Fixture fixture;
        fixture.PreparePlugin();
        const auto read_text = [](const std::filesystem::path& path) {
            std::ifstream stream(path, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(stream),
                               std::istreambuf_iterator<char>());
        };
        const auto runtime_before = read_text(fixture.runtime / "active-runtime.json");
        bool qualified = false;
        std::string progress_messages;
        BackendPackLifecycleService service(
            fixture.runtime, fixture.Verifier(), [] { return false; },
            [&](const auto&, const auto&, const ActiveRuntimeState&) {
                qualified = true;
                return BackendPackQualificationDecision{
                    BackendPackQualificationDisposition::Qualified, "unexpected"};
            },
            [&](const BackendPackLifecycleProgress& progress) {
                progress_messages += progress.message + "\n";
            });
        auto request = fixture.Request();
        request.pack_id = "mujoco-v1";
        request.source = BackendPackDeliverySource::OfflineSibling;
        const auto delivered = service.DeliverPlugin(request);
        ActivePluginsState plugins;
        std::string error;
        failures += !Expect(
            delivered.status == BackendPackLifecycleStatus::InstalledAndActivated && !qualified &&
                LoadActivePluginsState(fixture.runtime / kActivePluginsFileName, plugins,
                                       error) &&
                plugins.plugins.size() == 1 &&
                plugins.plugins.front().plugin_id == "com.cyxwiz.simulation.mujoco" &&
                std::filesystem::is_regular_file(
                    PluginPackDirectory(fixture.runtime, "com.cyxwiz.simulation.mujoco",
                                        "mujoco-v1") / "bin" / "mujoco.dll") &&
                read_text(fixture.runtime / "active-runtime.json") == runtime_before,
            "a plugin pack must deliver and activate without touching the compute runtime (" +
                std::string(BackendPackLifecycleStatusName(delivered.status)) + ": " +
                delivered.message + ")");

        VerifiedBackendPackManifest evidence;
        failures += !Expect(
            ReadInstalledBackendPackMetadata(fixture.runtime, "mujoco-v1",
                                             BackendPackManifestKind::PluginPack,
                                             fixture.Verifier(), evidence, error) &&
                evidence.plugin_id == "com.cyxwiz.simulation.mujoco" &&
                evidence.plugin_name == "Simulation (MuJoCo)" &&
                evidence.plugin_description ==
                    "Physics simulation for robotics and RL training.",
            "plugin delivery must retain signed installed-version evidence, with the "
            "plugin's own name and description");

        // The installed add-on against its signed inventory: the check the
        // Engine runs before it loads the pack, and the add-on cards' Damaged.
        {
            const auto folder = PluginPackDirectory(
                fixture.runtime, "com.cyxwiz.simulation.mujoco", "mujoco-v1");
            VerifiedBackendPackManifest installed;
            failures += !Expect(
                VerifyInstalledPluginPack(fixture.runtime, "com.cyxwiz.simulation.mujoco",
                                          "mujoco-v1", fixture.Verifier(), installed, error) &&
                    installed.components.size() == 3 &&
                    CheckInstalledPackFiles(folder, installed.components).ok() &&
                    CheckInstalledPackFiles(folder, installed.components).files_checked == 3,
                "a delivered add-on must verify with its signed inventory (" + error + ")");

            const auto finding = [&](const std::string& path, PackFileFault fault) {
                const auto check = CheckInstalledPackFiles(folder, installed.components);
                return std::any_of(check.findings.begin(), check.findings.end(),
                                   [&](const PackFileFinding& item) {
                                       return item.relative_path == path && item.fault == fault;
                                   });
            };
            const auto write_byte = [](const std::filesystem::path& path, char value) {
                std::ofstream(path, std::ios::binary | std::ios::trunc).put(value);
            };
            // Same size, other contents: the reason names the file.
            write_byte(folder / "bin" / "mujoco.dll", '\x01');
            PackFileFault fault = PackFileFault::None;
            std::string file_error;
            failures += !Expect(
                finding("bin/mujoco.dll", PackFileFault::ContentDiffers) &&
                    !VerifyPackComponentFile(folder / "bin" / "mujoco.dll",
                                             *std::find_if(installed.components.begin(),
                                                           installed.components.end(),
                                                           [](const VerifiedPackComponent& item) {
                                                               return item.relative_path == "bin/mujoco.dll";
                                                           }),
                                             file_error, {}, &fault) &&
                    fault == PackFileFault::ContentDiffers &&
                    file_error.find("bin/mujoco.dll") != std::string::npos,
                "a changed add-on library of the same size must be refused, naming the file");
            write_byte(folder / "bin" / "mujoco.dll", '\0');

            std::filesystem::rename(folder / "THIRD_PARTY_LICENSES" / "MuJoCo" / "LICENSE.txt",
                                    fixture.root / "LICENSE.aside");
            failures += !Expect(
                finding("THIRD_PARTY_LICENSES/MuJoCo/LICENSE.txt", PackFileFault::Missing),
                "a missing add-on component must be refused");
            std::filesystem::rename(fixture.root / "LICENSE.aside",
                                    folder / "THIRD_PARTY_LICENSES" / "MuJoCo" / "LICENSE.txt");

            write_byte(folder / "bin" / "extra.dll", '\0');
            failures += !Expect(finding("bin/extra.dll", PackFileFault::NotListed),
                                "an unlisted library in an add-on folder must be refused");
            std::filesystem::remove(folder / "bin" / "extra.dll");
            write_byte(folder / "notes.txt", '\0');
            failures += !Expect(finding("notes.txt", PackFileFault::NotListed),
                                "an unlisted file of any kind in an add-on folder must be refused");
            std::filesystem::remove(folder / "notes.txt");
            failures += !Expect(CheckInstalledPackFiles(folder, installed.components).ok(),
                                "the restored add-on must verify again");

            // A folder inside that cannot be listed refuses the pack; the
            // check never throws (at Engine start that would end the Engine).
            const auto locked = folder / "locked";
            std::filesystem::create_directories(locked);
            if (DenyListing(locked)) {
                bool threw = false;
                PackFilesCheck unreadable;
                try {
                    unreadable = CheckInstalledPackFiles(folder, installed.components);
                } catch (...) {
                    threw = true;
                }
                AllowListing(locked);
                failures += !Expect(!threw && !unreadable.ok() && !unreadable.error.empty(),
                                    "an add-on folder that cannot be listed must be refused, not throw (" +
                                        unreadable.error + ")");
            } else {
                std::cout << "SKIP: listing of a folder cannot be denied here\n";
            }
            std::filesystem::remove_all(locked);

            VerifiedBackendPackManifest other;
            failures += !Expect(
                !VerifyInstalledPluginPack(fixture.runtime, "com.example.other", "mujoco-v1",
                                           fixture.Verifier(), other, error),
                "signed metadata of another plugin must be refused");

            // A revoked pack key refuses the installed metadata.
            std::ifstream trust_stream(fixture.trust_path);
            Json trust = Json::parse(trust_stream);
            for (auto& key : trust["keys"]) key["revoked"] = key["key_id"] == "pack-2026";
            const auto revoked_path = fixture.root / "revoked-keys.json";
            WriteJson(revoked_path, trust);
            auto revoked_trust = BackendPackTrustStore::Load(revoked_path, error);
            failures += !Expect(
                revoked_trust &&
                    !VerifyInstalledPluginPack(
                        fixture.runtime, "com.cyxwiz.simulation.mujoco", "mujoco-v1",
                        BackendPackMetadataVerifier(std::move(*revoked_trust), "0.2.0", "win64",
                                                    "x86_64"),
                        other, error),
                "add-on metadata signed by a revoked key must be refused");

            // No installed metadata (nor the cached manifest older installs use).
            const std::filesystem::path evidence_files[] = {
                fixture.runtime / "installed-metadata" / "mujoco-v1.json",
                fixture.runtime / "catalogs" / "manifests" / "mujoco-v1.json"};
            for (std::size_t index = 0; index < 2; ++index) {
                std::error_code ignored;
                std::filesystem::rename(evidence_files[index],
                                        fixture.root / ("evidence-" + std::to_string(index)), ignored);
            }
            failures += !Expect(
                !VerifyInstalledPluginPack(fixture.runtime, "com.cyxwiz.simulation.mujoco",
                                           "mujoco-v1", fixture.Verifier(), other, error),
                "an add-on with no installed metadata must be refused");
            for (std::size_t index = 0; index < 2; ++index) {
                std::error_code ignored;
                std::filesystem::rename(fixture.root / ("evidence-" + std::to_string(index)),
                                        evidence_files[index], ignored);
            }
        }

        // After a CPU base update the add-on is installed for another base:
        // its retained manifest is still read, so its card keeps its version.
        auto updated_base = fixture.Active();
        updated_base.base_pack_id = "base-v2";
        VerifiedBackendPackCatalogSnapshot installed_snapshot;
        service.ReadInstalledMetadata(fixture.runtime, updated_base,
                                      installed_snapshot);
        failures += !Expect(
            LoadActivePluginsState(fixture.runtime / kActivePluginsFileName, plugins,
                                   error) &&
                plugins.base_pack_id != updated_base.base_pack_id &&
                std::any_of(installed_snapshot.installed_manifests.begin(),
                            installed_snapshot.installed_manifests.end(),
                            [](const VerifiedBackendPackManifest& manifest) {
                                return manifest.pack_id == "mujoco-v1" &&
                                       manifest.kind ==
                                           BackendPackManifestKind::PluginPack &&
                                       !manifest.package_version.empty();
                            }),
            "installed metadata must include a plugin pack installed for another base");

        // A plugin manifest is never delivered as a backend pack.
        const auto as_backend = service.Deliver(request);
        failures += !Expect(as_backend.status == BackendPackLifecycleStatus::MetadataFailure,
                            "backend delivery must reject a plugin manifest");

        const auto removed = service.RemovePlugin("com.cyxwiz.simulation.mujoco", "mujoco-v1");
        failures += !Expect(
            removed.status == BackendPackLifecycleStatus::Removed &&
                !std::filesystem::exists(PluginPackDirectory(
                    fixture.runtime, "com.cyxwiz.simulation.mujoco", "mujoco-v1")) &&
                LoadActivePluginsState(fixture.runtime / kActivePluginsFileName, plugins,
                                       error) &&
                plugins.plugins.empty() &&
                read_text(fixture.runtime / "active-runtime.json") == runtime_before,
            "plugin removal must deactivate and delete the plugin pack only");
        // Plugin packs have no route qualification: their messages say so.
        failures += !Expect(
            progress_messages.find("route qualification") == std::string::npos &&
                progress_messages.find("Plugin pack installed, not active yet") != std::string::npos &&
                removed.message == "Plugin pack removed",
            "plugin delivery and removal must use plugin-pack wording: " + removed.message +
                "\n" + progress_messages);
    }
    {
        // Only a supported plugin pack is delivered; the catalog snapshot lists it.
        Fixture fixture;
        fixture.PreparePlugin("diagnostic");
        BackendPackLifecycleService service(fixture.runtime, fixture.Verifier(),
                                            [] { return false; });
        auto request = fixture.Request();
        request.pack_id = "mujoco-v1";
        request.source = BackendPackDeliverySource::OfflineSibling;
        const auto rejected = service.DeliverPlugin(request);
        failures += !Expect(
            rejected.status == BackendPackLifecycleStatus::PolicyRejected &&
                !std::filesystem::exists(fixture.runtime / "plugins"),
            "a diagnostic plugin pack must not be delivered");

        fixture.PreparePlugin();
        const auto cached_catalog = BackendPackCurrentCatalogPath(fixture.runtime);
        const auto cached_manifest = BackendPackCachedManifestPath(fixture.runtime, "mujoco-v1");
        std::filesystem::create_directories(cached_manifest.parent_path());
        std::filesystem::copy_file(fixture.catalog_path, cached_catalog,
                                   std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy_file(fixture.manifest_path, cached_manifest,
                                   std::filesystem::copy_options::overwrite_existing);
        VerifiedBackendPackCatalogSnapshot snapshot;
        std::string error;
        failures += !Expect(
            service.ReadCatalogSnapshot("2026-08-14T12:00:00Z", snapshot, error) &&
                snapshot.records.size() == 1 && snapshot.records.front().manifest &&
                snapshot.records.front().manifest->kind == BackendPackManifestKind::PluginPack,
            "the catalog snapshot must verify a cached plugin manifest: " +
                (snapshot.records.empty() ? error : snapshot.records.front().manifest_error));
    }
    if (failures == 0) {
        std::cout << "backend pack lifecycle service contract tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
