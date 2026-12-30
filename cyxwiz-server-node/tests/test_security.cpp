// test_security.cpp - Unit tests for security components
// Tests API key management, rate limiting, the Docker wrapper

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_session.hpp>
#include <thread>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <atomic>

#include "../src/api/api_key_manager.h"
#include "../src/api/rate_limiter.h"
#include "../src/security/docker_manager.h"

using namespace cyxwiz::servernode::api;
using namespace cyxwiz::servernode::security;

namespace fs = std::filesystem;

namespace {

std::atomic_uint64_t g_temp_counter{0};

class TempPath {
public:
    TempPath(const std::string& prefix, const std::string& extension) {
        const auto id = g_temp_counter.fetch_add(1, std::memory_order_relaxed);
        path_ = fs::temp_directory_path() /
            (prefix + "_" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             "_" + std::to_string(id) + extension);
    }

    ~TempPath() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    const fs::path& Path() const {
        return path_;
    }

    std::string String() const {
        return path_.string();
    }

private:
    fs::path path_;
};

void RemoveNoThrow(const fs::path& path) {
    std::error_code ec;
    fs::remove_all(path, ec);
}

} // namespace

// ========== API Key Manager Tests ==========

TEST_CASE("API Key Manager - Key Generation", "[security][api-key]") {
    // Use temp file for tests
    TempPath test_storage("cyxwiz_api_keys", ".json");
    APIKeyManager manager(test_storage.String());

    SECTION("Generated key has correct format") {
        auto result = manager.CreateKey("test-key");

        REQUIRE(result.success);
        REQUIRE_FALSE(result.key_id.empty());
        REQUIRE_FALSE(result.full_key.empty());

        // Key format: cyx_sk_live_[32 chars]
        REQUIRE(result.full_key.substr(0, 12) == "cyx_sk_live_");
        REQUIRE(result.full_key.length() == 44);  // 12 prefix + 32 random
    }

    SECTION("Generated keys are unique") {
        auto result1 = manager.CreateKey("key1");
        auto result2 = manager.CreateKey("key2");

        REQUIRE(result1.full_key != result2.full_key);
        REQUIRE(result1.key_id != result2.key_id);
    }

    SECTION("Key validation works") {
        auto result = manager.CreateKey("validate-test");
        REQUIRE(result.success);

        // Valid key should pass
        REQUIRE(manager.ValidateKey(result.full_key));

        // Invalid key should fail
        REQUIRE_FALSE(manager.ValidateKey("cyx_sk_live_invalidkey123"));
        REQUIRE_FALSE(manager.ValidateKey(""));
        REQUIRE_FALSE(manager.ValidateKey("some_random_string"));
    }
}

TEST_CASE("API Key Manager - Key Revocation", "[security][api-key]") {
    TempPath test_storage("cyxwiz_api_keys_revoke", ".json");
    APIKeyManager manager(test_storage.String());

    SECTION("Revoked keys are rejected") {
        auto result = manager.CreateKey("to-revoke");
        REQUIRE(result.success);

        // Key should work initially
        REQUIRE(manager.ValidateKey(result.full_key));

        // Revoke the key
        REQUIRE(manager.RevokeKey(result.key_id));

        // Key should now fail validation
        REQUIRE_FALSE(manager.ValidateKey(result.full_key));
    }

    SECTION("Revoking non-existent key returns false") {
        REQUIRE_FALSE(manager.RevokeKey("non-existent-id"));
    }
}

TEST_CASE("API Key Manager - Model Access Control", "[security][api-key]") {
    TempPath test_storage("cyxwiz_api_keys_models", ".json");
    APIKeyManager manager(test_storage.String());

    SECTION("Key with model restrictions") {
        std::vector<std::string> allowed_models = {"model-a", "model-b"};
        auto result = manager.CreateKey("restricted-key", 60, allowed_models);
        REQUIRE(result.success);

        // Allowed models should pass
        REQUIRE(manager.ValidateKeyForModel(result.full_key, "model-a"));
        REQUIRE(manager.ValidateKeyForModel(result.full_key, "model-b"));

        // Disallowed model should fail
        REQUIRE_FALSE(manager.ValidateKeyForModel(result.full_key, "model-c"));
    }

    SECTION("Key without restrictions accesses any model") {
        auto result = manager.CreateKey("unrestricted-key");
        REQUIRE(result.success);

        REQUIRE(manager.ValidateKeyForModel(result.full_key, "any-model"));
        REQUIRE(manager.ValidateKeyForModel(result.full_key, "another-model"));
    }
}

TEST_CASE("API Key Manager - Persistence", "[security][api-key]") {
    TempPath test_storage("cyxwiz_api_keys_persist", ".json");

    std::string saved_key;
    std::string saved_key_id;

    // Create key with first manager
    {
        APIKeyManager manager1(test_storage.String());
        auto result = manager1.CreateKey("persist-test");
        REQUIRE(result.success);
        saved_key = result.full_key;
        saved_key_id = result.key_id;
    }

    // Verify with new manager instance (loads from file)
    {
        APIKeyManager manager2(test_storage.String());
        manager2.Load();  // Must explicitly load keys from file
        REQUIRE(manager2.ValidateKey(saved_key));

        auto key_info = manager2.GetKey(saved_key_id);
        REQUIRE(key_info != nullptr);
        REQUIRE(key_info->name == "persist-test");
    }

}

TEST_CASE("API Key Manager - SHA256 Hashing", "[security][api-key]") {
    SECTION("Hashing produces consistent results") {
        std::string input = "test_input_string";
        std::string hash1 = APIKeyManager::SHA256Hash(input);
        std::string hash2 = APIKeyManager::SHA256Hash(input);

        REQUIRE(hash1 == hash2);
        REQUIRE(hash1.length() == 64);  // 256 bits = 64 hex chars
    }

    SECTION("Different inputs produce different hashes") {
        std::string hash1 = APIKeyManager::SHA256Hash("input1");
        std::string hash2 = APIKeyManager::SHA256Hash("input2");

        REQUIRE(hash1 != hash2);
    }
}

// ========== Rate Limiter Tests ==========

TEST_CASE("Rate Limiter - Basic Limiting", "[security][rate-limit]") {
    RateLimiter limiter;

    SECTION("Requests under limit pass") {
        const int rpm_limit = 10;

        for (int i = 0; i < rpm_limit; i++) {
            REQUIRE(limiter.Allow("test-key", rpm_limit));
        }
    }

    SECTION("Requests over limit are blocked") {
        const int rpm_limit = 5;

        // Use up all requests
        for (int i = 0; i < rpm_limit; i++) {
            REQUIRE(limiter.Allow("over-limit-key", rpm_limit));
        }

        // 6th request should be blocked
        REQUIRE_FALSE(limiter.Allow("over-limit-key", rpm_limit));
    }

    SECTION("Different keys have separate limits") {
        const int rpm_limit = 3;

        // Key A uses all requests
        for (int i = 0; i < rpm_limit; i++) {
            limiter.Allow("key-a", rpm_limit);
        }

        // Key B should still have its full quota
        REQUIRE(limiter.Allow("key-b", rpm_limit));
    }
}

TEST_CASE("Rate Limiter - Rate Limit Result", "[security][rate-limit]") {
    RateLimiter limiter;

    SECTION("Check returns remaining quota") {
        const int rpm_limit = 10;

        auto result1 = limiter.Check("quota-key", rpm_limit);
        REQUIRE(result1.remaining == rpm_limit);
        REQUIRE(result1.limit == rpm_limit);

        // Use some requests
        limiter.Allow("quota-key", rpm_limit);
        limiter.Allow("quota-key", rpm_limit);
        limiter.Allow("quota-key", rpm_limit);

        auto result2 = limiter.Check("quota-key", rpm_limit);
        REQUIRE(result2.remaining == rpm_limit - 3);
    }

    SECTION("Reset time is provided when limited") {
        const int rpm_limit = 2;

        limiter.Allow("reset-key", rpm_limit);
        limiter.Allow("reset-key", rpm_limit);

        auto result = limiter.Check("reset-key", rpm_limit);
        REQUIRE(result.remaining == 0);
        REQUIRE(result.retry_after > 0);
        REQUIRE(result.retry_after <= 60);  // At most 60 seconds
    }
}

TEST_CASE("Rate Limiter - Global Singleton", "[security][rate-limit]") {
    auto& limiter1 = GlobalRateLimiter::Instance();
    auto& limiter2 = GlobalRateLimiter::Instance();

    REQUIRE(&limiter1 == &limiter2);
}

// ========== Docker Manager Tests ==========

TEST_CASE("Docker Manager - Availability Check", "[security][docker]") {
    DockerManager docker;

    // Docker may or may not be available on test machine
    if (docker.IsAvailable()) {
        REQUIRE_FALSE(docker.GetDockerVersion().empty());
    }
}

TEST_CASE("Docker Manager - Container Config", "[security][docker]") {
    ContainerConfig config;

    SECTION("Default configuration") {
        REQUIRE(config.memory_limit_mb == 4096);
        REQUIRE(config.cpu_quota == 1.0f);
        REQUIRE_FALSE(config.network_enabled);
        REQUIRE_FALSE(config.gpu_enabled);
    }

    SECTION("Custom configuration") {
        config.memory_limit_mb = 8192;
        config.cpu_quota = 0.5f;
        config.network_enabled = true;
        config.gpu_enabled = true;
        config.port = 8080;

        REQUIRE(config.memory_limit_mb == 8192);
        REQUIRE(config.cpu_quota == 0.5f);
        REQUIRE(config.network_enabled);
        REQUIRE(config.gpu_enabled);
        REQUIRE(config.port == 8080);
    }
}

TEST_CASE("Docker Manager - Singleton", "[security][docker]") {
    auto& docker1 = DockerManagerSingleton::Instance();
    auto& docker2 = DockerManagerSingleton::Instance();

    REQUIRE(&docker1 == &docker2);
}

// Main function to run tests
int main(int argc, char* argv[]) {
    return Catch::Session().run(argc, argv);
}
