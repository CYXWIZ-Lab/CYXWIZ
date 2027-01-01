// A secret, such as the ticket for a training group, comes from a file kept to its owner,
// never the command line: every user of the machine can read the process list.
#include "core/secret_file.h"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>

using cyxwiz::servernode::core::ReadSecretFile;
using cyxwiz::servernode::core::RewriteFile;
using cyxwiz::servernode::core::WriteSecretFile;
namespace fs = std::filesystem;

namespace {

// A fresh folder for one test, removed afterwards.
struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("cyxwiz-secret-test-" + std::to_string(std::random_device{}()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

fs::path WriteFile(const fs::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary) << text;
#ifndef _WIN32
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
#endif
    return path;
}

std::string ReadText(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST_CASE("a secret is written for its owner only, whole or not at all", "[secret_file]") {
    TempDir dir;
    const auto path = dir.path / "made" / "secret";
    REQUIRE(WriteSecretFile(path, "first").empty());
    CHECK(ReadSecretFile(path).secret == "first");  // it refuses a file others can read
    REQUIRE(WriteSecretFile(path, "second").empty());
    CHECK(ReadSecretFile(path).secret == "second");
    CHECK_FALSE(fs::exists(dir.path / "made" / "secret.new"));

    WriteFile(dir.path / "made" / "secret.new", "left by a crash");
    REQUIRE(WriteSecretFile(path, "third").empty());
    CHECK(ReadSecretFile(path).secret == "third");

    // Where nothing can be put, it says so and leaves what is there
    fs::create_directories(dir.path / "folder" / "inside");
    CHECK_FALSE(WriteSecretFile(dir.path / "folder", "text").empty());
    CHECK(fs::exists(dir.path / "folder" / "inside"));
    CHECK_FALSE(fs::exists(dir.path / "folder.new"));
}

TEST_CASE("a secret's file is named as it is, with any letters", "[secret_file]") {
    TempDir dir;
    const auto name = u8"J\u00FCrgen \u6771\u4EAC";
    const std::string text(name, name + std::char_traits<char8_t>::length(name));
    CHECK(ReadSecretFile(dir.path / name).error.find(text + " does not exist") != std::string::npos);
    CHECK(ReadSecretFile(WriteFile(dir.path / name, " \n")).error.find(text + " is empty") != std::string::npos);
}

TEST_CASE("a file that others read keeps its rights when it is written again", "[secret_file]") {
    TempDir dir;
    const auto path = WriteFile(dir.path / "settings", "first");
#ifndef _WIN32
    const auto rights = fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read;
    fs::permissions(path, rights, fs::perm_options::replace);
#endif
    REQUIRE(RewriteFile(path, "second").empty());
    CHECK(ReadText(path) == "second");
    CHECK_FALSE(fs::exists(dir.path / "settings.new"));
#ifndef _WIN32
    CHECK(fs::status(path).permissions() == rights);
#endif
    REQUIRE(RewriteFile(dir.path / "made" / "settings", "new").empty());  // there was none
    CHECK(ReadText(dir.path / "made" / "settings") == "new");

    std::error_code ec;
    fs::create_symlink("settings", dir.path / "link", ec);
    if (ec) return;  // Windows lets only some users make one
    REQUIRE(RewriteFile(dir.path / "link", "third").empty());
    CHECK(fs::is_symlink(dir.path / "link"));
    CHECK(ReadText(path) == "third");
    fs::create_symlink("circle", dir.path / "circle");
    CHECK_FALSE(RewriteFile(dir.path / "circle", "text").empty());
    CHECK(fs::is_symlink(dir.path / "circle"));
}

TEST_CASE("the secret is read without its line end or surrounding spaces", "[secret_file]") {
    TempDir dir;
    const auto result = ReadSecretFile(WriteFile(dir.path / "p2p.secret", "  abc123\r\n"));
    CHECK(result.error.empty());
    CHECK(result.secret == "abc123");
}

TEST_CASE("a missing or empty secret file is refused", "[secret_file]") {
    TempDir dir;
    CHECK_FALSE(ReadSecretFile(dir.path / "missing.secret").error.empty());
    CHECK_FALSE(ReadSecretFile(WriteFile(dir.path / "empty.secret", " \n")).error.empty());
    CHECK_FALSE(ReadSecretFile(dir.path).error.empty());  // a folder, not a file
}

#ifndef _WIN32
TEST_CASE("a secret file other users can read is refused", "[secret_file]") {
    TempDir dir;
    const auto path = WriteFile(dir.path / "p2p.secret", "abc123\n");
    fs::permissions(path, fs::perms::group_read | fs::perms::others_read, fs::perm_options::add);
    const auto result = ReadSecretFile(path);
    CHECK(result.secret.empty());
    CHECK(result.error.find("chmod 600") != std::string::npos);
}
#endif
