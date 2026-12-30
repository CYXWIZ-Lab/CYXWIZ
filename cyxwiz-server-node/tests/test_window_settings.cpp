// What the node's window remembers of its own: how it looks, and what it said once.
#include "core/window_settings.h"

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <fstream>
#include <string>

using namespace cyxwiz::servernode::core;
namespace fs = std::filesystem;

namespace {

struct Folder {
    fs::path path = fs::temp_directory_path() /
                    ("cyxwiz-window-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~Folder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

}  // namespace

TEST_CASE("The window keeps how it looks and what it said once", "[window]") {
    const Folder folder;
    const auto file = folder.path / "server-node" / "window.json";
    CHECK(ReadWindowSettings(file) == WindowSettings{});  // dark, and the note still to come

    REQUIRE(WriteWindowSettings(file, {true, true}));  // makes the folder of a new machine
    CHECK(ReadWindowSettings(file) == WindowSettings{true, true});
    REQUIRE(WriteWindowSettings(file, {false, true}));
    CHECK(ReadWindowSettings(file) == WindowSettings{false, true});
    CHECK_FALSE(WriteWindowSettings({}, {}));  // a system that names no profile
}

TEST_CASE("A window file that was written by hand never stops the window", "[window]") {
    const Folder folder;
    fs::create_directories(folder.path);
    const auto file = folder.path / "window.json";
    for (const char* text : {"", "not json", "[]", "{\"appearance\": 3, \"knows_node_goes_on\": \"yes\"}"}) {
        CAPTURE(text);
        std::ofstream(file) << text;
        CHECK(ReadWindowSettings(file) == WindowSettings{});
    }
    std::ofstream(file) << "{\"appearance\": \"light\"}";
    CHECK(ReadWindowSettings(file) == WindowSettings{true, false});
}
