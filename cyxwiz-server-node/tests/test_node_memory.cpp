// What the node keeps over a restart: its id and sign-in at one server, and
// what its owner lends.
#include "core/node_memory.h"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

using namespace cyxwiz::servernode::core;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("cyxwiz-node-memory-" + std::to_string(std::random_device{}()));
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

NodeMemory Lending(const std::string& server) {
    NodeMemory memory;
    memory.server = server;
    memory.node_id = "node-1";
    memory.sign_in = "a token";
    memory.takes_part = true;
    memory.devices = {{true, 0, "Graphics card", true, 8192, 6144, 0, 2}, {false, 0, "Processor", false, 0, 0, 6, 1}};
    return memory;
}

}  // namespace

TEST_CASE("The node remembers over a restart", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "server-node" / "node.json";  // the folder is made
    {
        NodeMemoryFile file(path);
        CHECK(file.Load("https://one.example") == NodeMemory{"https://one.example", {}, {}, false, {}});
        CHECK_FALSE(fs::exists(path));  // nothing to remember yet
        CHECK(file.Change([](NodeMemory& memory) { memory = Lending("https://one.example"); }));
    }
    NodeMemoryFile file(path);
    CHECK(file.Load("https://one.example") == Lending("https://one.example"));
    CHECK(file.Get() == Lending("https://one.example"));
    CHECK_FALSE(fs::exists(dir.path / "server-node" / "node.json.new"));
#ifndef _WIN32
    CHECK((fs::status(path).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
#endif
}

TEST_CASE("Another server gets a new node with the same choice of devices", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile(path).Change([](NodeMemory& memory) { memory = Lending("https://one.example"); });
    NodeMemoryFile file(path);
    const auto memory = file.Load("https://two.example");
    CHECK(memory.server == "https://two.example");
    CHECK(memory.node_id.empty());
    CHECK(memory.sign_in.empty());
    CHECK_FALSE(memory.takes_part);
    CHECK(memory.devices == Lending("").devices);
}

TEST_CASE("The file is written when something changed, and only then", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile file(path);
    CHECK(file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; }));
    const auto written = fs::last_write_time(path);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; }));
    CHECK(fs::last_write_time(path) == written);
}

TEST_CASE("A broken file starts the node anew instead of stopping it", "[node_memory]") {
    TempDir dir;
    fs::create_directories(dir.path);
    const auto path = dir.path / "node.json";
    for (const char* text : {"", "{\"sign_in\": \"a tok", "[]", "{\"sign_in\": 5}", "{\"devices\": [7]}"}) {
        INFO(text);
        std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
        NodeMemoryFile file(path);
        CHECK(file.Load("https://one.example") == NodeMemory{"https://one.example", {}, {}, false, {}});
        CHECK(file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; }));
        CHECK(NodeMemoryFile(path).Load("https://one.example").sign_in == "a token");
    }
}

TEST_CASE("A node without a place for its file still works", "[node_memory]") {
    TempDir dir;
    fs::create_directories(dir.path);
    std::ofstream(dir.path / "taken") << "a file, not a folder";
    NodeMemoryFile file(dir.path / "taken" / "node.json");
    file.Load("https://one.example");
    CHECK_FALSE(file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; }));
    CHECK(file.Get().sign_in == "a token");

    NodeMemoryFile none;
    CHECK(none.Change([](NodeMemory& memory) { memory.sign_in = "a token"; }));
    CHECK(none.Get().sign_in == "a token");
}

TEST_CASE("A device name that is no UTF-8 does not keep the rest from being saved", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    CHECK(NodeMemoryFile(path).Change([](NodeMemory& memory) {
        memory = Lending("https://one.example");
        memory.devices[0].name = "Card \xae";
    }));
    CHECK(NodeMemoryFile(path).Load("https://one.example").sign_in == "a token");
}

TEST_CASE("Two threads change different things and both stay", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile file(path);
    file.Load("https://one.example");
    std::thread signs([&] {
        for (int i = 0; i < 40; ++i) file.Change([&](NodeMemory& memory) { memory.sign_in = "token " + std::to_string(i); });
    });
    for (int i = 0; i < 40; ++i) file.Change([&](NodeMemory& memory) { memory.node_id = "node " + std::to_string(i); });
    signs.join();
    const auto memory = NodeMemoryFile(path).Load("https://one.example");
    CHECK(memory.sign_in == "token 39");
    CHECK(memory.node_id == "node 39");
}
