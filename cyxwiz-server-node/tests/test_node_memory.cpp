// What the node keeps over a restart: its id and sign-in at one server, and
// what its owner lends.
#include "core/node_memory.h"

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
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

constexpr std::chrono::seconds kLong{120};  // a busy disk

constexpr const char* kAccounts = "https://one.example/api";

NodeMemory Anew() {
    NodeMemory memory;
    memory.server = "https://one.example";
    memory.accounts = kAccounts;
    return memory;
}

NodeMemory Lending(const std::string& server) {
    NodeMemory memory;
    memory.server = server;
    memory.accounts = kAccounts;
    memory.node_id = "node-1";
    memory.sign_in = "a token";
    memory.takes_part = true;
    memory.devices = {{true, 0, "Graphics card", true, 8192, 6144, 0, 2, true}, {false, 0, "Processor", false, 0, 0, 6, 1}};
    memory.trials = {{"arrayfire_cuda:0", "1.0.8, uuid:one, driver 560.1", "no card"}, {"arrayfire_cpu:0", "1.0.8, , driver ", ""}};
    memory.machine_id = "node-1";
    memory.machine_key = "a key";
    memory.machine_account = "ada";
    memory.signed_out = "This account is suspended";
    memory.models = {{"model-1", "Flowers", "D:/models/Bl\xC3\xBCten.cyxmodel", "cyxmodel", 0, 0, 812345, 1798300000, 432013312},
                     {"model-2", "Answers", "/home/ada/small.gguf", "gguf", 20, 4096, 90000000, 1798300001, 0}};
    return memory;
}

// The devices as another place gets them: who can reserve the machine is not the same there
std::vector<ChosenDevice> ForAnotherPlace(std::vector<ChosenDevice> devices) {
    for (auto& device : devices) device.not_closed_in = false;
    return devices;
}

}  // namespace

TEST_CASE("The node remembers over a restart", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "server-node" / "node.json";  // the folder is made
    {
        NodeMemoryFile file(path);
        CHECK(file.Load("https://one.example", kAccounts) == Anew());
        CHECK_FALSE(fs::exists(path));  // nothing to remember yet
        file.Change([](NodeMemory& memory) { memory = Lending("https://one.example"); });
    }  // written when the node ends, at the latest
    NodeMemoryFile file(path);
    CHECK(file.Load("https://one.example", kAccounts) == Lending("https://one.example"));
    CHECK(file.Get() == Lending("https://one.example"));
    CHECK_FALSE(fs::exists(dir.path / "server-node" / "node.json.new"));
#ifndef _WIN32
    CHECK((fs::status(path).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
#endif
}

TEST_CASE("Another server gets a new node with the same devices and models", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile(path).Change([](NodeMemory& memory) { memory = Lending("https://one.example"); });
    NodeMemoryFile file(path);
    const auto memory = file.Load("https://two.example", kAccounts);
    CHECK(memory.server == "https://two.example");
    CHECK(memory.node_id.empty());
    CHECK(memory.sign_in.empty());
    CHECK(memory.ticket_keys.empty());  // another server signs with another key
    CHECK_FALSE(memory.takes_part);
    CHECK(memory.devices == ForAnotherPlace(Lending("").devices));
    CHECK(memory.trials == Lending("").trials);
    CHECK(memory.models == Lending("").models);  // its owner's own, whatever the server
    CHECK(memory.machine_id.empty());
    CHECK(memory.machine_key.empty());
    CHECK(memory.machine_account.empty());
    CHECK(memory.signed_out.empty());

    // The file changes when the node says so, not by reading it
    const auto text = [&] {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    CHECK(text().find("a token") != std::string::npos);
    file.Save();
    REQUIRE(file.Saved(kLong));
    CHECK(text().find("a token") == std::string::npos);
    CHECK(text().find("https://two.example") != std::string::npos);
    CHECK(text().find("Graphics card") != std::string::npos);
}

TEST_CASE("What one accounts service gave goes to no other one", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile(path).Change([](NodeMemory& memory) { memory = Lending("https://one.example"); });
    CHECK(NodeMemoryFile(path).Load("https://one.example", kAccounts) == Lending("https://one.example"));
    auto expected = Anew();
    expected.accounts = "https://two.example/api";
    expected.devices = ForAnotherPlace(Lending("").devices);
    expected.trials = Lending("").trials;
    expected.models = Lending("").models;
    CHECK(NodeMemoryFile(path).Load("https://one.example", "https://two.example/api") == expected);
}

TEST_CASE("A file of the version before the machine's key, the accounts service and the models still counts", "[node_memory]") {
    TempDir dir;
    fs::create_directories(dir.path);
    const auto path = dir.path / "node.json";
    std::ofstream(path, std::ios::binary) << R"({
  "devices": [
    {"cores_lent": 0, "device_id": 0, "gpu": true, "lent": true, "memory_lent_mb": 6144, "memory_total_mb": 8192,
     "name": "Graphics card", "priority": 2},
    {"cores_lent": 6, "device_id": 0, "gpu": false, "lent": false, "memory_lent_mb": 0, "memory_total_mb": 0,
     "name": "Processor", "priority": 1}
  ],
  "node_id": "node-1",
  "offline_since": 0,
  "server": "https://one.example",
  "sign_in": "a token",
  "takes_part": true
})";
    auto expected = Lending("https://one.example");
    expected.machine_id = expected.machine_key = expected.machine_account = expected.signed_out = "";
    expected.models.clear();
    expected.trials.clear();
    expected.devices = ForAnotherPlace(expected.devices);  // nobody was asked
    {
        NodeMemoryFile file(path);
        CHECK(file.Load("https://one.example", kAccounts) == expected);  // its owner stays signed in
        file.Save();
        REQUIRE(file.Saved(kLong));
    }
    // From then on it belongs to the service it was signed in at
    CHECK(NodeMemoryFile(path).Load("https://one.example", kAccounts) == expected);
    CHECK(NodeMemoryFile(path).Load("https://one.example", "https://two.example/api").sign_in.empty());
}

TEST_CASE("The file is written when something changed, and only then", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile file(path);
    file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; });
    REQUIRE(file.Saved(kLong));
    const auto written = fs::last_write_time(path);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; });
    CHECK(file.Saved(kLong));
    CHECK(fs::last_write_time(path) == written);
}

TEST_CASE("A broken file starts the node anew instead of stopping it", "[node_memory]") {
    TempDir dir;
    fs::create_directories(dir.path);
    const auto path = dir.path / "node.json";
    for (const char* text : {"", "{\"sign_in\": \"a tok", "[]", "{\"sign_in\": 5}", "{\"devices\": [7]}", "{\"models\": [{\"id\": 5}]}"}) {
        INFO(text);
        std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
        NodeMemoryFile file(path);
        CHECK(file.Load("https://one.example", kAccounts) == Anew());
        file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; });
        REQUIRE(file.Saved(kLong));
        CHECK(NodeMemoryFile(path).Load("https://one.example", kAccounts).sign_in == "a token");
    }
}

TEST_CASE("A node without a place for its file still works", "[node_memory]") {
    TempDir dir;
    fs::create_directories(dir.path);
    std::ofstream(dir.path / "taken") << "a file, not a folder";
    NodeMemoryFile file(dir.path / "taken" / "node.json");
    file.Load("https://one.example", kAccounts);
    file.Change([](NodeMemory& memory) { memory.sign_in = "a token"; });
    CHECK_FALSE(file.Saved(std::chrono::milliseconds(300)));
    CHECK(file.Get().sign_in == "a token");

    NodeMemoryFile none;
    none.Change([](NodeMemory& memory) { memory.sign_in = "a token"; });
    CHECK(none.Saved(std::chrono::milliseconds(0)));
    CHECK(none.Get().sign_in == "a token");
}

TEST_CASE("A device name that is no UTF-8 does not keep the rest from being saved", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile(path).Change([](NodeMemory& memory) {
        memory = Lending("https://one.example");
        memory.devices[0].name = "Card \xae";
    });
    CHECK(NodeMemoryFile(path).Load("https://one.example", kAccounts).sign_in == "a token");
}

TEST_CASE("A disk that stands still holds up nobody, and gets the newest state only", "[node_memory]") {
    std::mutex mutex;
    std::condition_variable moves;
    bool stands = true;
    std::vector<std::string> written;
    NodeMemoryFile file("node.json", [&](const fs::path&, const std::string& text) {
        std::unique_lock<std::mutex> lock(mutex);
        moves.wait(lock, [&] { return !stands; });
        written.push_back(text);
        return std::string();
    });
    const auto began = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i) file.Change([&](NodeMemory& memory) { memory.sign_in = "token " + std::to_string(i); });
    CHECK(file.Get().sign_in == "token 49");
    CHECK(std::chrono::steady_clock::now() - began < std::chrono::seconds(2));
    CHECK_FALSE(file.Saved(std::chrono::milliseconds(50)));
    {
        std::lock_guard<std::mutex> lock(mutex);
        stands = false;
    }
    moves.notify_all();
    REQUIRE(file.Saved(std::chrono::seconds(10)));
    std::lock_guard<std::mutex> lock(mutex);
    CHECK(written.size() <= 2);  // the one it stood on, and the newest
    CHECK(written.back().find("token 49") != std::string::npos);
}

TEST_CASE("A write that failed is done again with the next change, and at the end", "[node_memory]") {
    std::atomic<int> tries{0};
    std::string on_disk;
    {
        NodeMemoryFile file("node.json", [&](const fs::path&, const std::string& text) {
            if (++tries <= 2) return std::string("the file is in use");
            on_disk = text;
            return std::string();
        });
        file.Change([](NodeMemory& memory) { memory.node_id = "one"; });
        CHECK_FALSE(file.Saved(std::chrono::milliseconds(200)));
        file.Change([](NodeMemory& memory) { memory.node_id = "two"; });
        CHECK_FALSE(file.Saved(std::chrono::milliseconds(200)));
        CHECK(tries == 2);  // and not in a tight loop
        file.Finish();  // also before a restart, which does not wait for this object's end
        CHECK(tries == 3);
        CHECK(file.Saved(std::chrono::milliseconds(0)));
    }
    CHECK(tries == 3);
    CHECK(on_disk.find("two") != std::string::npos);
}

TEST_CASE("Two threads change different things and both stay", "[node_memory]") {
    TempDir dir;
    const auto path = dir.path / "node.json";
    NodeMemoryFile file(path);
    file.Load("https://one.example", kAccounts);
    std::thread signs([&] {
        for (int i = 0; i < 40; ++i) file.Change([&](NodeMemory& memory) { memory.sign_in = "token " + std::to_string(i); });
    });
    for (int i = 0; i < 40; ++i) file.Change([&](NodeMemory& memory) { memory.node_id = "node " + std::to_string(i); });
    signs.join();
    REQUIRE(file.Saved(kLong));
    const auto memory = NodeMemoryFile(path).Load("https://one.example", kAccounts);
    CHECK(memory.sign_in == "token 39");
    CHECK(memory.node_id == "node 39");
}
