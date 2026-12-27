// Every setting of server_config.yaml is read and saved, one the node does not
// know is reported, and the log settings do what they say.
#include "core/config_manager.h"
#include "core/grpc_listen.h"
#include "core/node_log.h"
#include "node_data_dir.h"

#include <catch2/catch_test_macros.hpp>
#include <cyxwiz/engine.h>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

using namespace cyxwiz::servernode::core;
using cyxwiz::servernode::NodeLogFile;
namespace fs = std::filesystem;

namespace {

struct Folder {
    fs::path path = fs::temp_directory_path() / "cyxwiz_test_node_settings";
    Folder() {
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~Folder() {
        // Another logger closes the log file before its folder goes
        const auto quiet = std::make_shared<spdlog::logger>("quiet");
        spdlog::set_default_logger(quiet);
        cyxwiz::UseHostLogger(quiet);
        spdlog::drop("cyxwiz");
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string File(const char* name) const { return (path / name).string(); }
};

std::string Read(const fs::path& file) {
    std::ifstream in(file);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

void Write(const std::string& file, const std::string& text) { std::ofstream(file) << text; }

// The last line so far: the kept lines are the process's, and tests run in any order.
std::uint64_t LastLine() {
    const auto last = NodeLogLines(0, 1);
    return last.empty() ? 0 : last.back().number;
}

bool Logged(const std::string& part, std::uint64_t after = 0) {
    for (const auto& line : NodeLogLines(after, 1000)) {
        if (line.text.find(part) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

TEST_CASE("Every setting survives a save", "[settings]") {
    Folder folder;
    REQUIRE(ConfigManager{}.SaveConfig(NodeConfig{}, folder.File("defaults.yaml")));

    // Another value for every key the node saves
    const YAML::Node defaults = YAML::LoadFile(folder.File("defaults.yaml"));
    YAML::Node changed = YAML::Clone(defaults);
    int keys = 0;
    for (auto section : changed) {
        for (auto entry : section.second) {
            const auto now = entry.second.Scalar();
            entry.second = now == "true" ? "false" : now == "false" ? "true" : std::to_string(4000 + ++keys);
            if (entry.first.Scalar() == "level") entry.second = "debug";
        }
    }
    REQUIRE(keys > 15);
    std::stringstream text;
    text << changed;
    Write(folder.File("changed.yaml"), text.str());

    NodeConfig read;
    REQUIRE(ConfigManager{}.LoadConfig(folder.File("changed.yaml"), read));
    REQUIRE(ConfigManager{}.SaveConfig(read, folder.File("again.yaml")));
    const YAML::Node again = YAML::LoadFile(folder.File("again.yaml"));
    for (const auto& section : changed) {
        for (const auto& entry : section.second) {
            INFO(section.first << "." << entry.first);
            CHECK(again[section.first.Scalar()][entry.first.Scalar()].Scalar() == entry.second.Scalar());
        }
    }
}

TEST_CASE("A key left out or left empty has its default", "[settings]") {
    Folder folder;
    Write(folder.File("server_config.yaml"), "node:\n  name:\ntraining:\n  max_concurrent_jobs: 5\n");
    ConfigManager settings;
    REQUIRE(settings.Load(folder.File("server_config.yaml")));
    CHECK(settings.GetConfig().node_name.empty());
    CHECK(settings.GetConfig().max_concurrent_jobs == 5);
    CHECK(settings.GetConfig().training_enabled);
    CHECK(settings.GetConfig().p2p_address == NodeConfig{}.p2p_address);
}

TEST_CASE("A key that does nothing is reported", "[settings]") {
    Folder folder;
    REQUIRE(StartNodeLog(folder.path / "node.log", "info"));
    Write(folder.File("server_config.yaml"),
          "training:\n  max_concurent_jobs: 5\napi:\n  require_authentication: true\nnetwork:\n  p2p_secret: abc\n");
    NodeConfig config;
    REQUIRE(ConfigManager{}.LoadConfig(folder.File("server_config.yaml"), config));
    CHECK(Logged("training.max_concurent_jobs is not a setting"));
    CHECK(Logged("api.require_authentication is not a setting"));
    CHECK(Logged("network.p2p_secret is not read"));
    CHECK_FALSE(Logged("abc"));
}

TEST_CASE("The files that ship hold settings the node reads", "[settings]") {
    Folder folder;
    REQUIRE(StartNodeLog(folder.path / "node.log", "info"));
    for (const char* file : {CYXWIZ_SOURCE_ROOT "/cyxwiz-server-node/resources/config/server_config.yaml",
                             CYXWIZ_SOURCE_ROOT "/config/server_config.yaml",
                             CYXWIZ_SOURCE_ROOT "/examples/server-node/server_config.yaml"}) {
        INFO(file);
        REQUIRE(fs::exists(file));
        const auto before = LastLine();
        NodeConfig config;
        CHECK(ConfigManager{}.LoadConfig(file, config));
        CHECK(Logged("Config loaded from", before));
        CHECK_FALSE(Logged("is not a setting", before));
    }
}

TEST_CASE("Changing a setting keeps what another program changed", "[settings]") {
    Folder folder;
    const auto file = folder.File("server_config.yaml");
    Write(file, "node:\n  name: first\n");
    ConfigManager daemon;
    REQUIRE(daemon.Load(file));

    // The window saves a new server while the daemon runs
    Write(file, "node:\n  name: first\nnetwork:\n  cyxwiz_server: https://cloud.example.com\n");
    CHECK(daemon.Update([](NodeConfig& c) { c.max_concurrent_jobs = 1; }));
    NodeConfig read;
    REQUIRE(ConfigManager{}.LoadConfig(file, read));
    CHECK(read.cyxwiz_server == "https://cloud.example.com");
    CHECK(read.max_concurrent_jobs == 1);
    CHECK(daemon.GetConfig().max_concurrent_jobs == 1);

    // A file somebody is halfway through editing is not replaced
    const std::string broken = "node: [first\n";
    Write(file, broken);
    CHECK_FALSE(daemon.Update([](NodeConfig& c) { c.max_concurrent_jobs = 3; }));
    CHECK(Read(file) == broken);
    CHECK(daemon.GetConfig().max_concurrent_jobs == 1);
}

TEST_CASE("A value that cannot be does not stop the node or a later save", "[settings]") {
    Folder folder;
    REQUIRE(StartNodeLog(folder.path / "node.log", "info"));
    const auto file = folder.File("server_config.yaml");
    Write(file, "training:\n  max_concurrent_jobs: 0\nlogging:\n  level: loud\n");
    ConfigManager settings;
    REQUIRE(settings.Load(file));
    CHECK(settings.GetConfig().max_concurrent_jobs == NodeConfig{}.max_concurrent_jobs);
    CHECK(settings.GetConfig().log_level == NodeConfig{}.log_level);
    CHECK(Logged("training.max_concurrent_jobs: 0 is not 1 or more"));
    CHECK(Logged("logging.level: \"loud\" is not"));

    CHECK(settings.Update([](NodeConfig& c) { c.node_name = "workshop"; }));
    CHECK(settings.GetConfig().node_name == "workshop");
    CHECK(settings.GetConfig().max_concurrent_jobs == NodeConfig{}.max_concurrent_jobs);
}

TEST_CASE("A window saves what was changed in it and nothing else", "[settings]") {
    NodeConfig shown;
    shown.node_name = "as the window opened";
    NodeConfig edited = shown;
    edited.max_concurrent_jobs = 5;
    edited.deployment_enabled = !shown.deployment_enabled;
    NodeConfig file;
    file.node_name = "changed meanwhile";
    file.region = "Dubai";
    ConfigManager::CopyChanges(shown, edited, file);
    CHECK(file.node_name == "changed meanwhile");
    CHECK(file.region == "Dubai");
    CHECK(file.max_concurrent_jobs == 5);
    CHECK(file.deployment_enabled == edited.deployment_enabled);
}

TEST_CASE("Settings that cannot be written are not reported as saved", "[settings]") {
    Folder folder;
    fs::create_directories(folder.path / "server_config.yaml");
    CHECK_FALSE(ConfigManager{}.SaveConfig(NodeConfig{}, folder.File("server_config.yaml")));
}

TEST_CASE("The port the node tells the central server is the one it listens on", "[settings]") {
    CHECK(PortOf("0.0.0.0:50052") == 50052);
    CHECK(PortOf("[::]:6000") == 6000);
    CHECK(PortOf("localhost") == 0);
}

TEST_CASE("Where the log file is", "[log]") {
    CHECK(NodeLogFile("./logs/node.log", "/etc/node/server_config.yaml").lexically_normal() ==
          fs::path("/etc/node/logs/node.log").lexically_normal());
    const auto elsewhere = fs::temp_directory_path() / "node.log";
    CHECK(NodeLogFile(elsewhere.string(), "/etc/node/server_config.yaml") == elsewhere);
    CHECK(NodeLogFile("", "/etc/node/server_config.yaml").filename() == "server-node.log");
    // The settings file of the folder the node started in: `--config server_config.yaml`
    CHECK(NodeLogFile("node.log", "server_config.yaml") == "node.log");
}

TEST_CASE("The log level decides what is kept", "[log]") {
    Folder folder;
    const auto file = folder.path / "logs" / "node.log";
    REQUIRE(StartNodeLog(file, "info"));
    spdlog::debug("a quiet line");
    spdlog::warn("a warning");
    REQUIRE(SetNodeLogLevel("debug"));
    spdlog::debug("a line for finding faults");
    CHECK_FALSE(SetNodeLogLevel("loud"));
    spdlog::error("a fault");
    spdlog::default_logger()->flush();

    const auto text = Read(file);
    CHECK(text.find("a quiet line") == std::string::npos);
    CHECK(text.find("a warning") != std::string::npos);
    CHECK(text.find("a line for finding faults") != std::string::npos);

    const auto lines = NodeLogLines(0, 3);
    REQUIRE(lines.size() == 3);
    CHECK(lines[0].text == "a warning");
    CHECK(lines[0].level == "warning");
    CHECK(lines[2].text == "a fault");
    CHECK(NodeLogLines(lines[1].number, 10).size() == 1);
    for (const auto& line : NodeLogLines(0, 1000, "warn")) CHECK((line.level == "warning" || line.level == "error"));
}

TEST_CASE("A log file beside a settings file named without its folder is written", "[log]") {
    Folder folder;
    const auto before = fs::current_path();
    fs::current_path(folder.path);
    CHECK(StartNodeLog("node.log", "info"));
    fs::current_path(before);
    CHECK(fs::exists(folder.path / "node.log"));
}

TEST_CASE("A log file that cannot be written leaves the log running", "[log]") {
    Folder folder;
    Write(folder.File("taken"), "a file, not a folder");
    CHECK_FALSE(StartNodeLog(folder.path / "taken" / "node.log", "info"));
    spdlog::info("still here");
    CHECK(Logged("still here"));
}

TEST_CASE("The log file has what was said before it was there", "[log]") {
    Folder folder;
    spdlog::info("too early");
    KeepLogOfStart();
    spdlog::error("the settings cannot be read");
    REQUIRE(StartNodeLog(folder.path / "node.log", "info"));
    spdlog::info("later");
    const auto text = Read(folder.path / "node.log");
    CHECK(text.find("too early") == std::string::npos);
    CHECK(text.find("[error] the settings cannot be read") < text.find("later"));
    CHECK(Logged("the settings cannot be read"));

    // Once: another file gets its own lines only
    REQUIRE(StartNodeLog(folder.path / "other.log", "info"));
    CHECK(Read(folder.path / "other.log").find("cannot be read") == std::string::npos);
}
