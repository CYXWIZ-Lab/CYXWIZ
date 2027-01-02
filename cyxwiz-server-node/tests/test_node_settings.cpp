// Every setting of server_config.yaml is read and saved, one the node does not
// know is reported, and the log settings do what they say.
#include "core/config_manager.h"
#include "core/grpc_listen.h"
#include "core/node_log.h"
#include "core/node_options.h"
#include "node_data_dir.h"

#include <catch2/catch_test_macros.hpp>
#include <cyxwiz/engine.h>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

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
    CHECK(Logged("network.p2p_secret is no longer used"));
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

    Write(file, "jobs:\n  memory_mb: 512\n  disk_gb: 0\n");
    REQUIRE(settings.Load(file));
    CHECK(settings.GetConfig().jobs_memory_mb == 0);
    CHECK(settings.GetConfig().jobs_disk_gb == 50);
    CHECK(Logged("jobs.memory_mb: 512 is not 1024 or more, or 0 for half of this computer's memory"));
    CHECK(Logged("jobs.disk_gb: 0 is not 1 or more; using 50"));
    Write(file, "jobs:\n  closed_in: perhaps\n");
    CHECK_FALSE(settings.Load(file));  // the node does not start: nobody knows what its owner wants
    Write(file, "jobs:\n  closed_in: false\n  memory_mb: 1024\n  disk_gb: 1\n");
    REQUIRE(settings.Load(file));
    CHECK_FALSE(settings.GetConfig().jobs_closed_in);
    CHECK(settings.GetConfig().jobs_memory_mb == 1024);
    CHECK(settings.GetConfig().jobs_disk_gb == 1);

    CHECK(settings.Update([](NodeConfig& c) { c.node_name = "workshop"; }));
    CHECK(settings.GetConfig().node_name == "workshop");
    CHECK(settings.GetConfig().max_concurrent_jobs == NodeConfig{}.max_concurrent_jobs);
}

TEST_CASE("A save puts a whole file in the place of the old one", "[settings]") {
    Folder folder;
    const auto file = folder.path / "server_config.yaml", old = folder.path / "old.yaml";
    const std::string text = "node:\n  name: first\n";
    Write(file.string(), text);
    fs::create_hard_link(file, old);  // the old file goes on under this name
    ConfigManager settings;
    REQUIRE(settings.Load(file.string()));
    CHECK(settings.Update([](NodeConfig& c) { c.node_name = "second"; }));
    CHECK(Read(old) == text);  // nobody wrote into it
    CHECK(Read(file).find("second") != std::string::npos);
    CHECK_FALSE(fs::exists(folder.path / "server_config.yaml.new"));

    // A link stays one, and the file it leads to has the settings
    const auto link = folder.path / "link.yaml";
    std::error_code ec;
    fs::create_symlink("server_config.yaml", link, ec);
    if (ec) return;  // Windows lets only some users make one
    REQUIRE(settings.Load(link.string()));
    CHECK(settings.Update([](NodeConfig& c) { c.node_name = "third"; }));
    CHECK(fs::is_symlink(link));
    CHECK(Read(file).find("third") != std::string::npos);
}

TEST_CASE("The options of a node decide over its settings", "[settings]") {
    const auto options = OptionsOf(std::vector<std::string>{"--config=a.yaml", "--server=https://one.example.com",
                                                            "--server=https://two.example.com", "--http-port=9000"});
    CHECK(options.server == "https://two.example.com");  // the last one, as the node reads them
    CHECK(options.http_port == 9000);

    NodeConfig file;
    file.cyxwiz_server = "https://file.example.com";
    file.node_name = "Desk";
    const auto runs = WithOptions(file, options);
    CHECK(runs.central_server == NodeConfig{"", "", "", "https://two.example.com"}.CentralAddress());
    CHECK(runs.auth_api_url == NodeConfig{"", "", "", "https://two.example.com"}.AuthApiUrl());
    CHECK(runs.http_api_port == 9000);
    CHECK(runs.node_name == "Desk");
    CHECK(WithOptions(file, {}).central_server == file.CentralAddress());
    file.cyxwiz_server = file.central_server = file.auth_api_url = "";
    CHECK(WithOptions(file, {}).central_server == NodeConfig{}.central_server);
    CHECK(WithOptions(file, {}).auth_api_url == NodeConfig{}.auth_api_url);
    // The central server alone: the accounts stay where the settings say
    const auto central = OptionsOf(std::vector<std::string>{"--central-server=host:1"});
    file.auth_api_url = "https://accounts.example.com/api";
    CHECK(WithOptions(file, central).central_server == "host:1");
    CHECK(WithOptions(file, central).auth_api_url == "https://accounts.example.com/api");

    // A change that would do nothing says which option it is
    auto changed = file;
    CHECK(DecidedByOption(file, changed, options).empty());
    changed.node_name = "Other";
    CHECK(DecidedByOption(file, changed, options).empty());
    changed.auth_api_url = "https://other.example.com/api";
    CHECK(DecidedByOption(file, changed, options).find("--server=") != std::string::npos);
    CHECK(DecidedByOption(file, changed, central).empty());
    changed.cyxwiz_server = "https://other.example.com";
    CHECK(DecidedByOption(file, changed, central).find("--central-server=") != std::string::npos);
    CHECK(DecidedByOption(file, changed, {}).empty());
    changed = file;
    changed.http_api_port = 1;
    CHECK(DecidedByOption(file, changed, options).find("--http-port=") != std::string::npos);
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

TEST_CASE("The log names a file as people write it", "[log]") {
    Folder folder;
    const auto accents = folder.path / fs::path(u8"caf\u00e9");
    fs::create_directories(accents);
    const std::string name = "caf\xC3\xA9";  // in UTF-8, on every system: the window shows nothing else
    REQUIRE(StartNodeLog(accents / "node.log", "info"));
    CHECK(Logged(name, LastLine() - 1));

    ConfigManager settings;
    const auto file = (accents / "server_config.yaml").string();
    Write(file, "node:\n  name: x\n");
    const auto before = LastLine();
    REQUIRE(settings.Load(file));
    CHECK(Logged(name, before));
    const auto loaded = LastLine();
    REQUIRE(settings.Update([](NodeConfig& config) { config.node_name = "y"; }));
    CHECK(Logged(name, loaded));

    Write((accents / "taken").string(), "a file, not a folder");
    CHECK_FALSE(StartNodeLog(accents / "taken" / "node.log", "info"));
    CHECK(Logged(name, LastLine() - 1));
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
