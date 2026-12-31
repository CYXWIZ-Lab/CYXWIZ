#include "core/start_by_hand.h"

#include "core/child_process.h"
#include "core/config_manager.h"
#include "core/path_text.h"
#include "node_data_dir.h"

#include <chrono>
#include <stdexcept>
#include <thread>

namespace cyxwiz::servernode::core {

namespace fs = std::filesystem;

NodeStart HowItWouldRun(const fs::path& programs) {
    const auto program = programs / kNodeProgram;
    if (!fs::exists(program)) throw std::runtime_error("The node's program is not there: " + cyxwiz::PathText(program));
    NodeStart start{program, fs::current_path(), {}, StartEnvironment()};
    if (const fs::path settings = ConfigManager::FindConfigFile(); fs::exists(settings)) {
        start.arguments = {"--config=" + cyxwiz::PathText(fs::absolute(settings).lexically_normal())};
    }
    return start;
}

fs::path LogOf(const NodeStart& start) {
    const auto file = SettingsFile(start);
    const auto settings = file.string();
    NodeConfig config;
    std::string why;
    if (!settings.empty() && !ConfigManager::LoadConfig(settings, config, &why)) {
        throw std::runtime_error("The node could not read its settings, " + cyxwiz::PathText(file) + ":\n" + why);
    }
    return fs::absolute(NodeLogFile(config.log_file, settings)).lexically_normal();
}

fs::path StartInBackground(const fs::path& programs, StartWithComputer* entry) {
    if (entry) {
        if (const auto now = entry->Now(); now.when != StartEntry::When::ByHand && now.problem.empty()) {
            const auto log = LogOf(now.start);
            entry->StartNow();
            return log;
        }
    }
    const auto start = HowItWouldRun(programs);
    const auto log = LogOf(start);
    cyxwiz::core::ChildProgramStart node;
    node.program = start.program;
    node.arguments = start.arguments;
    node.working_directory = start.folder;
    node.ends_with_parent = false;
    std::string error;
    const auto running = cyxwiz::core::ChildProgram::Start(node, error);
    if (!running) throw std::runtime_error("The node did not start: " + error);
    // What stops it at once, a port that is taken for example, it finds in its first second
    for (int i = 0; i < 15; ++i) {
        if (!running->Running()) {
            throw std::runtime_error("The node ended as soon as it started. Its log says why: " + cyxwiz::PathText(log));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return log;
}

}  // namespace cyxwiz::servernode::core
