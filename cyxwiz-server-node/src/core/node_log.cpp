#include "core/node_log.h"

#include "node_data_dir.h"

#include <cyxwiz/engine.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>

namespace cyxwiz::servernode::core {

namespace {

constexpr std::size_t kLinesKept = 2000;

class LastLinesSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::vector<NodeLogLine> After(std::uint64_t after, std::size_t most, spdlog::level::level_enum lowest) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<NodeLogLine> found;
        for (auto line = lines_.rbegin(); line != lines_.rend() && found.size() < most; ++line) {
            if (line->line.number <= after) break;
            if (line->level >= lowest) found.push_back(line->line);
        }
        std::reverse(found.begin(), found.end());
        return found;
    }

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        const auto level = spdlog::level::to_string_view(msg.level);
        lines_.push_back({msg.level,
                          {++count_, static_cast<std::int64_t>(std::chrono::system_clock::to_time_t(msg.time)),
                           std::string(level.data(), level.size()), std::string(msg.payload.data(), msg.payload.size())}});
        if (lines_.size() > kLinesKept) lines_.pop_front();
    }
    void flush_() override {}

private:
    struct Kept {
        spdlog::level::level_enum level;
        NodeLogLine line;
    };
    std::deque<Kept> lines_;
    std::uint64_t count_ = 0;
};

const std::shared_ptr<LastLinesSink>& LastLines() {
    static const auto sink = std::make_shared<LastLinesSink>();
    return sink;
}

std::optional<spdlog::level::level_enum> ParseLevel(std::string word) {
    std::transform(word.begin(), word.end(), word.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // from_str answers "off" for a word it does not know
    const auto level = spdlog::level::from_str(word);
    if (level == spdlog::level::off && word != "off") return std::nullopt;
    return level;
}

}  // namespace

std::filesystem::path NodeLogFile(const std::string& setting, const std::string& config_path) {
    if (setting.empty()) return NodeUserDir() / "logs" / "server-node.log";
    const std::filesystem::path file(setting);
    return file.is_relative() ? std::filesystem::path(config_path).parent_path() / file : file;
}

bool StartNodeLog(const std::filesystem::path& file, const std::string& level) {
    std::vector<spdlog::sink_ptr> sinks{std::make_shared<spdlog::sinks::stdout_color_sink_mt>(), LastLines()};
    std::string problem;
    try {
        std::filesystem::create_directories(file.parent_path());
        sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(file.string(), 10 * 1024 * 1024, 4));
    } catch (const std::exception& e) {
        problem = e.what();
    }

    const auto logger = std::make_shared<spdlog::logger>("cyxwiz", sinks.begin(), sinks.end());
    logger->flush_on(spdlog::level::info);
    spdlog::set_default_logger(logger);
    cyxwiz::UseHostLogger(logger);
    if (!SetNodeLogLevel(level)) {
        spdlog::warn("logging.level: \"{}\" is not trace, debug, info, warn, error or off; using info", level);
    }
    if (!problem.empty()) {
        spdlog::warn("logging.file: {} cannot be written ({}); the log goes to the console only", file.string(), problem);
        return false;
    }
    spdlog::info("Log file: {}", std::filesystem::absolute(file).string());
    return true;
}

bool SetNodeLogLevel(const std::string& level) {
    const auto parsed = ParseLevel(level);
    if (!parsed) return false;
    spdlog::default_logger()->set_level(*parsed);
    return true;
}

std::vector<NodeLogLine> NodeLogLines(std::uint64_t after, std::size_t most, const std::string& lowest_level) {
    return LastLines()->After(after, most, ParseLevel(lowest_level).value_or(spdlog::level::trace));
}

}  // namespace cyxwiz::servernode::core
