#include "core/node_log.h"
#include "core/log_level.h"

#include <cyxwiz/engine.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/std.h>

#include <algorithm>
#include <cctype>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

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

    struct Kept {
        spdlog::level::level_enum level;
        NodeLogLine line;
    };
    void KeepStart() {
        std::lock_guard<std::mutex> lock(mutex_);
        start_ = count_ + 1;
    }
    // The lines since then, once: no file has them
    std::vector<Kept> TakeStart() {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto first = std::exchange(start_, std::nullopt);
        std::vector<Kept> found;
        for (const auto& line : lines_) {
            if (first && line.line.number >= *first) found.push_back(line);
        }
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
    std::deque<Kept> lines_;
    std::uint64_t count_ = 0;
    std::optional<std::uint64_t> start_;
};

const std::shared_ptr<LastLinesSink>& LastLines() {
    static const auto sink = std::make_shared<LastLinesSink>();
    return sink;
}

}  // namespace

void KeepLogOfStart() {
    LastLines()->KeepStart();
    spdlog::default_logger()->sinks().push_back(LastLines());
}

bool StartNodeLog(const std::filesystem::path& file, const std::string& level) {
    std::vector<spdlog::sink_ptr> sinks{std::make_shared<spdlog::sinks::stdout_color_sink_mt>(), LastLines()};
    std::string problem;
    try {
        if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
        const auto kept = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(file.string(), 10 * 1024 * 1024, 4);
        for (const auto& [line_level, line] : LastLines()->TakeStart()) {
            kept->log(spdlog::details::log_msg(spdlog::log_clock::from_time_t(static_cast<std::time_t>(line.time)), {}, "cyxwiz",
                                               line_level, line.text));
        }
        sinks.push_back(kept);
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
        spdlog::warn("logging.file: {} cannot be written ({}); the log goes to the console only", file, problem);
        return false;
    }
    spdlog::info("Log file: {}", std::filesystem::absolute(file));
    return true;
}

bool SetNodeLogLevel(const std::string& level) {
    const auto parsed = ParseLogLevel(level);
    if (!parsed) return false;
    spdlog::default_logger()->set_level(*parsed);
    return true;
}

std::vector<NodeLogLine> NodeLogLines(std::uint64_t after, std::size_t most, const std::string& lowest_level) {
    return LastLines()->After(after, most, ParseLogLevel(lowest_level).value_or(spdlog::level::trace));
}

}  // namespace cyxwiz::servernode::core
