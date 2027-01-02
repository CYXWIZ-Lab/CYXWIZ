#include "device_check.h"

#include "core/child_process.h"
#include "job_limits.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>

namespace cyxwiz::servernode {

DeviceCheck::DeviceCheck(std::filesystem::path program, std::filesystem::path logs, std::function<void(bool)> then,
                         std::function<void()> ended)
    : program_(std::move(program)), logs_(std::move(logs)), then_(std::move(then)), ended_(std::move(ended)) {}

DeviceCheck::~DeviceCheck() {
    Stop();
    if (thread_.joinable()) thread_.join();
}

std::string DeviceCheck::Start(const std::function<std::string()>& may_start, bool measure) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (progress_.running) return "The devices are being checked already.";
    // First, so that no job gets in between the question and the check
    JobLimits().checking_devices = true;
    if (const std::string reason = may_start(); !reason.empty()) {
        JobLimits().checking_devices = false;
        return reason;
    }
    if (thread_.joinable()) thread_.join();  // the last check's, which has ended
    stop_ = false;
    progress_ = {true, "", "", !measure};
    thread_ = std::thread([this, measure] { Run(measure); });
    return {};
}

void DeviceCheck::Stop() { stop_ = true; }

void DeviceCheck::Say(std::string now) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress_.now = std::move(now);
}

DeviceCheck::Progress DeviceCheck::Now() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return progress_;
}

void DeviceCheck::Run(bool measure) {
    spdlog::info("This machine's devices are {} now; jobs wait until it is done", measure ? "checked" : "tried");
    std::string problem;
    bool results = false;
    for (const auto& arguments : measure ? steps_ : decltype(steps_){}) {
        log_ = logs_ / (results ? "device-speed.log" : "device-check.log");
        problem = RunStep(arguments);
        if (!problem.empty() || stop_) break;
        results = true;  // of the first step: what passed can train, also when nobody knows how fast
    }
    if ((results || !measure) && then_) then_(measure);
    if (stop_) problem = "The device check was stopped.";
    if (problem.empty()) {
        spdlog::info("The device check is done");
    } else {
        spdlog::warn("Device check: {}", problem);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        progress_ = {false, "", problem};
        JobLimits().checking_devices = false;  // in here: a check that starts now sets it anew
    }
    if (ended_) ended_();
}

std::string DeviceCheck::RunStep(const std::vector<std::string>& arguments) {
    std::error_code ignored;
    std::filesystem::create_directories(logs_, ignored);
    cyxwiz::core::ChildProgramStart start;
    start.program = program_;
    start.arguments = arguments;
    start.output_file = log_;
    std::string error;
    const auto child = cyxwiz::core::ChildProgram::Start(start, error);
    if (!child) return "The check could not start: " + error;
    while (child->Running()) {
        if (stop_) return {};  // its end goes with `child`
        Say(LastLine());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    // 1: it ran, and no device passed. That is a result too.
    if (const int code = child->ExitCode(); code != 0 && code != 1) {
        const std::string words = LastLine();
        return words.empty() ? "The check ended with code " + std::to_string(code) + "." : words;
    }
    return {};
}

std::string DeviceCheck::LastLine() const {
    std::ifstream file(log_, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0) return {};
    file.seekg(std::max<std::streamoff>(0, size - 4096));
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    // Progress on one line goes back to its start each time
    const auto last = text.find_last_not_of(" \t\r\n");
    if (last == std::string::npos) return {};
    const auto before = text.find_last_of("\r\n", last);
    const auto first = text.find_first_not_of(" \t", before == std::string::npos ? 0 : before + 1);
    return text.substr(first, last - first + 1);
}

}  // namespace cyxwiz::servernode
