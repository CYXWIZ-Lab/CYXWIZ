#pragma once

#include "child_process.h"

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::core {

// Project setup worker only. Keep venv, ensurepip and pip in the same owned
// process tree. Cancellation must not look like a failure to retry without pip.
inline std::optional<int> RunProjectPythonCommand(const std::vector<std::string>& args,
                                                   const std::function<bool()>& cancelled) {
    if (cancelled()) return std::nullopt;
    if (args.empty() || args.front().empty()) return -1;
    ChildProgramStart start;
    start.program = std::filesystem::absolute(args.front());
    start.arguments.assign(args.begin() + 1, args.end());
    std::string error;
    auto child = ChildProgram::Start(start, error);
    if (!child) return -1;
    while (child->Running()) {
        if (cancelled()) {
            child->End();
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (cancelled()) return std::nullopt;
    return child->ExitCode();
}

}  // namespace cyxwiz::core
