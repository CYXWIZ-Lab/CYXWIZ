#pragma once

#include <cctype>
#include <cstdlib>
#include <string>
#include <filesystem>

namespace cyxwiz::servernode {

// Where remote jobs put their fetched dataset files: CYXWIZ_NODE_DATA_DIR if
// set (put it on a data drive), else the temp folder.
inline std::filesystem::path NodeDataRoot() {
    if (const char* configured = std::getenv("CYXWIZ_NODE_DATA_DIR"); configured && *configured) {
        return configured;
    }
    return std::filesystem::temp_directory_path() / "cyxwiz-node";
}

// The node's own folder in the user's profile: its sign-in and its log. Empty when
// the system names no profile.
inline std::filesystem::path NodeUserDir() {
    const auto folder = [](const char* variable) {
        const char* value = std::getenv(variable);
        return std::filesystem::path(value ? value : "");
    };
#ifdef _WIN32
    const auto base = folder("APPDATA");
    return base.empty() ? base : base / "CyxWiz" / "server-node";
#elif defined(__APPLE__)
    const auto home = folder("HOME");
    return home.empty() ? home : home / "Library" / "Application Support" / "CyxWiz" / "server-node";
#else
    auto base = folder("XDG_CONFIG_HOME");
    if (base.empty()) {
        base = folder("HOME");
        if (base.empty()) return base;
        base /= ".config";
    }
    return base / "cyxwiz" / "server-node";
#endif
}

// Where the node's log goes. `setting`: logging.file; a relative path starts at the
// settings file's folder, empty is server-node.log in the node's own folder.
inline std::filesystem::path NodeLogFile(const std::string& setting, const std::string& config_path) {
    if (setting.empty()) return NodeUserDir() / "logs" / "server-node.log";
    const std::filesystem::path file(setting);
    return file.is_relative() ? std::filesystem::path(config_path).parent_path() / file : file;
}

// A job's name as a folder's.
inline std::string NodeJobFolder(const std::string& job_id) {
    std::string folder;
    for (const char c : job_id) folder.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : '_');
    return folder.empty() ? "job" : folder;
}

// The dataset files a remote job fetched. Removed when the job finishes.
inline std::filesystem::path NodeJobDataDir(const std::string& job_id) {
    return NodeDataRoot() / "jobs" / NodeJobFolder(job_id);
}

// A job's resume checkpoints (TOFIX118 P4e-3): kept apart from its fetched
// datasets so they survive the job's cleanup; removed once the job succeeds.
// A job re-sent with the same id (node restart, Engine reconnect) resumes
// from them.
inline std::filesystem::path NodeJobCheckpointDir(const std::string& job_id) {
    return NodeDataRoot() / "checkpoints" / NodeJobFolder(job_id);
}

}  // namespace cyxwiz::servernode
