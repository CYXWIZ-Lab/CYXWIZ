#include "plugin_programs.h"

#include "../core/user_folders.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <set>

namespace cyxwiz::plugin {

namespace {

constexpr const char* kThisSystem =
#if defined(_WIN32)
    "windows";
#elif defined(__APPLE__)
    "macos";
#else
    "linux";
#endif

// A name that is one folder on every system: lower-case letters, digits,
// '.', '_' and '-', at most 64, with a letter or digit first and last.
bool IsPlainName(const std::string& text) {
    const auto letter_or_digit = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); };
    return !text.empty() && text.size() <= 64 && letter_or_digit(text.front()) && letter_or_digit(text.back()) &&
           std::all_of(text.begin(), text.end(),
                       [&](char c) { return letter_or_digit(c) || c == '.' || c == '_' || c == '-'; });
}

// Windows runs a batch file through its shell, which reads the arguments
// again: a program is never one. Windows drops dots and spaces at a name's end.
bool IsBatchFile(const std::string& entry) {
    if (entry.size() < 4) return false;
    std::string end = entry.substr(entry.size() - 4);
    for (char& c : end) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return end == ".bat" || end == ".cmd";
}

// A file under programs/<id>/, '/' separated, that leaves no folder.
bool IsProgramPath(const std::string& entry, const std::string& id) {
    const std::string folder = "programs/" + id + "/";
    if (entry.size() <= folder.size() || entry.compare(0, folder.size(), folder) != 0 ||
        entry.find_first_of("\\:") != std::string::npos || entry.back() == '/') {
        return false;
    }
    const std::filesystem::path path(entry);
    return std::none_of(path.begin(), path.end(),
                        [](const auto& part) {
                            const std::string name = part.string();
                            return name.empty() || name.back() == '.' || name.back() == ' ';
                        });
}

// `file` is inside `folder` when every link on the way is followed.
bool IsInside(const std::filesystem::path& file, const std::filesystem::path& folder) {
    std::error_code ec;
    const auto real_file = std::filesystem::canonical(file, ec);
    if (ec) return false;
    const auto real_folder = std::filesystem::canonical(folder, ec);
    if (ec) return false;
    return std::mismatch(real_folder.begin(), real_folder.end(), real_file.begin(), real_file.end()).first ==
           real_folder.end();
}

// UTF-8 text of plugin.json as a path (a narrow path would be read in the system's code page).
std::filesystem::path Utf8Path(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// A plugin id as a folder name.
std::string FolderName(const std::string& plugin_id) {
    std::string name = plugin_id;
    for (char& c : name) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                           c == '_' || c == '-';
        if (!plain) c = '_';
    }
    return name;
}

}  // namespace

bool ReadPluginPrograms(const std::filesystem::path& plugin_dir, std::vector<PluginProgram>& programs,
                        std::string& error) {
    programs.clear();
    try {
        std::ifstream file(plugin_dir / "plugin.json");
        const auto manifest = nlohmann::json::parse(file);
        if (!manifest.contains("programs")) return true;
        const auto& listed = manifest.at("programs");
        if (!listed.is_array()) {
            error = "plugin.json: \"programs\" is not a list";
            return false;
        }
        std::set<std::string> ids;
        for (const auto& item : listed) {
            PluginProgram program;
            program.id = item.at("id").get<std::string>();
            const std::string where = "plugin.json, program \"" + program.id + "\": ";
            if (!IsPlainName(program.id)) {
                error = where + "the id is lower-case letters, digits, '.', '_' and '-'";
                return false;
            }
            if (!ids.insert(program.id).second) {
                error = where + "the id is used twice";
                return false;
            }
            program.name = item.at("name").get<std::string>();
            if (program.name.empty()) {
                error = where + "it has no name";
                return false;
            }
            const auto& entries = item.at("entry");
            if (!entries.is_object() || entries.empty()) {
                error = where + "its entry names no file for any system";
                return false;
            }
            for (const auto& [system, path] : entries.items()) {
                const std::string entry = path.get<std::string>();
                if (!IsProgramPath(entry, program.id)) {
                    error = where + "its entry \"" + entry + "\" is not a file under programs/" + program.id + "/";
                    return false;
                }
                if (IsBatchFile(entry)) {
                    error = where + "its entry \"" + entry + "\" is a batch file, which needs a shell";
                    return false;
                }
                if (system == kThisSystem) program.entry = entry;
            }
            program.stays_open = item.value("stays_open", false);
            program.used_by = item.value("used_by", std::vector<std::string>{});
            programs.push_back(std::move(program));
        }
        return true;
    } catch (const nlohmann::json::exception& e) {
        programs.clear();
        error = std::string("plugin.json \"programs\": ") + e.what();
        return false;
    }
}

PluginPrograms& PluginPrograms::Instance() {
    static PluginPrograms instance;
    return instance;
}

void PluginPrograms::Register(const std::string& plugin_id, const std::filesystem::path& plugin_dir,
                              std::vector<PluginProgram> programs) {
    std::lock_guard lock(mutex_);
    if (programs.empty()) {
        offers_.erase(plugin_id);
        return;
    }
    std::error_code ec;
    auto folder = std::filesystem::absolute(plugin_dir, ec).lexically_normal();
    offers_[plugin_id] = {ec ? plugin_dir : folder, std::move(programs)};
}

void PluginPrograms::RemoveByPlugin(const std::string& plugin_id) {
    std::lock_guard lock(mutex_);
    offers_.erase(plugin_id);
    const std::string own = plugin_id + "/";
    for (auto it = runs_.begin(); it != runs_.end();) {
        Run& run = it->second;
        const bool concerned = run.started_by == plugin_id || it->first.compare(0, own.size(), own) == 0;
        // One that stays open is kept: the plugin finds it again when it starts again.
        if (!concerned || (run.stays_open && run.child->Running())) {
            ++it;
            continue;
        }
        if (run.child->Running()) {
            spdlog::info("{} ends with its plugin", run.name);
            run.child->End();
        }
        it = runs_.erase(it);
    }
}

std::vector<PluginProgram> PluginPrograms::OfferedTo(const std::string& plugin_id) const {
    std::lock_guard lock(mutex_);
    std::vector<PluginProgram> offered;
    for (const auto& [owner, offer] : offers_) {
        if (owner == plugin_id) continue;
        for (const PluginProgram& program : offer.programs)
            if (std::find(program.used_by.begin(), program.used_by.end(), plugin_id) != program.used_by.end())
                offered.push_back(program);
    }
    return offered;
}

bool PluginPrograms::Find(const std::string& caller, const std::string& program, Found& found,
                          std::string& why) const {
    const size_t slash = program.find('/');
    found.owner = slash == std::string::npos ? caller : program.substr(0, slash);
    const std::string id = slash == std::string::npos ? program : program.substr(slash + 1);
    found.key = found.owner + "/" + id;
    const auto offer = offers_.find(found.owner);
    if (offer != offers_.end()) {
        for (const auto& candidate : offer->second.programs) {
            if (candidate.id != id) continue;
            found.plugin_dir = offer->second.plugin_dir;
            found.program = candidate;
            if (found.owner != caller && std::find(candidate.used_by.begin(), candidate.used_by.end(), caller) ==
                                             candidate.used_by.end()) {
                why = candidate.name + " does not allow this plugin to start it";
                return false;
            }
            if (candidate.entry.empty()) {
                why = candidate.name + " is not available for this system";
                return false;
            }
            return true;
        }
    }
    why = found.owner == caller ? "This plugin has no program " + id
                                : "The add-on with this program is not installed or not running";
    return false;
}

PluginPrograms::Run* PluginPrograms::Current(const std::string& key) {
    const auto it = runs_.find(key);
    if (it == runs_.end()) return nullptr;
    Run& run = it->second;
    if (!run.end_logged && !run.child->Running()) {
        run.end_logged = true;
        spdlog::info("{} ended (exit code {})", run.name, run.child->ExitCode());
    }
    return &run;
}

PluginProgramStatus PluginPrograms::Status(const std::string& caller, const std::string& program) {
    std::lock_guard lock(mutex_);
    PluginProgramStatus status;
    Found found;
    const bool available = Find(caller, program, found, status.message);
    status.name = found.program.name;
    if (!available) return status;
    Run* run = Current(found.key);
    if (!run) {
        status.state = PluginProgramState::Stopped;
    } else if (!run->end_logged) {
        status.state = PluginProgramState::Running;
    } else {
        status.state = PluginProgramState::Ended;
        status.exit_code = run->child->ExitCode();
    }
    return status;
}

bool PluginPrograms::Start(const std::string& caller, const PluginProgramStart& start, std::string& error) {
    const auto data = DataDir(caller, start.program);
    std::lock_guard lock(mutex_);
    Found found;
    if (!Find(caller, start.program, found, error)) return false;
    if (const Run* run = Current(found.key); run && !run->end_logged) {
        error = run->name + " is already running";
        return false;
    }
    const auto has_nul = [](const std::string& text) { return text.find('\0') != std::string::npos; };
    for (const auto& argument : start.arguments) {
        if (has_nul(argument)) {
            error = "an argument holds a zero character";
            return false;
        }
    }
    for (const auto& [name, value] : start.environment) {
        if (name.empty() || name.find('=') != std::string::npos || has_nul(name) || has_nul(value)) {
            error = "an environment name or value cannot be passed on";
            return false;
        }
    }
    const auto file = found.plugin_dir / Utf8Path(found.program.entry);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec)) {
        error = "its file " + found.program.entry + " is missing";
        return false;
    }
    // A link, or a folder that is one, could lead anywhere.
    if (!IsInside(file, found.plugin_dir) || !IsInside(file, found.plugin_dir / "programs" / found.program.id)) {
        error = "its file " + found.program.entry + " is a link to elsewhere";
        return false;
    }
    if (data.empty() || !std::filesystem::is_directory(data, ec)) {
        error = "there is no folder for its files";
        return false;
    }
    core::ChildProgramStart child;
    child.program = file.lexically_normal();
    child.arguments = start.arguments;
    child.environment = start.environment;
    child.working_directory = data;
    child.output_file = data / "output.log";
    child.ends_with_parent = !found.program.stays_open;
    auto started = core::ChildProgram::Start(child, error);
    if (!started) {
        spdlog::warn("{} did not start: {}", found.program.name, error);
        return false;
    }
    // Not the arguments: a plugin may have put something private there.
    spdlog::info("{} started for the plugin {}", found.program.name, caller);
    Run run;
    run.child = std::move(started);
    run.name = found.program.name;
    run.started_by = caller;
    run.stays_open = found.program.stays_open;
    runs_[found.key] = std::move(run);
    return true;
}

bool PluginPrograms::Show(const std::string& caller, const std::string& program) {
    std::lock_guard lock(mutex_);
    Found found;
    std::string why;
    if (!Find(caller, program, found, why)) return false;
    Run* run = Current(found.key);
    return run && run->child->Show();
}

void PluginPrograms::Stop(const std::string& caller, const std::string& program) {
    std::lock_guard lock(mutex_);
    Found found;
    std::string why;
    if (!Find(caller, program, found, why)) return;
    Run* run = Current(found.key);
    if (!run || run->end_logged) return;
    if (run->stays_open) run->child->AskToClose();
    else run->child->End();
}

std::filesystem::path PluginPrograms::ProgramDir(const std::string& caller, const std::string& program) const {
    std::lock_guard lock(mutex_);
    Found found;
    std::string why;
    if (!Find(caller, program, found, why)) return {};
    return found.plugin_dir / "programs" / found.program.id;
}

std::filesystem::path PluginPrograms::DataDir(const std::string& caller, const std::string& program) const {
    std::lock_guard lock(mutex_);
    Found found;
    std::string why;
    if (!Find(caller, program, found, why)) return {};
    const auto folder = UserFile(EngineStateDir(), std::filesystem::path("plugin-programs") /
                                                       FolderName(found.owner) / found.program.id);
    if (folder.empty()) return {};
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    return ec ? std::filesystem::path{} : folder;
}

}  // namespace cyxwiz::plugin
