#include "core/start_with_computer.h"

#include "core/child_process.h"
#include "core/path_text.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <pwd.h>
#include <unistd.h>
#endif

namespace cyxwiz::servernode::core {

namespace fs = std::filesystem;
using cyxwiz::PathFromText;
using cyxwiz::PathText;

namespace {

constexpr const char* kConfig = "--config=";

// None of the formats holds a line break, and all of them are UTF-8
void CheckText(const NodeStart& start) {
    const auto check = [](const std::string& text) {
        if (!cyxwiz::IsUtf8(text) ||
            std::any_of(text.begin(), text.end(), [](unsigned char c) { return c < 0x20 || c == 0x7F; })) {
            throw std::runtime_error("This name has a character that an entry cannot hold: " + text);
        }
    };
    check(PathText(start.program));
    check(PathText(start.folder));
    for (const auto& argument : start.arguments) check(argument);
    for (const auto& [name, value] : start.environment) check(name + "=" + value);
}

std::string Replaced(std::string text, const std::string& what, const std::string& with) {
    for (size_t at = 0; (at = text.find(what, at)) != std::string::npos; at += with.size()) text.replace(at, what.size(), with);
    return text;
}

std::optional<std::string> ReadText(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return std::nullopt;
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

void WriteText(const fs::path& file, const std::string& text) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    std::ofstream out(file, std::ios::binary);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("This file could not be written: " + PathText(file));
}

void RemoveFile(const fs::path& file) {
    std::error_code ec;
    fs::remove(file, ec);
    if (ec) throw std::runtime_error("This file could not be removed: " + PathText(file));
}

// ===== Linux: a systemd user unit =====

constexpr const char* kUnit = "cyxwiz-server-node.service";

// One word of ExecStart= or Environment=. "%" starts one of systemd's names everywhere.
std::string UnitWord(const std::string& text) {
    return "\"" + Replaced(Replaced(Replaced(text, "\\", "\\\\"), "\"", "\\\""), "%", "%%") + "\"";
}

std::vector<std::string> ReadUnitWords(const std::string& line) {
    std::vector<std::string> words;
    bool in_word = false, quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (!quoted && c == ' ') {
            in_word = false;
            continue;
        }
        if (!in_word) words.emplace_back();
        in_word = true;
        if (c == '"') {
            quoted = !quoted;
            continue;
        }
        if ((c == '\\' || (c == '%' && line.substr(i, 2) == "%%")) && i + 1 < line.size()) c = line[++i];
        words.back() += c;
    }
    return words;
}

class SystemdEntry final : public StartWithComputer {
public:
    SystemdEntry(fs::path folder, std::string user, RunProgram run)
        : file_(std::move(folder) / kUnit), user_(std::move(user)), run_(std::move(run)) {}

    StartEntry Now() override {
        StartEntry entry;
        const auto text = ReadText(file_);
        if (!text) return entry;
        entry.start = ReadSystemdUnit(*text);
        std::string enabled;
        run_({"systemctl", "--user", "is-enabled", kUnit}, &enabled);
        if (enabled.empty()) entry.problem = "systemd does not answer for your account.";
        else if (enabled.rfind("enabled", 0) != 0) entry.problem = "It is switched off in systemd.";
        else entry.problem = WhatIsMissing(entry.start);
        if (!entry.problem.empty()) return entry;
        entry.when = Lingers() ? StartEntry::When::WithComputer : StartEntry::When::AtSignIn;
        if (entry.when == StartEntry::When::AtSignIn) {
            entry.note = "This system does not let your programs run while you are not signed in. Whoever administers it can "
                         "allow that: sudo loginctl enable-linger " + user_;
        }
        return entry;
    }

    void On(const NodeStart& start) override {
        CheckText(start);
        if (run_({"systemctl", "--user", "show", "--property=Version"}, nullptr) != 0) {
            throw std::runtime_error("This needs systemd, and it does not answer for your account here (systemctl --user). "
                                     "Let what starts programs on this system start cyxwiz-server-daemon.");
        }
        const auto text = SystemdUnit(start);
        if (ReadText(file_) != text) WriteText(file_, text);
        run_({"systemctl", "--user", "daemon-reload"}, nullptr);
        std::string loaded;  // it enables one that it cannot start as well
        run_({"systemctl", "--user", "show", kUnit, "--property=LoadState"}, &loaded);
        if (loaded.rfind("LoadState=loaded", 0) != 0) {
            Off();
            throw std::runtime_error("systemd cannot start this program: " + PathText(start.program) +
                                     ". Its name and those of its folders may have no quotes and no backslash.");
        }
        if (run_({"systemctl", "--user", "enable", kUnit}, nullptr) != 0) {
            throw std::runtime_error("systemd did not take " + PathText(file_) + ". Why: systemctl --user enable " + kUnit);
        }
        // Without a question for a password; Now says it when the system refuses
        if (!Lingers()) run_({"loginctl", "--no-ask-password", "enable-linger"}, nullptr);
    }

    std::string Off() override {
        if (!fs::exists(file_)) return {};
        run_({"systemctl", "--user", "disable", kUnit}, nullptr);
        RemoveFile(file_);
        run_({"systemctl", "--user", "daemon-reload"}, nullptr);
        if (!Lingers()) return {};
        // Other programs of this user may need it: not ours to switch off
        return "Your programs may still run while you are not signed in. If nothing else needs that: loginctl disable-linger";
    }

    void StartNow() override {
        run_({"systemctl", "--user", "reset-failed", kUnit}, nullptr);  // it failed too often: systemd would refuse
        if (run_({"systemctl", "--user", "start", kUnit}, nullptr) != 0) {
            throw std::runtime_error(std::string("systemd could not start the node. Why: systemctl --user status ") + kUnit);
        }
    }

private:
    bool Lingers() const {
        std::string answer;
        return run_({"loginctl", "show-user", user_, "--property=Linger"}, &answer) == 0 && answer.rfind("Linger=yes", 0) == 0;
    }

    fs::path file_;
    std::string user_;
    RunProgram run_;
};

// ===== macOS: a LaunchAgent =====

constexpr const char* kLabel = "ai.cyxwiz.server-node";

std::string Xml(const std::string& text) {
    return Replaced(Replaced(Replaced(text, "&", "&amp;"), "<", "&lt;"), ">", "&gt;");
}

std::string FromXml(const std::string& text) {
    return Replaced(Replaced(Replaced(text, "&gt;", ">"), "&lt;", "<"), "&amp;", "&");
}

// What stands between two marks after `from`, which moves behind it; nothing when there is no more
std::optional<std::string> Between(const std::string& text, const std::string& begin, const std::string& end, size_t& from) {
    const auto start = text.find(begin, from);
    if (start == std::string::npos) return std::nullopt;
    const auto stop = text.find(end, start + begin.size());
    if (stop == std::string::npos) return std::nullopt;
    from = stop + end.size();
    return text.substr(start + begin.size(), stop - start - begin.size());
}

class LaunchAgentEntry final : public StartWithComputer {
public:
    LaunchAgentEntry(fs::path folder, std::string user_id, RunProgram run)
        : file_(std::move(folder) / (std::string(kLabel) + ".plist")), domain_("gui/" + std::move(user_id)), run_(std::move(run)) {}

    StartEntry Now() override {
        StartEntry entry;
        const auto text = ReadText(file_);
        if (!text) return entry;
        entry.start = ReadLaunchAgent(*text);
        entry.problem = WhatIsMissing(entry.start);
        if (entry.problem.empty()) entry.when = StartEntry::When::AtSignIn;
        return entry;
    }

    // macOS reads the folder at the next sign-in. Told of it now, it would start a
    // second node beside the one that runs.
    void On(const NodeStart& start) override {
        CheckText(start);
        const auto text = LaunchAgent(start);
        if (ReadText(file_) != text) WriteText(file_, text);
    }

    std::string Off() override {
        RemoveFile(file_);
        return {};
    }

    void StartNow() override {
        // An entry macOS read earlier can be an older one
        run_({"launchctl", "bootout", domain_ + "/" + kLabel}, nullptr);
        if (run_({"launchctl", "bootstrap", domain_, PathText(file_)}, nullptr) != 0) {
            throw std::runtime_error("macOS did not start the node. It does when you sign in at this Mac the next time.");
        }
    }

private:
    fs::path file_;
    std::string domain_;
    RunProgram run_;
};

#ifdef _WIN32
// ===== Windows: a value for the sign-in =====

constexpr const wchar_t* kValue = L"CyxWiz Server Node";

class SignInEntry final : public StartWithComputer {
public:
    explicit SignInEntry(const std::wstring& key)
        : run_(key + L"\\CurrentVersion\\Run"), switches_(key + L"\\CurrentVersion\\Explorer\\StartupApproved\\Run") {}

    StartEntry Now() override {
        StartEntry entry;
        const auto command = Command();
        if (command.empty()) return entry;
        entry.start = ReadStarterCommand(command);
        const auto starter = entry.start.program.parent_path() / kNodeStarter;
        if (SwitchedOff()) entry.problem = "It is switched off in the Task Manager, under Startup apps.";
        else entry.problem = WhatIsMissing(entry.start);
        if (entry.problem.empty() && !fs::exists(starter)) entry.problem = "Its starter is not there: " + PathText(starter);
        if (entry.problem.empty()) entry.when = StartEntry::When::AtSignIn;
        return entry;
    }

    void On(const NodeStart& start) override {
        CheckText(start);
        const auto starter = start.program.parent_path() / kNodeStarter;
        if (!fs::exists(starter)) {
            throw std::runtime_error("The node's starter is missing. It belongs beside the node's program: " + PathText(starter));
        }
        const auto command = StarterCommand(start);
        if (command.size() >= 260) {
            throw std::runtime_error("Windows starts nothing whose command is longer than 260 characters, and this one has " +
                                     std::to_string(command.size()) +
                                     ". Put the node's options in its settings file, or its files in a folder with a shorter name.");
        }
        if (command != Command()) {
            const auto bytes = static_cast<DWORD>((command.size() + 1) * sizeof(wchar_t));
            if (RegSetKeyValueW(HKEY_CURRENT_USER, run_.c_str(), kValue, REG_SZ, command.c_str(), bytes) != ERROR_SUCCESS) {
                throw std::runtime_error("Windows did not take the entry.");
            }
        }
        if (SwitchedOff()) RegDeleteKeyValueW(HKEY_CURRENT_USER, switches_.c_str(), kValue);
    }

    std::string Off() override {
        const auto removed = RegDeleteKeyValueW(HKEY_CURRENT_USER, run_.c_str(), kValue);
        if (removed != ERROR_SUCCESS && removed != ERROR_FILE_NOT_FOUND) {
            throw std::runtime_error("Windows did not remove the entry.");
        }
        RegDeleteKeyValueW(HKEY_CURRENT_USER, switches_.c_str(), kValue);
        return {};
    }

    void StartNow() override {
        cyxwiz::core::ChildProgramStart starter;
        const auto start = ReadStarterCommand(Command());
        starter.program = start.program.parent_path() / kNodeStarter;
        starter.arguments = StarterArguments(start);
        starter.ends_with_parent = false;
        std::string error;
        if (!cyxwiz::core::ChildProgram::Start(starter, error)) throw std::runtime_error("The node did not start: " + error);
    }

    static std::vector<std::string> StarterArguments(const NodeStart& start) {
        std::vector<std::string> arguments;
        if (start.folder != start.program.parent_path()) arguments.push_back(kFolder + PathText(start.folder));
        for (const auto& [name, value] : start.environment) arguments.push_back(kSet + name + "=" + value);
        const auto settings = SettingsFile(start).lexically_relative(start.folder);
        for (const auto& argument : start.arguments) {
            // Said from the folder on, for the 260 characters that Windows takes
            const bool inside = argument.rfind(kConfig, 0) == 0 && !settings.empty() && *settings.begin() != "..";
            arguments.push_back(inside ? kConfig + PathText(settings) : argument);
        }
        return arguments;
    }

    static inline const std::string kFolder = "--start-folder=", kSet = "--set=";

private:
    std::wstring Command() const {
        DWORD bytes = 0;
        if (RegGetValueW(HKEY_CURRENT_USER, run_.c_str(), kValue, RRF_RT_REG_SZ, nullptr, nullptr, &bytes) != ERROR_SUCCESS) return {};
        std::wstring command(bytes / sizeof(wchar_t), L'\0');
        if (RegGetValueW(HKEY_CURRENT_USER, run_.c_str(), kValue, RRF_RT_REG_SZ, nullptr, command.data(), &bytes) != ERROR_SUCCESS) return {};
        command.resize(std::char_traits<wchar_t>::length(command.c_str()));
        return command;
    }

    // The Task Manager keeps its switch apart from the value: an odd first byte is off
    bool SwitchedOff() const {
        BYTE state[64] = {};
        DWORD bytes = sizeof(state);
        return RegGetValueW(HKEY_CURRENT_USER, switches_.c_str(), kValue, RRF_RT_REG_BINARY, nullptr, state, &bytes) == ERROR_SUCCESS &&
               (state[0] & 1) != 0;
    }

    std::wstring run_, switches_;
};
#endif

}  // namespace

std::vector<std::pair<std::string, std::string>> StartEnvironment() {
    std::vector<std::pair<std::string, std::string>> set;
    for (const char* name : {"CYXWIZ_NODE_DATA_DIR",
#ifndef _WIN32
                             // Of a terminal; what the system starts does not have them
                             "LD_LIBRARY_PATH", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME",
#endif
                            }) {
        const char* value = std::getenv(name);
        if (value && *value) set.emplace_back(name, PathText(value));
    }
    return set;
}

fs::path SettingsFile(const NodeStart& start) {
    for (const auto& argument : start.arguments) {
        if (argument.rfind(kConfig, 0) == 0) return PathFromText(argument.substr(std::char_traits<char>::length(kConfig)));
    }
    return {};
}

std::string WhatIsMissing(const NodeStart& start) {
    std::error_code ec;
    if (!fs::exists(start.program, ec)) return "Its program is not there: " + PathText(start.program);
    if (!fs::is_directory(start.folder, ec)) return "Its folder is not there: " + PathText(start.folder);
    const auto settings = SettingsFile(start);
    if (!settings.empty() && !fs::exists(settings, ec)) return "Its settings file is not there: " + PathText(settings);
    return {};
}

std::string SystemdUnit(const NodeStart& start) {
    std::string command = UnitWord(PathText(start.program));  // systemd leaves a "$" alone in this one
    for (const auto& argument : start.arguments) command += " " + UnitWord(Replaced(argument, "$", "$$"));
    std::string unit = "# Written by: cyxwiz-node service on\n"
                       "[Unit]\n"
                       "Description=CyxWiz Server Node\n"
                       "# One that fails again and again is left alone\n"
                       "StartLimitIntervalSec=600\n"
                       "StartLimitBurst=5\n"
                       "\n"
                       "[Service]\n"
                       "Type=exec\n"
                       "ExecStart=" + command + "\n"
                       "WorkingDirectory=" + Replaced(PathText(start.folder), "%", "%%") + "\n";
    for (const auto& [name, value] : start.environment) unit += "Environment=" + UnitWord(name + "=" + value) + "\n";
    return unit + "# After a crash; not after: cyxwiz-node stop\n"
                  "Restart=on-failure\n"
                  "RestartSec=15\n"
                  "# A job saves where it is\n"
                  "TimeoutStopSec=90\n"
                  "\n"
                  "[Install]\n"
                  "WantedBy=default.target\n";
}

NodeStart ReadSystemdUnit(const std::string& text) {
    NodeStart start;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        const auto equals = line.find('=');
        if (equals == std::string::npos) continue;
        const auto name = line.substr(0, equals), value = line.substr(equals + 1);
        if (name == "WorkingDirectory") start.folder = PathFromText(Replaced(value, "%%", "%"));
        if (name != "ExecStart" && name != "Environment") continue;
        auto words = ReadUnitWords(value);
        if (words.empty()) continue;
        if (name == "ExecStart") {
            start.program = PathFromText(words.front());
            words.erase(words.begin());
            for (auto& word : words) start.arguments.push_back(Replaced(word, "$$", "$"));
        } else if (const auto split = words.front().find('='); split != std::string::npos) {
            start.environment.emplace_back(words.front().substr(0, split), words.front().substr(split + 1));
        }
    }
    return start;
}

std::string LaunchAgent(const NodeStart& start) {
    const auto string = [](const std::string& text) { return "<string>" + Xml(text) + "</string>\n"; };
    std::string plist = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
                        "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
                        "<!-- Written by: cyxwiz-node service on -->\n"
                        "<plist version=\"1.0\">\n<dict>\n"
                        "  <key>Label</key>\n  " + string(kLabel) +
                        "  <key>ProgramArguments</key>\n  <array>\n    " + string(PathText(start.program));
    for (const auto& argument : start.arguments) plist += "    " + string(argument);
    plist += "  </array>\n  <key>WorkingDirectory</key>\n  " + string(PathText(start.folder));
    if (!start.environment.empty()) {
        plist += "  <key>EnvironmentVariables</key>\n  <dict>\n";
        for (const auto& [name, value] : start.environment) plist += "    <key>" + Xml(name) + "</key>\n    " + string(value);
        plist += "  </dict>\n";
    }
    return plist + "  <key>RunAtLoad</key>\n  <true/>\n"
                   "  <!-- After a crash; not after: cyxwiz-node stop -->\n"
                   "  <key>KeepAlive</key>\n  <dict>\n    <key>SuccessfulExit</key>\n    <false/>\n  </dict>\n"
                   "  <key>ThrottleInterval</key>\n  <integer>15</integer>\n"
                   "  <!-- A job saves where it is -->\n"
                   "  <key>ExitTimeOut</key>\n  <integer>90</integer>\n"
                   "  <!-- Training gets the whole processor -->\n"
                   "  <key>ProcessType</key>\n  <string>Interactive</string>\n"
                   "</dict>\n</plist>\n";
}

NodeStart ReadLaunchAgent(const std::string& text) {
    NodeStart start;
    size_t at = 0;
    if (const auto words = Between(text, "<key>ProgramArguments</key>", "</array>", at)) {
        size_t in = 0;
        while (const auto word = Between(*words, "<string>", "</string>", in)) {
            if (start.program.empty()) start.program = PathFromText(FromXml(*word));
            else start.arguments.push_back(FromXml(*word));
        }
    }
    at = text.find("<key>WorkingDirectory</key>");
    if (at != std::string::npos) start.folder = PathFromText(FromXml(Between(text, "<string>", "</string>", at).value_or("")));
    at = 0;
    if (const auto values = Between(text, "<key>EnvironmentVariables</key>", "</dict>", at)) {
        size_t in = 0;
        while (const auto name = Between(*values, "<key>", "</key>", in)) {
            start.environment.emplace_back(FromXml(*name), FromXml(Between(*values, "<string>", "</string>", in).value_or("")));
        }
    }
    return start;
}

std::unique_ptr<StartWithComputer> StartBySystemd(fs::path folder, std::string user, RunProgram run) {
    return std::make_unique<SystemdEntry>(std::move(folder), std::move(user), std::move(run));
}

std::unique_ptr<StartWithComputer> StartByLaunchAgent(fs::path folder, std::string user_id, RunProgram run) {
    return std::make_unique<LaunchAgentEntry>(std::move(folder), std::move(user_id), std::move(run));
}

#ifdef _WIN32

std::unique_ptr<StartWithComputer> StartBySignIn(std::wstring key) { return std::make_unique<SignInEntry>(key); }

std::wstring StarterCommand(const NodeStart& start) {
    std::vector<std::wstring> words{(start.program.parent_path() / kNodeStarter).wstring()};
    for (const auto& argument : SignInEntry::StarterArguments(start)) words.push_back(PathFromText(argument).wstring());
    return cyxwiz::core::WindowsCommandLine(words);
}

NodeStart ReadStarterCommand(const std::wstring& command) {
    NodeStart start;
    int count = 0;
    wchar_t** words = command.empty() ? nullptr : CommandLineToArgvW(command.c_str(), &count);
    for (int i = 0; i < count; ++i) {
        const auto word = PathText(words[i]);
        if (i == 0) {
            start.folder = fs::path(words[i]).parent_path();
            start.program = start.folder / kNodeProgram;
        } else if (word.rfind(SignInEntry::kFolder, 0) == 0) {
            start.folder = PathFromText(word.substr(SignInEntry::kFolder.size()));
        } else if (const auto equals = word.find('=', SignInEntry::kSet.size());
                   word.rfind(SignInEntry::kSet, 0) == 0 && equals != std::string::npos) {
            start.environment.emplace_back(word.substr(SignInEntry::kSet.size(), equals - SignInEntry::kSet.size()),
                                           word.substr(equals + 1));
        } else {
            start.arguments.push_back(word);
        }
    }
    if (words) LocalFree(words);
    for (auto& argument : start.arguments) {
        if (const auto settings = SettingsFile({{}, {}, {argument}, {}}); settings.is_relative() && !settings.empty()) {
            argument = kConfig + PathText((start.folder / settings).lexically_normal());
        }
    }
    return start;
}

std::unique_ptr<StartWithComputer> StartOfThisSystem() { return StartBySignIn(L"Software\\Microsoft\\Windows"); }

#else

std::unique_ptr<StartWithComputer> StartOfThisSystem() {
    const auto run = [](const std::vector<std::string>& args, std::string* output) { return cyxwiz::core::RunHidden(args, output); };
    const auto folder = [](const char* variable) {
        const char* value = std::getenv(variable);
        return fs::path(value ? value : "");
    };
    [[maybe_unused]] const auto home = folder("HOME");
#if defined(__APPLE__)
    if (home.empty()) return nullptr;
    return StartByLaunchAgent(home / "Library" / "LaunchAgents", std::to_string(getuid()), run);
#elif defined(__linux__)
    auto settings = folder("XDG_CONFIG_HOME");
    if (settings.empty() && !home.empty()) settings = home / ".config";
    const passwd* user = getpwuid(getuid());
    if (settings.empty() || !user) return nullptr;
    return StartBySystemd(settings / "systemd" / "user", user->pw_name, run);
#else
    return nullptr;
#endif
}

#endif

StartEntry::When StartsByItself() {
    const auto entry = StartOfThisSystem();
    const auto now = entry ? entry->Now() : StartEntry{};
    return now.problem.empty() ? now.when : StartEntry::When::ByHand;
}

}  // namespace cyxwiz::servernode::core
