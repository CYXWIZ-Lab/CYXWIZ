// start_with_computer.h - the one entry by which this system starts the node by
// itself: a value for the sign-in to Windows, a systemd user unit on Linux, a
// LaunchAgent on macOS.
#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::core {

// How a node is started, so that its next start is the same
struct NodeStart {
    std::filesystem::path program;       // cyxwiz-server-daemon; full paths
    std::filesystem::path folder;        // it starts in
    std::vector<std::string> arguments;  // UTF-8; the settings file as --config=FULL PATH
    // What else decides where it reads and writes
    std::vector<std::pair<std::string, std::string>> environment;

    bool operator==(const NodeStart&) const = default;
};

// The name of the node's program in its folder
#ifdef _WIN32
inline constexpr const char* kNodeProgram = "cyxwiz-server-daemon.exe";
#else
inline constexpr const char* kNodeProgram = "cyxwiz-server-daemon";
#endif

// NodeStart::environment, as it is set for this program
std::vector<std::pair<std::string, std::string>> StartEnvironment();

// The file of --config=; empty when there is none
std::filesystem::path SettingsFile(const NodeStart& start);

// What of it is not there (any more), as a sentence; empty: nothing
std::string WhatIsMissing(const NodeStart& start);

struct StartEntry {
    enum class When { ByHand, AtSignIn, WithComputer };
    When when = When::ByHand;
    NodeStart start;      // what the entry starts; no program: there is no entry
    std::string problem;  // why the entry does not start the node
    std::string note;     // why not before somebody signs in, where the system could
};

// On, Off and StartNow throw std::runtime_error with a sentence for the owner.
class StartWithComputer {
public:
    virtual ~StartWithComputer() = default;
    virtual StartEntry Now() = 0;
    // Writes the entry; one that says the same stays as it is
    virtual void On(const NodeStart& start) = 0;
    // A running node goes on. Returns what else the owner may want to switch off.
    virtual std::string Off() = 0;
    // Starts the node as the entry does, when none runs
    virtual void StartNow() = 0;
};

// Of this system and for this user; null where there is no such place
std::unique_ptr<StartWithComputer> StartOfThisSystem();
// When it starts the node by itself; an entry that cannot do it counts as none
StartEntry::When StartsByItself();

// The same at a place that a test gives. `run` is core::RunHidden: a program with
// its arguments, never through a shell.
using RunProgram = std::function<int(const std::vector<std::string>& args, std::string* output)>;
std::unique_ptr<StartWithComputer> StartBySystemd(std::filesystem::path folder, std::string user, RunProgram run);
std::unique_ptr<StartWithComputer> StartByLaunchAgent(std::filesystem::path folder, std::string user_id, RunProgram run);

// What those two write, and what an entry says
std::string SystemdUnit(const NodeStart& start);
NodeStart ReadSystemdUnit(const std::string& text);
std::string LaunchAgent(const NodeStart& start);
NodeStart ReadLaunchAgent(const std::string& text);

#ifdef _WIN32
// `key`: under HKEY_CURRENT_USER, in the place of Software\Microsoft\Windows
std::unique_ptr<StartWithComputer> StartBySignIn(std::wstring key);

// The entry's program: a small one without a window. The node itself would open a
// console window at every sign-in.
inline constexpr const wchar_t* kNodeStarter = L"cyxwiz-node-starter.exe";
// How the starter is called for a start, and what a command line of it starts
std::wstring StarterCommand(const NodeStart& start);
NodeStart ReadStarterCommand(const std::wstring& command);
#endif

}  // namespace cyxwiz::servernode::core
