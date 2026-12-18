// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Programs a plugin brings and starts (plugin API 1.8): an editor with its own
// window, a converter, a labelling tool. plugin.json lists each one under
// "programs" with an id, a name and its file for each system, in the plugin's
// folder under programs/<id>/, and asks for the SystemCommands permission.
//
// The Engine starts only what plugin.json lists, without a shell or a console
// window. A program ends with the Engine, or when its plugin or the plugin
// that started it stops, unless its entry says "stays_open": an application
// where the user may have unsaved work.
//
// A large program can come in a plugin of its own that the user installs when
// they want it. That plugin names yours in the entry's "used_by", and you call
// the program by its plugin's id, a slash and its own id.

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::plugin {

enum class PluginProgramState {
    NotAvailable,  // not installed, not for this system, or not yours to start: see `message`
    Stopped,       // not started since the Engine started
    Running,
    Ended,         // it ran and ended: see `exit_code`
};

struct PluginProgramStatus {
    PluginProgramState state = PluginProgramState::NotAvailable;
    std::string name;     // its name in plugin.json; empty when it is not installed
    int exit_code = 0;    // Ended: -1 when it did not end by itself
    std::string message;  // NotAvailable: why, in words for the user
};

struct PluginProgramStart {
    std::string program;                 // "viewer", or "<plugin id>/viewer" of another plugin
    std::vector<std::string> arguments;  // UTF-8, passed as they are, one argument each
    // Added to the Engine's environment. A secret belongs here: arguments
    // show in the system's process lists.
    std::vector<std::pair<std::string, std::string>> environment;
};

// From PluginContext::GetPrograms(). Call it on the UI thread; no call waits
// for the program, and Status is cheap enough to ask every frame.
class IProgramService {
public:
    virtual ~IProgramService() = default;

    virtual PluginProgramStatus Status(const std::string& program) = 0;
    // One copy of a program runs at a time. One that stays open and was left
    // by an earlier run of the Engine is not known here: let it say itself in
    // its DataDir that it is open. False with the reason when it did not start.
    // It starts in its DataDir; what it prints goes to output.log there.
    virtual bool Start(const PluginProgramStart& start, std::string& error) = 0;
    // Brings its window to the front. False when it shows no window yet or the
    // system has no way to do it (Windows only for now): ask the program itself then.
    virtual bool Show(const std::string& program) = 0;
    // A program that stays open is asked to close as its window's X does, and
    // may ask the user to save first. Any other is ended at once.
    virtual void Stop(const std::string& program) = 0;

    // The program's files, programs/<id>/ in its plugin's folder. Only read
    // them: an installed add-on with a changed or added file does not load.
    virtual std::filesystem::path ProgramDir(const std::string& program) const = 0;
    // Where the program writes its settings and caches: a folder the Engine
    // keeps for it (created here), also when its plugin is updated. Both are
    // empty for a program that is not available.
    virtual std::filesystem::path DataDir(const std::string& program) const = 0;
};

} // namespace cyxwiz::plugin
