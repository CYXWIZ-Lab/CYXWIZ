#pragma once

// The programs plugins bring (plugin.json "programs", plugin API 1.8): what
// each plugin lists, and the ones the Engine runs for them. A plugin reaches
// it through PluginContext::GetPrograms() (EnginePluginContext).

#include "interfaces/i_program_service.h"
#include "../core/child_process.h"

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::plugin {

struct PluginProgram {
    std::string id;
    std::string name;
    std::string entry;                 // relative to the plugin's folder; empty: not for this system
    bool stays_open = false;
    std::vector<std::string> used_by;  // other plugins that may start it
};

// plugin.json's "programs" (none when it lists none). False with the reason
// when an entry is wrong: an id that is not a plain name, an entry outside
// programs/<id>/. Whether the file exists is asked when it is started.
bool ReadPluginPrograms(const std::filesystem::path& plugin_dir, std::vector<PluginProgram>& programs,
                        std::string& error);

class PluginPrograms {
public:
    static PluginPrograms& Instance();

    PluginPrograms(const PluginPrograms&) = delete;
    PluginPrograms& operator=(const PluginPrograms&) = delete;

    void Register(const std::string& plugin_id, const std::filesystem::path& plugin_dir,
                  std::vector<PluginProgram> programs);
    // The plugin stopped: its programs are no longer offered, and those it
    // brought or started end, except the ones that stay open.
    void RemoveByPlugin(const std::string& plugin_id);
    // Programs of other plugins that name `plugin_id` in "used_by".
    std::vector<PluginProgram> OfferedTo(const std::string& plugin_id) const;

    // IProgramService for the plugin `caller`.
    PluginProgramStatus Status(const std::string& caller, const std::string& program);
    bool Start(const std::string& caller, const PluginProgramStart& start, std::string& error);
    bool Show(const std::string& caller, const std::string& program);
    void Stop(const std::string& caller, const std::string& program);
    std::filesystem::path ProgramDir(const std::string& caller, const std::string& program) const;
    std::filesystem::path DataDir(const std::string& caller, const std::string& program) const;

private:
    PluginPrograms() = default;

    struct Offer {
        std::filesystem::path plugin_dir;
        std::vector<PluginProgram> programs;
    };
    struct Run {
        std::unique_ptr<core::ChildProgram> child;
        std::string name;
        std::string started_by;
        bool stays_open = false;
        bool end_logged = false;
    };
    struct Found {
        std::string key;  // "<plugin id>/<program id>"
        std::string owner;
        std::filesystem::path plugin_dir;
        PluginProgram program;
    };
    // False with why `caller` cannot use the program. Needs mutex_.
    bool Find(const std::string& caller, const std::string& program, Found& found, std::string& why) const;
    // Null when it never ran. Logs the first time it is seen ended. Needs mutex_.
    Run* Current(const std::string& key);

    mutable std::mutex mutex_;
    std::map<std::string, Offer> offers_;  // by plugin id
    std::map<std::string, Run> runs_;      // by "<plugin id>/<program id>"
};

}  // namespace cyxwiz::plugin
