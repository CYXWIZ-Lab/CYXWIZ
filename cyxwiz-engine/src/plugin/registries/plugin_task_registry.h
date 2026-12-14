#pragma once

// Plugins whose tasks are built in the graph (ITaskProvider, plugin API 1.7):
// the kinds of term each has, and the calls that check a task, list the models
// it can be about and read or write the plugin's task files. Keyed by plugin
// id: one provider per plugin, and the plugin's environment whose
// PluginEnvironmentInfo::task_setting is set runs the task. Calls into the
// plugin are crash-isolated: a crash comes back as an error.

#include "../interfaces/i_task_provider.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::plugin {

class PluginTaskRegistry {
public:
    static PluginTaskRegistry& Instance();

    PluginTaskRegistry(const PluginTaskRegistry&) = delete;
    PluginTaskRegistry& operator=(const PluginTaskRegistry&) = delete;

    // The description is copied into the Engine's own strings. A kind without
    // a name or a label, or listed twice in its group, is left out with a
    // warning. library_lease keeps the plugin's library loaded while a call
    // runs (may be null in tests).
    void Register(const std::string& plugin_id, const PluginTaskDescription& description, ITaskProvider* provider,
                  std::shared_ptr<void> library_lease);
    void RemoveByPlugin(const std::string& plugin_id);

    // The calls below reach the plugin on the calling thread: the Engine makes
    // them from its main thread only (ITaskProvider's contract), never from a
    // training thread.

    // What the plugin's tasks are made of. False: the plugin offers none.
    bool Find(const std::string& plugin_id, PluginTaskDescription& out) const;
    size_t GetCount() const;
    // Counts every Register and RemoveByPlugin: what was read from the registry before a change of
    // this number is out of date (a plugin loaded again offers the same count)
    uint64_t Changes() const;
    // The plugins that offer task terms, by id
    std::vector<std::string> PluginIds() const;

    // The models a task can be about now (none when the plugin fails).
    std::vector<PluginTaskModel> Models(const std::string& plugin_id) const;
    // The task checked against its model. False with error when the plugin
    // offers no tasks or failed; a task that does not fit is `out.fits` false.
    bool Check(const std::string& plugin_id, const std::string& task, PluginTaskCheck& out, std::string& error) const;
    bool WriteFile(const std::string& plugin_id, const std::string& task, const std::string& path,
                   std::string& error) const;
    bool ReadFile(const std::string& plugin_id, const std::string& path, std::string& task, std::string& error) const;

private:
    PluginTaskRegistry() = default;

    struct Registered {
        PluginTaskDescription description;
        ITaskProvider* provider = nullptr;  // non-owning
        std::shared_ptr<void> library_lease;
    };
    // The provider and a lease on its library, for a call outside the lock
    bool Provider(const std::string& plugin_id, ITaskProvider*& provider, std::shared_ptr<void>& lease,
                  std::string& error) const;

    mutable std::mutex mutex_;
    std::map<std::string, Registered> providers_;
    uint64_t changes_ = 0;
};

}  // namespace cyxwiz::plugin
