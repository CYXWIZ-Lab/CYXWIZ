#include "plugin_task_registry.h"

#include "../security/safe_execute.h"

#include <spdlog/spdlog.h>

#include <exception>
#include <set>
#include <utility>

namespace cyxwiz::plugin {

namespace {

// The plugin's strings copied into the Engine's own
std::string Own(const std::string& text) { return std::string(text.c_str()); }

PluginTaskParameter CopyParameter(const PluginTaskParameter& in) {
    PluginTaskParameter out;
    out.key = Own(in.key);
    out.label = Own(in.label);
    out.description = Own(in.description);
    out.kind = in.kind;
    out.part_kind = Own(in.part_kind);
    for (const auto& option : in.options) out.options.push_back({Own(option.value), Own(option.label)});
    out.count = in.count;
    out.unit = Own(in.unit);
    out.required = in.required;
    out.default_value = Own(in.default_value);
    return out;
}

bool ValidGroup(PluginTaskGroup group) {
    const int g = static_cast<int>(group);
    return g >= 0 && g < kPluginTaskGroupCount;
}

PluginTaskCheck CopyCheck(const PluginTaskCheck& in) {
    PluginTaskCheck out;
    out.fits = in.fits;
    out.message = Own(in.message);
    out.group = in.group;
    out.term = in.term;
    out.key = Own(in.key);
    for (const auto& group : in.terms) {
        std::vector<PluginTaskTermSummary> copied;
        for (const auto& term : group) copied.push_back({Own(term.note), Own(term.value), Own(term.detail)});
        out.terms.push_back(std::move(copied));
    }
    for (const auto& note : in.group_notes) out.group_notes.push_back(Own(note));
    for (const auto& parts : in.parts) {
        PluginTaskParts copied;
        copied.kind = Own(parts.kind);
        for (const auto& name : parts.names) copied.names.push_back(Own(name));
        copied.note = Own(parts.note);
        out.parts.push_back(std::move(copied));
    }
    out.advice = Own(in.advice);
    return out;
}

// Calls the plugin. An exception it throws is caught here, so its own words reach the user; a crash
// is caught by SafeExecute. False with what went wrong.
template <typename Call>
bool CallPlugin(const std::string& plugin_id, const char* operation, Call&& call, std::string& problem) {
    std::string thrown;
    bool threw = false;
    const auto result = security::SafeExecute(plugin_id, operation, [&]() {
        try {
            call();
        } catch (const std::exception& ex) {
            threw = true;
            thrown = ex.what();
        } catch (...) {
            threw = true;
            thrown = "it threw something that is not a std::exception";
        }
    });
    if (!result.success) {
        problem = result.error_message;
        return false;
    }
    if (threw) {
        problem = thrown;
        return false;
    }
    return true;
}

}  // namespace

PluginTaskRegistry& PluginTaskRegistry::Instance() {
    static PluginTaskRegistry instance;
    return instance;
}

void PluginTaskRegistry::Register(const std::string& plugin_id, const PluginTaskDescription& description,
                                  ITaskProvider* provider, std::shared_ptr<void> library_lease) {
    if (!provider) return;
    Registered entry;
    std::set<std::pair<int, std::string>> seen;
    for (const auto& kind : description.kinds) {
        PluginTaskTermKind copy;
        copy.group = kind.group;
        copy.kind = Own(kind.kind);
        copy.label = Own(kind.label);
        copy.description = Own(kind.description);
        if (copy.kind.empty() || copy.label.empty() || !ValidGroup(copy.group) ||
            !seen.insert({static_cast<int>(copy.group), copy.kind}).second) {
            spdlog::warn("PluginTaskRegistry: {} term kind '{}' not added: no name, no label, an unknown group, or "
                         "listed twice",
                         plugin_id, copy.kind);
            continue;
        }
        std::set<std::string> keys;
        for (const auto& parameter : kind.parameters) {
            if (parameter.key.empty() || !keys.insert(parameter.key).second) {
                spdlog::warn("PluginTaskRegistry: {} term kind '{}': a parameter without a key, or listed twice ('{}'), "
                             "is left out",
                             plugin_id, copy.kind, parameter.key);
                continue;
            }
            copy.parameters.push_back(CopyParameter(parameter));
        }
        entry.description.kinds.push_back(std::move(copy));
    }
    for (const auto& field : description.fields) {
        if (field.key.empty() || field.kind != PluginTaskParameterKind::Number) {
            spdlog::warn("PluginTaskRegistry: {} task number '{}' is left out: it has no key or is not a Number",
                         plugin_id, field.key);
            continue;
        }
        entry.description.fields.push_back(CopyParameter(field));
    }
    entry.description.file_extension = Own(description.file_extension);
    entry.description.file_label = Own(description.file_label);
    entry.description.models_panel_id = Own(description.models_panel_id);
    entry.provider = provider;
    entry.library_lease = std::move(library_lease);
    std::lock_guard lock(mutex_);
    if (providers_.count(plugin_id)) {
        spdlog::warn("PluginTaskRegistry: {} already offers tasks, skipping", plugin_id);
        return;
    }
    providers_[plugin_id] = std::move(entry);
    ++changes_;
}

void PluginTaskRegistry::RemoveByPlugin(const std::string& plugin_id) {
    std::lock_guard lock(mutex_);
    providers_.erase(plugin_id);
    ++changes_;
}

uint64_t PluginTaskRegistry::Changes() const {
    std::lock_guard lock(mutex_);
    return changes_;
}

bool PluginTaskRegistry::Find(const std::string& plugin_id, PluginTaskDescription& out) const {
    std::lock_guard lock(mutex_);
    const auto it = providers_.find(plugin_id);
    if (it == providers_.end()) return false;
    out = it->second.description;
    return true;
}

size_t PluginTaskRegistry::GetCount() const {
    std::lock_guard lock(mutex_);
    return providers_.size();
}

std::vector<std::string> PluginTaskRegistry::PluginIds() const {
    std::lock_guard lock(mutex_);
    std::vector<std::string> ids;
    for (const auto& [id, registered] : providers_) ids.push_back(id);
    return ids;
}

bool PluginTaskRegistry::Provider(const std::string& plugin_id, ITaskProvider*& provider, std::shared_ptr<void>& lease,
                                  std::string& error) const {
    std::lock_guard lock(mutex_);
    const auto it = providers_.find(plugin_id);
    if (it == providers_.end()) {
        error = "The plugin " + plugin_id + " is not loaded, or it no longer offers tasks.";
        return false;
    }
    provider = it->second.provider;
    lease = it->second.library_lease;  // the library stays loaded while the plugin is called
    return true;
}

std::vector<PluginTaskModel> PluginTaskRegistry::Models(const std::string& plugin_id) const {
    ITaskProvider* provider = nullptr;
    std::shared_ptr<void> lease;
    std::string error;
    if (!Provider(plugin_id, provider, lease, error)) return {};
    std::vector<PluginTaskModel> models;
    const bool ok = CallPlugin(
        plugin_id, "GetTaskModels",
        [&]() {
            for (const auto& model : provider->GetTaskModels()) {
                if (model.reference.empty()) continue;
                models.push_back({Own(model.reference), Own(model.label.empty() ? model.reference : model.label)});
            }
        },
        error);
    if (!ok) {
        spdlog::warn("Plugin {} failed to list its task models: {}", plugin_id, error);
        return {};
    }
    return models;
}

bool PluginTaskRegistry::Check(const std::string& plugin_id, const std::string& task, PluginTaskCheck& out,
                               std::string& error) const {
    out = PluginTaskCheck{};  // nothing of an earlier check stays when this one fails
    ITaskProvider* provider = nullptr;
    std::shared_ptr<void> lease;
    if (!Provider(plugin_id, provider, lease, error)) return false;
    std::string problem;
    if (!CallPlugin(plugin_id, "CheckTask", [&]() { out = CopyCheck(provider->CheckTask(task)); }, problem)) {
        out = PluginTaskCheck{};
        error = "The plugin " + plugin_id + " failed to check the task: " + problem;
        return false;
    }
    return true;
}

bool PluginTaskRegistry::WriteFile(const std::string& plugin_id, const std::string& task, const std::string& path,
                                   std::string& error) const {
    ITaskProvider* provider = nullptr;
    std::shared_ptr<void> lease;
    if (!Provider(plugin_id, provider, lease, error)) return false;
    bool ok = false;
    std::string reason, problem;
    if (!CallPlugin(plugin_id, "WriteTaskFile", [&]() { ok = provider->WriteTaskFile(task, path, reason); }, problem)) {
        error = "The plugin " + plugin_id + " failed to write the task file: " + problem;
        return false;
    }
    if (!ok) error = reason.empty() ? "The plugin " + plugin_id + " could not write the task file." : Own(reason);
    return ok;
}

bool PluginTaskRegistry::ReadFile(const std::string& plugin_id, const std::string& path, std::string& task,
                                  std::string& error) const {
    ITaskProvider* provider = nullptr;
    std::shared_ptr<void> lease;
    if (!Provider(plugin_id, provider, lease, error)) return false;
    bool ok = false;
    std::string reason, read, problem;
    if (!CallPlugin(plugin_id, "ReadTaskFile", [&]() { ok = provider->ReadTaskFile(path, read, reason); }, problem)) {
        error = "The plugin " + plugin_id + " failed to read the task file: " + problem;
        return false;
    }
    if (!ok) {
        error = reason.empty() ? "The plugin " + plugin_id + " could not read the task file." : Own(reason);
        return false;
    }
    task = Own(read);
    return true;
}

}  // namespace cyxwiz::plugin
