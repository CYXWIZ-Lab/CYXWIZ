#include "plugin_task_registry.h"

#include <spdlog/spdlog.h>

#include <set>
#include <utility>

namespace cyxwiz::plugin {

PluginTaskRegistry& PluginTaskRegistry::Instance() {
    static PluginTaskRegistry instance;
    return instance;
}

PluginOffer PluginTaskRegistry::Register(const std::string& plugin_id, const CyxwizEnvironmentApi* api,
                                         std::shared_ptr<void> library_lease) {
    PluginOffer offer;
    Registered entry;
    entry.client = EnvironmentClient(plugin_id, api, std::move(library_lease));
    if (offer.words = entry.client.Problem(); !offer.words.empty()) return offer;
    PluginTaskDescription described;
    // No turn to wait for: nothing else asks the plugin about its tasks before it is in the registry
    offer.reply = entry.client.Ask("tasks", {}, described, offer.words);
    if (offer.reply != PluginReply::Done) return offer;
    offer.listed = static_cast<int>(described.kinds.size());
    std::set<std::pair<int, std::string>> seen;
    for (auto& kind : described.kinds) {
        if (kind.kind.empty() || kind.label.empty() || !seen.insert({static_cast<int>(kind.group), kind.kind}).second) {
            spdlog::warn("PluginTaskRegistry: {} term kind '{}' not added: no name, no label, or listed twice", plugin_id,
                         kind.kind);
            continue;
        }
        std::set<std::string> keys;
        std::erase_if(kind.parameters, [&](const PluginTaskParameter& parameter) {
            if (!parameter.key.empty() && keys.insert(parameter.key).second) return false;
            spdlog::warn("PluginTaskRegistry: {} term kind '{}': a parameter without a key, or listed twice ('{}'), "
                         "is left out",
                         plugin_id, kind.kind, parameter.key);
            return true;
        });
        entry.description.kinds.push_back(std::move(kind));
    }
    entry.description.fields = std::move(described.fields);
    std::erase_if(entry.description.fields, [&](const PluginTaskParameter& field) {
        if (!field.key.empty() && field.kind == PluginTaskParameterKind::Number) return false;
        spdlog::warn("PluginTaskRegistry: {} task number '{}' is left out: it has no key or is not a Number", plugin_id,
                     field.key);
        return true;
    });
    entry.description.file_extension = std::move(described.file_extension);
    entry.description.file_label = std::move(described.file_label);
    entry.description.models_panel_id = std::move(described.models_panel_id);
    std::lock_guard lock(mutex_);
    if (providers_.count(plugin_id)) {
        spdlog::warn("PluginTaskRegistry: {} already offers tasks, skipping", plugin_id);
        return offer;
    }
    providers_[plugin_id] = std::move(entry);
    ++changes_;
    return offer;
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

bool PluginTaskRegistry::Client(const std::string& plugin_id, Turn& turn, std::string& error) const {
    {
        std::lock_guard lock(mutex_);
        const auto it = providers_.find(plugin_id);
        if (it == providers_.end()) {
            error = "The plugin " + plugin_id + " is not loaded, or it no longer offers tasks.";
            return false;
        }
        turn.client = it->second.client;
        turn.calls = it->second.calls;
    }
    // Waited for outside the registry's lock: a slow answer holds up this plugin's next question, nothing else
    turn.held = std::unique_lock(*turn.calls);
    return true;
}

std::vector<PluginTaskModel> PluginTaskRegistry::Models(const std::string& plugin_id) const {
    Turn turn;
    std::string words;
    if (!Client(plugin_id, turn, words)) return {};
    text::TaskModels answer;
    if (turn.client.Ask("task_models", {}, answer, words) != PluginReply::Done) {
        spdlog::warn("Plugin {} failed to list its task models: {}", plugin_id, words);
        return {};
    }
    std::erase_if(answer.models, [](const PluginTaskModel& model) { return model.reference.empty(); });
    for (auto& model : answer.models)
        if (model.label.empty()) model.label = model.reference;
    return std::move(answer.models);
}

bool PluginTaskRegistry::Check(const std::string& plugin_id, const std::string& task, PluginTaskCheck& out,
                               std::string& error) const {
    out = PluginTaskCheck{};  // nothing of an earlier check stays when this one fails
    Turn turn;
    if (!Client(plugin_id, turn, error)) return false;
    text::Question asked;
    asked.task = task;
    PluginTaskCheck check;
    std::string words;
    if (turn.client.Ask("check_task", asked, check, words) != PluginReply::Done) {
        error = "The plugin " + plugin_id + " failed to check the task: " + words;
        return false;
    }
    out = std::move(check);
    return true;
}

bool PluginTaskRegistry::WriteFile(const std::string& plugin_id, const std::string& task, const std::string& path,
                                   std::string& error) const {
    Turn turn;
    if (!Client(plugin_id, turn, error)) return false;
    text::Question asked;
    asked.task = task;
    asked.path = path;
    std::string words;
    const PluginReply reply = turn.client.Say("write_task_file", asked, words);
    if (reply == PluginReply::Done) return true;
    if (reply == PluginReply::Failed) error = "The plugin " + plugin_id + " failed to write the task file: " + words;
    else error = words.empty() ? "The plugin " + plugin_id + " could not write the task file." : words;
    return false;
}

bool PluginTaskRegistry::ReadFile(const std::string& plugin_id, const std::string& path, std::string& task,
                                  std::string& error) const {
    Turn turn;
    if (!Client(plugin_id, turn, error)) return false;
    text::Question asked, read;
    asked.path = path;
    std::string words;
    const PluginReply reply = turn.client.Ask("read_task_file", asked, read, words);
    if (reply == PluginReply::Done) {
        task = std::move(read.task);
        return true;
    }
    if (reply == PluginReply::Failed) error = "The plugin " + plugin_id + " failed to read the task file: " + words;
    else error = words.empty() ? "The plugin " + plugin_id + " could not read the task file." : words;
    return false;
}

}  // namespace cyxwiz::plugin
