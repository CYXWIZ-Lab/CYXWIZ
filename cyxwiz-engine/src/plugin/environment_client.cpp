#include "environment_client.h"

#include <spdlog/spdlog.h>

#include <utility>

namespace cyxwiz::plugin {

void PluginWords::Write(void* to, const char* text, uint64_t size) noexcept {
    auto& words = *static_cast<PluginWords*>(to);
    if (!text || size == 0 || words.too_many_) return;
    words.too_many_ = size > kMost - words.text.size();
    if (words.too_many_) return;
    try {
        words.text.append(text, static_cast<size_t>(size));
    } catch (...) {  // no memory for it
        words.too_many_ = true;
    }
}

void MakeUtf8(std::string& text) {
    std::string out;
    size_t kept = 0;  // `out` has the text up to here
    for (size_t at = 0; at < text.size();) {
        if (const size_t size = text::Utf8Size(text, at)) {
            at += size;
            continue;
        }
        out.append(text, kept, at - kept);
        out += "\xEF\xBF\xBD";
        kept = ++at;
    }
    if (kept == 0) return;
    out.append(text, kept);
    text = std::move(out);
}

void ReleaseEnvironmentBatch(const std::string& plugin_id, const CyxwizEnvironmentBatch* batch) {
    if (!batch) return;
    const auto result = security::SafeExecute(plugin_id, "ReleaseEnvironments", [batch] {
        if (batch->size >= sizeof(CyxwizEnvironmentBatch) && batch->release) batch->release(batch->self);
    });
    if (!result.success) spdlog::warn("Plugin {} failed to release its environments: {}", plugin_id, result.error_message);
}

std::string EnvironmentClient::Problem() const {
    if (!api_) return "It gives none.";
    // The table is the plugin's memory: it is read where a pointer to nowhere is the plugin's failure
    // and not the Engine's. Every version of it starts with its version and its size.
    CyxwizEnvironmentApi table{};
    const auto read = security::SafeExecute(plugin_id_, "the reading of its environment functions", [&] {
        table.version = api_->version;
        table.size = api_->size;
        if (table.version == CYXWIZ_ENVIRONMENT_API_VERSION && table.size >= sizeof table) table = *api_;
    });
    if (!read.success) return "They cannot be read: " + read.error_message;
    if (table.version != CYXWIZ_ENVIRONMENT_API_VERSION)
        return "They are for version " + std::to_string(table.version) +
               " of plugin/environment_api.h, and this Engine reads version " +
               std::to_string(CYXWIZ_ENVIRONMENT_API_VERSION) + ".";
    if (table.size < sizeof table || !table.ask || !table.create || !table.extension || !table.close)
        return "Not all of their functions are there.";
    return {};
}

PluginReply EnvironmentClient::Say(const char* question, const text::Question& with, std::string& words) const {
    const std::string asked = text::Writer::Text(with);
    return CallPlugin(
        plugin_id_, question, [&](const CyxwizText* sink) { return api_->ask(api_->self, question, asked.c_str(), sink); }, words);
}

const CyxwizEnvironmentBatch* EnvironmentClient::Create(const text::Question& with, PluginReply& reply, std::string& words) const {
    const std::string asked = text::Writer::Text(with);
    const CyxwizEnvironmentBatch* batch = nullptr;
    int32_t result = CYXWIZ_REFUSED;  // stays so when the call does not come back
    reply = CallPlugin(
        plugin_id_, "create environments",
        [&](const CyxwizText* sink) { return result = api_->create(api_->self, asked.c_str(), &batch, sink); }, words);
    if (reply == PluginReply::Done && !batch) reply = PluginReply::Refused;
    if (reply == PluginReply::Done) return batch;
    // Done, yet not taken (it said more than the Engine reads): the copies it made are given back
    if (result == CYXWIZ_DONE) ReleaseEnvironmentBatch(plugin_id_, batch);
    return nullptr;
}

}  // namespace cyxwiz::plugin
