#include "environment_client.h"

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

std::string EnvironmentClient::Problem() const {
    if (!api_) return "It gives none.";
    if (api_->version != CYXWIZ_ENVIRONMENT_API_VERSION)
        return "They are for version " + std::to_string(api_->version) +
               " of plugin/environment_api.h, and this Engine reads version " +
               std::to_string(CYXWIZ_ENVIRONMENT_API_VERSION) + ".";
    if (api_->size < sizeof(CyxwizEnvironmentApi) || !api_->ask || !api_->create || !api_->extension || !api_->close)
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
    reply = CallPlugin(
        plugin_id_, "create environments",
        [&](const CyxwizText* sink) { return api_->create(api_->self, asked.c_str(), &batch, sink); }, words);
    if (reply == PluginReply::Done && !batch) reply = PluginReply::Refused;
    return reply == PluginReply::Done ? batch : nullptr;
}

}  // namespace cyxwiz::plugin
