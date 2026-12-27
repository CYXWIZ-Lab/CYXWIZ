#pragma once

// The Engine's end of plugin/environment_api.h: asks a plugin's environments
// and reads what they answer. Whatever goes wrong inside the plugin comes back
// as words.

#include "environment_api.h"
#include "environment_text.h"
#include "security/safe_execute.h"

#include <cstdint>
#include <memory>
#include <string>

namespace cyxwiz::plugin {

// What a call into a plugin came to
enum class PluginReply {
    Done,
    Refused,     // in the plugin's own words, which may be none; or its answer cannot be read
    NotOffered,  // it has no such part
    Failed,      // it crashed; the words say how
};

// What registering a plugin's environments, or its tasks, came to
struct PluginOffer {
    PluginReply reply = PluginReply::Refused;
    int listed = 0;     // with Done: how many it lists, usable or not
    std::string words;  // Refused, Failed: why
};

// Collects what a plugin says during one call
class PluginWords {
public:
    static constexpr size_t kMost = size_t{64} << 20;

    PluginWords() : sink_{this, &Write} {}
    PluginWords(const PluginWords&) = delete;
    PluginWords& operator=(const PluginWords&) = delete;

    const CyxwizText* Sink() const { return &sink_; }
    bool TooMany() const { return too_many_; }
    std::string text;

private:
    static void Write(void* to, const char* text, uint64_t size) noexcept;
    CyxwizText sink_;
    bool too_many_ = false;
};

// Each byte that is not UTF-8 becomes the replacement character: a reason in
// the PC's code page reaches the screen, the log and Python all the same
void MakeUtf8(std::string& text);

// Runs `call(const CyxwizText*)` in the plugin, crash-isolated. `words`: what
// it said, or how it crashed.
template <class Call>
PluginReply CallPlugin(const std::string& plugin_id, const char* operation, Call&& call, std::string& words) {
    PluginWords said;
    int32_t result = CYXWIZ_REFUSED;
    const auto run = security::SafeExecute(plugin_id, operation, [&] { result = call(said.Sink()); });
    if (!run.success) {
        words = run.error_message;
        return PluginReply::Failed;
    }
    if (said.TooMany()) {
        words = "The plugin " + plugin_id + " says more than 64 MB at once.";
        return PluginReply::Refused;
    }
    words = std::move(said.text);
    if (result != CYXWIZ_DONE) MakeUtf8(words);
    return result == CYXWIZ_DONE ? PluginReply::Done : result == CYXWIZ_UNKNOWN ? PluginReply::NotOffered : PluginReply::Refused;
}

// Reads the answer of a call that is Done
template <class Answer>
PluginReply ReadAnswer(const std::string& plugin_id, PluginReply reply, Answer& answer, std::string& words) {
    if (reply != PluginReply::Done) return reply;
    std::string problem;
    if (text::Reader::Read(words, answer, problem)) return PluginReply::Done;
    words = "The plugin " + plugin_id + " gives an answer that cannot be read: " + problem + ".";
    return PluginReply::Refused;
}

// Gives a plugin's copies back to it, crash-isolated, as every batch is before
// the plugin is closed. A table too short to hold `release` is left alone.
void ReleaseEnvironmentBatch(const std::string& plugin_id, const CyxwizEnvironmentBatch* batch);

// One plugin's environments. A copy of it keeps the plugin's library loaded.
class EnvironmentClient {
public:
    EnvironmentClient() = default;
    // library_lease keeps the plugin's library loaded (null for the Engine's
    // own environments and in tests)
    EnvironmentClient(std::string plugin_id, const CyxwizEnvironmentApi* api, std::shared_ptr<void> library_lease)
        : plugin_id_(std::move(plugin_id)), api_(api), library_lease_(std::move(library_lease)) {}

    const std::string& PluginId() const { return plugin_id_; }
    const std::shared_ptr<void>& Library() const { return library_lease_; }

    // Why this Engine cannot call it; empty when it can. Checked before the
    // first question.
    std::string Problem() const;

    template <class Answer>
    PluginReply Ask(const char* question, const text::Question& with, Answer& answer, std::string& words) const {
        return ReadAnswer(plugin_id_, Say(question, with, words), answer, words);
    }
    // A question whose answer is only that it was done
    PluginReply Say(const char* question, const text::Question& with, std::string& words) const;

    // Copies of an environment; the caller releases them (ReleaseEnvironmentBatch).
    // Null: `words` as above, and copies the plugin made all the same are released.
    const CyxwizEnvironmentBatch* Create(const text::Question& with, PluginReply& reply, std::string& words) const;

private:
    std::string plugin_id_;
    const CyxwizEnvironmentApi* api_ = nullptr;
    std::shared_ptr<void> library_lease_;
};

}  // namespace cyxwiz::plugin
