#include "published_model_folder.h"

#include "training_generation_preview_settings.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace cyxwiz {
namespace {

using Json = nlohmann::json;

std::optional<std::string> ReadText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::nullopt;
    return std::string{std::istreambuf_iterator<char>(file), {}};
}

// An empty object when the folder has no such file
Json ReadObject(const std::filesystem::path& folder, const char* name) {
    const auto text = ReadText(folder / name);
    if (!text) return Json::object();
    Json value = Json::parse(*text, nullptr, false);
    if (!value.is_object()) throw std::runtime_error(std::string(name) + " is not a JSON object");
    return value;
}

std::string TextAt(const Json& object, const char* key) {
    const auto found = object.find(key);
    return found != object.end() && found->is_string() ? found->get<std::string>() : std::string();
}

// A special token is its text, or an object with it as "content"
std::string TokenText(const Json& tokenizer_config, const char* key) {
    const auto found = tokenizer_config.find(key);
    if (found != tokenizer_config.end() && found->is_object()) return TextAt(*found, "content");
    return TextAt(tokenizer_config, key);
}

std::string ChatTemplate(const std::filesystem::path& folder, const Json& tokenizer_config) {
    if (const auto file = ReadText(folder / "chat_template.jinja")) return *file;
    const auto found = tokenizer_config.find("chat_template");
    if (found == tokenizer_config.end()) return {};
    if (found->is_string()) return found->get<std::string>();
    std::string first;
    if (found->is_array())  // several, by name
        for (const Json& one : *found) {
            if (!one.is_object()) continue;
            if (TextAt(one, "name") == "default") return TextAt(one, "template");
            if (first.empty()) first = TextAt(one, "template");
        }
    return first;
}

// The markers "<|...|>" written in a text
std::set<std::string> Markers(const std::string& text) {
    std::set<std::string> markers;
    for (size_t at = text.find("<|"); at != std::string::npos; at = text.find("<|", at + 2)) {
        const size_t end = text.find("|>", at + 2);
        if (end == std::string::npos) break;
        const std::string marker = text.substr(at, end + 2 - at);
        if (marker.find_first_of(" \t\r\n'\"{}") == std::string::npos) markers.insert(marker);
    }
    return markers;
}

// The Engine's own template with the markers of the model's: all of the
// Engine's, and none it does not write. Role lines have no markers to know them by.
std::optional<GenerationPreviewTemplate> KnownTemplate(const std::string& chat_template, std::set<std::string> others) {
    for (const auto candidate : {GenerationPreviewTemplate::ChatML, GenerationPreviewTemplate::Llama3}) {
        TrainingGenerationPreviewSettings s;
        s.mode = GenerationPreviewMode::Chat;
        s.chat_template = candidate;
        s.system_prompt = "x";
        const auto ours = Markers(RenderGenerationConversation(s, {{"x", "x"}}, "x").text);
        const auto theirs = Markers(chat_template);
        const bool all = std::includes(theirs.begin(), theirs.end(), ours.begin(), ours.end());
        const bool no_more = std::all_of(theirs.begin(), theirs.end(), [&](const std::string& marker) {
            return ours.count(marker) || others.count(marker);
        });
        if (all && no_more) return candidate;
    }
    return std::nullopt;
}

// Reads the text of a chat template, inside a string of it or outside, one character at a time
struct TemplateText {
    const std::string& text;
    size_t at;
    char quote;  // 0: outside a string

    // False where the plain text ends: at the string's end, or at an expression
    bool Next(char& c) {
        if (at >= text.size()) return false;
        c = text[at];
        if (quote ? c == quote : c == '{') return false;
        ++at;
        if (quote && c == '\\' && at < text.size()) {
            c = text[at++];
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            else if (c == 'r') c = '\r';
        }
        return true;
    }
};

// The system prompt the model's template writes itself: plain text between the markers of a system turn
std::string DefaultSystemPrompt(const std::string& chat_template, GenerationPreviewTemplate format) {
    TrainingGenerationPreviewSettings s;
    s.mode = GenerationPreviewMode::Chat;
    s.chat_template = format;
    s.system_prompt = "x";
    const std::string opening = RenderGenerationConversation(s, {}, "x").segments.front().text;
    const std::string closing = GenerationPreviewTemplateStopTexts(s).front();
    const std::string marker = opening.substr(0, opening.find("|>") + 2);
    for (size_t at = chat_template.find(marker); at != std::string::npos; at = chat_template.find(marker, at + 1)) {
        const char before = at > 0 ? chat_template[at - 1] : '\0';
        TemplateText reader{chat_template, at, before == '\'' || before == '"' ? before : '\0'};
        std::string written;
        for (char c; reader.Next(c);) {
            written += c;
            const size_t compared = std::min(written.size(), opening.size());
            if (written.compare(0, compared, opening, 0, compared) != 0) break;  // another role
            if (written.size() >= opening.size() + closing.size() && written.ends_with(closing))
                return written.substr(opening.size(), written.size() - opening.size() - closing.size());
        }
    }
    return {};
}

std::vector<int64_t> EndIds(const Json& generation, const Json& config) {
    std::vector<int64_t> ids;
    const Json& source = generation.contains("eos_token_id") ? generation : config;
    const auto found = source.find("eos_token_id");
    if (found == source.end()) return ids;
    for (const Json& id : found->is_array() ? *found : Json::array({*found}))
        if (id.is_number_integer()) ids.push_back(id.get<int64_t>());
    return ids;
}

// Its text by the tokenizer's list of added tokens; empty: not one of them
std::string AddedToken(const std::filesystem::path& folder, const Json& tokenizer_config, int64_t id) {
    const auto listed = tokenizer_config.find("added_tokens_decoder");
    if (listed != tokenizer_config.end() && listed->is_object())
        if (const auto token = listed->find(std::to_string(id)); token != listed->end() && token->is_object())
            return TextAt(*token, "content");
    const Json tokenizer = ReadObject(folder, "tokenizer.json");
    if (const auto added = tokenizer.find("added_tokens"); added != tokenizer.end() && added->is_array())
        for (const Json& token : *added)
            if (token.is_object() && token.value("id", Json()) == id) return TextAt(token, "content");
    return {};
}

}  // namespace

bool ReadPublishedModelFolder(const std::filesystem::path& folder, std::string& settings_json,
                              std::vector<std::string>& notes, std::string& error) {
    try {
        if (!std::filesystem::is_regular_file(folder / "config.json"))
            throw std::runtime_error("the folder has no config.json");
        Json settings = ReadObject(folder, "config.json");
        Json generation = ReadObject(folder, "generation_config.json");
        const Json tokenizer_config = ReadObject(folder, "tokenizer_config.json");
        std::vector<std::string> said;

        if (const auto samples = generation.find("do_sample");
            samples != generation.end() && samples->is_boolean() && samples->get<bool>()) {
            const Json library = {{"temperature", 1.0}, {"top_k", 50}, {"top_p", 1.0}};
            for (const auto& [key, value] : library.items())
                if (!generation.contains(key) || generation[key].is_null()) generation[key] = value;
        }

        Json import = Json::object();
        if (const auto file = folder / "tokenizer.json"; std::filesystem::is_regular_file(file)) {
            const auto utf8 = file.generic_u8string();
            import["tokenizer"] = std::string(utf8.begin(), utf8.end());
        } else {
            said.push_back("The folder has no tokenizer.json, so the graph's Tokenizer has no vocabulary yet.");
        }

        const std::string end = TokenText(tokenizer_config, "eos_token");
        const std::string chat_template = ChatTemplate(folder, tokenizer_config);
        std::set<std::string> frame;  // tokens a template may write around the whole chat
        for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token"}) frame.insert(TokenText(tokenizer_config, key));
        const auto format = KnownTemplate(chat_template, frame);
        import["chat_format"] = format ? GenerationPreviewTemplateName(*format) : "none";
        TrainingGenerationPreviewSettings chat;
        if (format) {
            chat.mode = GenerationPreviewMode::Chat;
            chat.chat_template = *format;
            import["system_prompt"] = DefaultSystemPrompt(chat_template, *format);
        } else if (!chat_template.empty()) {
            said.push_back("The model's chat format is not one the Engine has, so it continues a text instead of answering "
                           "in a chat. Choose a template in the Data Loader's Generation tab to use one.");
        }

        Json stops = Json::array();
        const auto known = GenerationPreviewTemplateStopTexts(chat);
        for (const int64_t id : EndIds(generation, settings)) {
            const std::string text = AddedToken(folder, tokenizer_config, id);
            if (text.empty()) {
                said.push_back("The model also ends a text with the token " + std::to_string(id) +
                               ", which its tokenizer has no name for.");
                continue;
            }
            if (text != end && std::find(known.begin(), known.end(), text) == known.end()) stops.push_back(text);
        }
        import["stop_texts"] = stops.dump();

        settings["generation"] = std::move(generation);
        settings["import"] = std::move(import);
        settings_json = settings.dump();
        notes = std::move(said);
        return true;
    } catch (const std::exception& reason) {
        error = reason.what();
        return false;
    }
}

}  // namespace cyxwiz
