// tokenizer.json, the file published models carry, to a Vocabulary.

#include "cyxwiz/tokenizer.h"

#include "unicode_text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace cyxwiz {
namespace {

using Json = nlohmann::json;

// What a ByteLevel step with use_regex cuts by; the file format names the rule and does not write it out.
constexpr const char* kByteLevelPattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
constexpr size_t kMostTokens = 16'000'000;

[[noreturn]] void Refuse(const std::string& reason) { throw std::invalid_argument(reason); }

const Json& At(const Json& object, const char* key) {
    static const Json none;
    const auto found = object.is_object() ? object.find(key) : object.end();
    return object.is_object() && found != object.end() ? *found : none;
}

std::string Type(const Json& step) {
    const Json& type = At(step, "type");
    return type.is_string() ? type.get<std::string>() : std::string("(no type)");
}

// The steps of a part that may be null, one step, or a Sequence of them.
std::vector<Json> Steps(const Json& part, const char* list) {
    std::vector<Json> steps;
    if (part.is_null()) return steps;
    if (Type(part) != "Sequence") return {part};
    for (const Json& step : At(part, list))
        for (Json& inner : Steps(step, list)) steps.push_back(std::move(inner));
    return steps;
}

// The tokens are written in 256 printable characters, one for each byte: a byte
// that is printable in Latin-1 is itself, the others follow from U+0100 on.
class ByteAlphabet {
public:
    ByteAlphabet() {
        uint32_t next = 0x100;
        for (uint32_t byte = 0; byte < 256; ++byte) {
            const bool printable = (byte >= 0x21 && byte <= 0x7E) || (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
            bytes_.emplace(printable ? byte : next++, static_cast<char>(byte));
        }
    }
    // A token with any other character stands for its own text.
    std::string Bytes(const std::string& token) const {
        std::string bytes;
        for (size_t at = 0; at < token.size();) {
            const unicode::Scalar scalar = unicode::Read(token, at);
            const auto found = bytes_.find(scalar.code);
            if (found == bytes_.end()) return token;
            bytes.push_back(found->second);
            at += scalar.bytes;
        }
        return bytes;
    }

private:
    std::unordered_map<uint32_t, char> bytes_;
};

std::string Escaped(const std::string& text) {
    std::string pattern;
    for (const char c : text) {
        if (std::string_view("\\|()[]{}.^$?*+").find(c) != std::string_view::npos) pattern.push_back('\\');
        pattern.push_back(c);
    }
    return pattern;
}

void ReadSplits(const Json& part, BPEPatternSettings& settings) {
    const auto steps = Steps(part, "pretokenizers");
    if (steps.empty() || Type(steps.back()) != "ByteLevel")
        Refuse("its pre-tokenizer does not end with ByteLevel; the Engine reads byte-level BPE");
    for (size_t i = 0; i < steps.size(); ++i) {
        const Json& step = steps[i];
        const std::string type = Type(step);
        if (type == "ByteLevel" && i + 1 == steps.size()) {
            if (At(step, "add_prefix_space") == true) Refuse("add_prefix_space, a space put before every text");
            if (At(step, "use_regex") != false) settings.splits.push_back({kByteLevelPattern});
        } else if (type == "Digits") {
            settings.splits.push_back({R"(\p{N})", At(step, "individual_digits") == true ? "isolated" : "contiguous"});
        } else if (type == "Split") {
            BPESplitSetting split;
            const Json& pattern = At(step, "pattern");
            if (At(pattern, "Regex").is_string()) split.pattern = pattern["Regex"].get<std::string>();
            else if (At(pattern, "String").is_string()) split.pattern = Escaped(pattern["String"].get<std::string>());
            else Refuse("a Split without a pattern");
            const std::string behavior = At(step, "behavior").is_string() ? step["behavior"].get<std::string>() : "";
            if (behavior == "Isolated") split.behavior = "isolated";
            else if (behavior == "Removed") split.behavior = "removed";
            else if (behavior == "Contiguous") split.behavior = "contiguous";
            else if (behavior == "MergedWithPrevious") split.behavior = "merged_with_previous";
            else if (behavior == "MergedWithNext") split.behavior = "merged_with_next";
            else Refuse("the split behavior \"" + behavior + "\"");
            split.invert = At(step, "invert") == true;
            settings.splits.push_back(std::move(split));
        } else {
            Refuse("the pre-tokenizer step " + type);
        }
    }
}

// The tokens a TemplateProcessing step puts around one text.
void ReadTemplate(const Json& part, BPEPatternSettings& settings) {
    for (const Json& step : Steps(part, "processors")) {
        const std::string type = Type(step);
        if (type == "ByteLevel") continue;  // offsets only
        if (type != "TemplateProcessing") Refuse("the post-processor " + type);
        int texts = 0;
        for (const Json& item : At(step, "single")) {
            if (item.contains("Sequence")) {
                ++texts;
                continue;
            }
            const Json& id = At(At(item, "SpecialToken"), "id");
            const Json& ids = At(At(At(step, "special_tokens"), id.is_string() ? id.get_ref<const std::string&>().c_str() : ""), "ids");
            if (!ids.is_array()) Refuse("a post-processor template with a token it does not define");
            auto& list = texts ? settings.end_tokens : settings.start_tokens;
            for (const Json& one : ids) list.push_back(one.get<int>());
        }
        if (texts != 1) Refuse("a post-processor template without the text, or with two");
    }
}

}  // namespace

bool ReadPublishedTokenizer(const std::string& tokenizer_json, const std::string& tokenizer_config_json,
                            Vocabulary& vocabulary, std::string& error) {
    const char* file = "tokenizer.json: ";
    try {
        const Json json = Json::parse(tokenizer_json);
        const Json& model = At(json, "model");
        const Json& vocab = At(model, "vocab");
        const Json& merges = At(model, "merges");
        // Older files do not name the kind of a BPE model
        const std::string type = At(model, "type").is_string() ? model["type"].get<std::string>() : merges.is_array() ? "BPE" : "(none)";
        if (type != "BPE" || !vocab.is_object() || !merges.is_array()) Refuse("its model is " + type + "; the Engine reads BPE");
        for (const char* key : {"byte_fallback", "ignore_merges"})
            if (At(model, key) == true) Refuse(std::string("its model sets ") + key);
        for (const char* key : {"continuing_subword_prefix", "end_of_word_suffix"})
            if (const Json& value = At(model, key); value.is_string() && !value.get_ref<const std::string&>().empty())
                Refuse(std::string("its model sets ") + key);
        if (const Json& dropout = At(model, "dropout"); dropout.is_number() && dropout.get<double>() != 0.0)
            Refuse("its model sets dropout, which changes the ids at random");

        BPEPatternSettings settings;
        for (const Json& step : Steps(At(json, "normalizer"), "normalizers")) {
            if (Type(step) != "NFC") Refuse("the normalizer " + Type(step));
            settings.normalizer = "nfc";
        }
        ReadSplits(At(json, "pre_tokenizer"), settings);
        ReadTemplate(At(json, "post_processor"), settings);
        const auto decoders = Steps(At(json, "decoder"), "decoders");
        if (decoders.size() != 1 || Type(decoders.front()) != "ByteLevel") Refuse("its decoder is not ByteLevel");

        // The words, by id
        std::vector<std::string> words;
        std::unordered_map<std::string, int> ids;  // by the spelling in the file
        ids.reserve(vocab.size());
        const auto put = [&words](const Json& value, std::string word) {
            const int64_t id = value.is_number_integer() ? value.get<int64_t>() : -1;
            if (id < 0 || static_cast<size_t>(id) >= kMostTokens) Refuse("the token id " + value.dump());
            if (static_cast<size_t>(id) >= words.size()) words.resize(static_cast<size_t>(id) + 1);
            words[static_cast<size_t>(id)] = std::move(word);
            return static_cast<int>(id);
        };
        const ByteAlphabet alphabet;
        for (const auto& [token, id] : vocab.items()) ids.emplace(token, put(id, alphabet.Bytes(token)));
        std::vector<std::array<int, 3>> triples;
        triples.reserve(merges.size());
        for (const Json& merge : merges) {
            std::string left, right;
            if (merge.is_string()) {
                const std::string& text = merge.get_ref<const std::string&>();
                const size_t space = text.find(' ');
                if (space == std::string::npos) Refuse("the merge " + merge.dump());
                left = text.substr(0, space);
                right = text.substr(space + 1);
            } else if (merge.is_array() && merge.size() == 2) {
                left = merge[0].get<std::string>();
                right = merge[1].get<std::string>();
            } else {
                Refuse("the merge " + merge.dump());
            }
            const auto l = ids.find(left), r = ids.find(right), joined = ids.find(left + right);
            if (l == ids.end() || r == ids.end() || joined == ids.end())
                Refuse("the merge " + merge.dump() + " names a token that is not in the vocabulary");
            triples.push_back({l->second, r->second, joined->second});
        }

        for (const Json& token : At(json, "added_tokens")) {
            const Json& content = At(token, "content");
            if (!content.is_string() || content.get_ref<const std::string&>().empty()) Refuse("an added token without its text");
            const std::string text = content.get<std::string>();
            for (const char* key : {"lstrip", "rstrip", "single_word"})
                if (At(token, key) == true) Refuse("the added token " + text + " sets " + key);
            BPEAddedToken added;
            added.id = put(At(token, "id"), text);
            added.special = At(token, "special") == true;
            added.normalized = At(token, "normalized") == true;
            settings.added_tokens.push_back(added);
            ids.insert_or_assign(text, added.id);
        }
        if (const Json& unk = At(model, "unk_token"); unk.is_string()) {
            const auto found = ids.find(unk.get<std::string>());
            if (found == ids.end()) Refuse("its unknown token " + unk.dump() + " is not in the vocabulary");
            if (At(model, "fuse_unk") == true) Refuse("its model sets fuse_unk");
            settings.unk = found->second;
        }

        if (!tokenizer_config_json.empty()) {
            file = "tokenizer_config.json: ";
            const Json config = Json::parse(tokenizer_config_json);
            const auto special = [&](const char* key) {
                const Json* value = &At(config, key);
                if (value->is_object()) value = &At(*value, "content");
                if (!value->is_string()) return -1;
                const auto found = ids.find(value->get<std::string>());
                if (found == ids.end()) Refuse(std::string(key) + " " + value->dump() + " is not in the vocabulary");
                return found->second;
            };
            settings.pad = special("pad_token");
            settings.bos = special("bos_token");
            settings.eos = special("eos_token");
            file = "tokenizer.json: ";
        }

        std::string reason;
        if (!vocabulary.SetPatternBPE(words, triples, settings, reason)) Refuse(reason);
        return true;
    } catch (const std::exception& reason) {
        error = std::string(file) + reason.what();
        return false;
    }
}

}  // namespace cyxwiz
