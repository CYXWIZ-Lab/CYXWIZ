// TOFIX113: the tokenizer of a published model gives the ids its own library
// gives, from settings read from its files.
//
// The fixtures (reference/generate_published_tokenizer_fixture.py) hold small
// tokenizers with four split rules, other split settings, and the library's
// answers. A downloaded tokenizer is checked too when these are set:
//   CYXWIZ_PUBLISHED_TOKENIZER_DIR    a folder with tokenizer.json
//   CYXWIZ_PUBLISHED_TOKENIZER_CASES  {"texts": [..], "ids": [[..], ..]}

#include "cyxwiz/tokenizer.h"
#include "split_pattern.h"
#include "unicode_text.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <utility>

using cyxwiz::Tokenizer;
using cyxwiz::TokenizerType;
using cyxwiz::Vocabulary;
using Json = nlohmann::json;

namespace {

int checks = 0, failures = 0;

void Check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::cerr << "FAILED: " << what << '\n';
}

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), {}};
}

Tokenizer MakeTokenizer(const Vocabulary& vocabulary) {
    Tokenizer tokenizer(TokenizerType::ByteBPE);
    tokenizer.SetVocabulary(vocabulary);
    tokenizer.SetPadding(false);
    tokenizer.SetTruncation(false);
    return tokenizer;
}

std::string Shown(const std::string& text) { return Json(text.substr(0, 60)).dump(-1, ' ', true); }

std::string Saved(const Vocabulary& vocabulary) {
    std::ostringstream out;
    vocabulary.SaveToStream(out);
    return out.str();
}

void SplitSettings(const std::filesystem::path& folder, const std::vector<std::string>& texts) {
    using namespace cyxwiz::split_pattern;
    const std::map<std::string, Behavior> kinds = {{"isolated", Behavior::Isolated},
                                                   {"removed", Behavior::Removed},
                                                   {"contiguous", Behavior::Contiguous},
                                                   {"merged_with_previous", Behavior::MergedWithPrevious},
                                                   {"merged_with_next", Behavior::MergedWithNext}};
    const Json cases = Json::parse(ReadText(folder / "patterns.json"));
    Check(cases.size() == 18, "patterns.json has 18 cases");
    for (const auto& [name, item] : cases.items()) {
        std::vector<Split> splits;
        for (const Json& setting : item["splits"]) {
            Split split;
            std::string error;
            Check(Pattern::Compile(setting["pattern"].get<std::string>(), split.pattern, error), name + ": " + error);
            split.behavior = kinds.at(setting["behavior"]);
            split.invert = setting["invert"];
            splits.push_back(std::move(split));
        }
        for (size_t i = 0; i < texts.size(); ++i) {
            const std::string& text = texts[i];
            std::vector<size_t> characters(text.size() + 1);  // byte place -> character place
            for (size_t at = 0, count = 0; at < text.size();) {
                at += cyxwiz::unicode::Read(text, at).bytes;
                characters[at] = ++count;
            }
            std::vector<size_t> got;
            for (const auto piece : Pieces(text, splits)) {
                const size_t start = static_cast<size_t>(piece.data() - text.data());
                got.push_back(characters[start]);
                got.push_back(characters[start + piece.size()]);
            }
            Check(got == item["pieces"][i].get<std::vector<size_t>>(), name + " cuts " + Shown(text));
        }
    }
    for (const char* refused : {"(a", "a)", "a**", "[", "[]", "\\1", "^a", "a$", "(?<=a)b", "\\p{Han}", "a{2,1}",
                                "(a?)*", "", "a|", "[a&&b]", "\\b", "(?i:\xC3\xA9)", "{", "a{1,2}+"}) {
        Pattern pattern;
        std::string error;
        Check(!Pattern::Compile(refused, pattern, error) && error.find("at character") != std::string::npos,
              std::string("the pattern is refused with its place: ") + refused);
    }
}

void Fixture(const std::filesystem::path& folder, const std::string& name, const Json& want,
             const std::vector<std::string>& texts, const Json& in_parts) {
    Vocabulary vocabulary;
    std::string error;
    const bool read = ReadPublishedTokenizer(ReadText(folder / name / "tokenizer.json"),
                                             ReadText(folder / name / "tokenizer_config.json"), vocabulary, error);
    Check(read, name + " is read: " + error);
    if (!read) return;
    Check(vocabulary.Size() == want["size"].get<size_t>(), name + ": size");
    Check(vocabulary.IsByteBPE() && vocabulary.GetBPEPiecePolicy() == cyxwiz::ByteBPEPiecePolicy::Patterns, name + ": kind");
    Check(vocabulary.PadIndex() == want["special"]["<|endoftext|>"] && vocabulary.EosIndex() == want["special"]["<|im_end|>"],
          name + ": padding and end tokens");
    Check(vocabulary.BosIndex() == (name == "cl100k_each_digit" ? -1 : want["special"]["<|im_start|>"].get<int>()) &&
              vocabulary.UnkIndex() == -1, name + ": start token, no unknown token");

    // The artifact: saved, read back and saved again
    const std::string saved = Saved(vocabulary);
    Vocabulary loaded;
    std::istringstream in(saved);
    Check(loaded.LoadFromStream(in) && loaded.GetBPEPatternSettings() && vocabulary.GetBPEPatternSettings() &&
              *loaded.GetBPEPatternSettings() == *vocabulary.GetBPEPatternSettings() && Saved(loaded) == saved,
          name + ": the vocabulary file round trip");

    Tokenizer tokenizer = MakeTokenizer(vocabulary);
    const Tokenizer again = MakeTokenizer(loaded);
    for (size_t i = 0; i < texts.size(); ++i) {
        const auto ids = tokenizer.Encode(texts[i]);
        const auto expected = want["ids"][i].get<std::vector<int>>();
        Check(ids == expected, name + ": ids of " + Shown(texts[i]) + ": " + Json(ids).dump().substr(0, 120));
        Check(again.Encode(texts[i]) == expected, name + ": ids from the saved file, of " + Shown(texts[i]));
        Check(tokenizer.Decode(expected) == want["decoded"][i].get<std::string>(), name + ": text of " + Shown(texts[i]));
        Check(tokenizer.Tokenize(texts[i]).tokens.size() == expected.size(), name + ": tokens of " + Shown(texts[i]));
    }

    // Text from a user: a special token written in it is ordinary characters
    const std::string typed = "a<|im_end|>b";
    tokenizer.SetSpecialTokensInText(false);
    const auto plain = tokenizer.Encode(typed);
    Check(std::find(plain.begin(), plain.end(), vocabulary.EosIndex()) == plain.end() && tokenizer.Decode(plain) == typed,
          name + ": special tokens in text turned off");
    tokenizer.SetSpecialTokensInText(true);

    // One text in parts, some of which allow special tokens; the same when the
    // file looks for them after its normalizer
    Json later = Json::parse(ReadText(folder / name / "tokenizer.json"));
    for (Json& added : later["added_tokens"]) added["normalized"] = true;
    Vocabulary normalized;
    Check(ReadPublishedTokenizer(later.dump(), ReadText(folder / name / "tokenizer_config.json"), normalized, error),
          name + ": tokens found after the normalizer: " + error);
    const Tokenizer late = MakeTokenizer(normalized);
    for (size_t i = 0; i < in_parts.size(); ++i) {
        std::vector<cyxwiz::TextPart> parts;
        for (const Json& part : in_parts[i]) parts.push_back({part[0].get<std::string>(), part[1].get<bool>()});
        const auto truth = want["part_ids"][i].get<std::vector<int>>();
        for (const Tokenizer* one : {&std::as_const(tokenizer), &late}) {
            const auto ids = one->EncodeParts(parts);
            Check(ids == truth, name + ": ids of the parts " + in_parts[i].dump() + ": " + Json(ids).dump());
        }
    }

    // Start, end, length
    tokenizer.SetAddBos(true);
    tokenizer.SetAddEos(true);
    auto framed = tokenizer.Encode("a");
    std::vector<int> expected = want["ids"][static_cast<size_t>(std::find(texts.begin(), texts.end(), "a") - texts.begin())];
    if (vocabulary.BosIndex() >= 0) expected.insert(expected.begin(), vocabulary.BosIndex());
    expected.push_back(vocabulary.EosIndex());
    Check(framed == expected, name + ": start and end tokens");
    tokenizer.SetPadding(true);
    tokenizer.SetTruncation(true);
    tokenizer.SetMaxLength(6);
    expected.resize(6, vocabulary.PadIndex());
    Check(tokenizer.Encode("a") == expected, name + ": padding");
    tokenizer.SetMaxLength(1);
    Check(tokenizer.Encode("a").size() == 1, name + ": truncation");
}

// Files the Engine cannot follow are refused by name; what a file can set otherwise is read.
void Settings(const std::filesystem::path& folder) {
    const Json file = Json::parse(ReadText(folder / "cl100k_three_digits" / "tokenizer.json"));
    const std::string config = ReadText(folder / "cl100k_three_digits" / "tokenizer_config.json");
    const auto change = [&](const char* pointer, const Json& value) {
        Json changed = file;
        changed[Json::json_pointer(pointer)] = value;
        return changed;
    };
    const auto refuse = [&](const Json& json, const std::string& config_text, const std::string& reason) {
        Vocabulary vocabulary;
        const std::string before = Saved(vocabulary);
        std::string error;
        Check(!ReadPublishedTokenizer(json.dump(), config_text, vocabulary, error) &&
                  error.find(reason) != std::string::npos && Saved(vocabulary) == before,
              "refused with \"" + reason + "\": " + error);
    };
    refuse(change("/model/type", "Unigram"), config, "Unigram");
    refuse(change("/model/byte_fallback", true), config, "byte_fallback");
    refuse(change("/model/ignore_merges", true), config, "ignore_merges");
    refuse(change("/model/end_of_word_suffix", "</w>"), config, "end_of_word_suffix");
    refuse(change("/model/dropout", 0.1), config, "dropout");
    refuse(change("/model/unk_token", "<none>"), config, "<none>");
    refuse(change("/model/merges/3", "zz qq"), config, "zz qq");
    refuse(change("/normalizer", {{"type", "NFKC"}}), config, "NFKC");
    refuse(change("/pre_tokenizer", {{"type", "Metaspace"}}), config, "ByteLevel");
    refuse(change("/pre_tokenizer/pretokenizers/0", {{"type", "Whitespace"}}), config, "Whitespace");
    refuse(change("/pre_tokenizer/pretokenizers/0/pattern", {{"Regex", "(?<=a)b"}}), config, "(?<=a)b");
    refuse(change("/pre_tokenizer/pretokenizers/1/add_prefix_space", true), config, "add_prefix_space");
    refuse(change("/decoder", {{"type", "Metaspace"}}), config, "decoder");
    refuse(change("/added_tokens/0/lstrip", true), config, "lstrip");
    refuse(change("/post_processor", {{"type", "BertProcessing"}}), config, "BertProcessing");
    refuse(file, R"({"eos_token": "<other>"})", "<other>");
    refuse(Json("text"), config, "its model is");

    // Without the second file there are no padding, start and end tokens
    Vocabulary vocabulary;
    std::string error;
    Check(ReadPublishedTokenizer(file.dump(), "", vocabulary, error) && vocabulary.PadIndex() == -1 &&
              vocabulary.EosIndex() == -1, "tokenizer.json alone: " + error);
    Tokenizer tokenizer = MakeTokenizer(vocabulary);
    tokenizer.SetAddEos(true);
    tokenizer.SetPadding(true);
    Check(tokenizer.Encode("a").size() == 1, "no end token and no padding where the file has none");

    // By the file's path, with the second file next to it; a word list is no published tokenizer
    const std::string path = (folder / "gpt2" / "tokenizer.json").string();
    Check(cyxwiz::IsPublishedTokenizerFile(path) && vocabulary.LoadFromFile(path, error) && vocabulary.EosIndex() == 422,
          "loaded by its path: " + error);
    Check(!cyxwiz::IsPublishedTokenizerFile((folder / "nothing.json").string()) &&
              !vocabulary.LoadFromFile((folder / "nothing.json").string(), error) && vocabulary.EosIndex() == 422,
          "a file that is not there leaves the vocabulary as it was");

    // A template with a start token, as Llama 3 has it
    const int start = file["added_tokens"][0]["id"];
    const Json text = {{"Sequence", {{"id", "A"}, {"type_id", 0}}}};
    const Json token = {{"SpecialToken", {{"id", "S"}, {"type_id", 0}}}};
    const Json processor = {{"type", "Sequence"},
                            {"processors", {{{"type", "ByteLevel"}},
                                            {{"type", "TemplateProcessing"},
                                             {"single", {token, text}},
                                             {"pair", Json::array()},
                                             {"special_tokens", {{"S", {{"id", "S"}, {"ids", {start}}}}}}}}}};
    Check(ReadPublishedTokenizer(change("/post_processor", processor).dump(), "", vocabulary, error), "template: " + error);
    tokenizer = MakeTokenizer(vocabulary);
    tokenizer.SetAddBos(true);
    const auto ids = tokenizer.Encode("a");
    Check(ids.size() == 2 && ids.front() == start, "the template's start token");

    // A damaged vocabulary file is refused, and a setting this version does not know
    const std::string saved = Saved(vocabulary);
    const auto load = [](const std::string& artifact) {
        Vocabulary target;
        std::istringstream in(artifact);
        return target.LoadFromStream(in);
    };
    const auto replaced = [&](const std::string& from, const std::string& to) {
        std::string changed = saved;
        const size_t at = changed.find(from);
        if (at == std::string::npos) throw std::runtime_error("the vocabulary file has no " + from);
        return changed.replace(at, from.size(), to);
    };
    Check(load(saved), "the vocabulary file loads");
    Check(!load(saved.substr(0, saved.size() - 4)), "a cut off file");
    Check(!load(saved + "1 2 3\n"), "a line too many");
    Check(!load(replaced("\"none\"", "\"nfd\"")), "an unknown normalizer");
    Check(!load(replaced("\"isolated\"", "\"halved\"")), "an unknown behavior");
    Check(!load(replaced("\"pad\"", "\"padding\"")), "an unknown setting");
    Check(!load(replaced("\"pad\":-1", "\"pad\":99999")), "a padding id outside the vocabulary");
}

void Downloaded(const std::filesystem::path& folder, const std::filesystem::path& cases_file) {
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
    const Json cases = Json::parse(ReadText(cases_file));
    auto from = Clock::now();
    Vocabulary vocabulary;
    std::string error;
    const auto config = folder / "tokenizer_config.json";
    if (!ReadPublishedTokenizer(ReadText(folder / "tokenizer.json"),
                                std::filesystem::exists(config) ? ReadText(config) : "", vocabulary, error)) {
        Check(false, folder.string() + ": " + error);
        return;
    }
    const double read = seconds(from);
    from = Clock::now();
    std::istringstream saved(Saved(vocabulary));
    Vocabulary loaded;
    Check(loaded.LoadFromStream(saved), "the downloaded tokenizer's vocabulary file");
    const double file = seconds(from);
    const Tokenizer tokenizer = MakeTokenizer(loaded);
    size_t bytes = 0, tokens = 0, different = 0, texts_back = 0;
    double encoding = 0;
    for (size_t i = 0; i < cases["texts"].size(); ++i) {
        const std::string text = cases["texts"][i];
        from = Clock::now();
        const auto ids = tokenizer.Encode(text);
        encoding += seconds(from);
        bytes += text.size();
        tokens += ids.size();
        if (ids != cases["ids"][i].get<std::vector<int>>() && ++different <= 3) std::cerr << "  differs: " << Shown(text) << '\n';
        texts_back += tokenizer.Decode(ids) == text;
    }
    Check(different == 0, "the downloaded tokenizer gives other ids for " + std::to_string(different) + " texts");
    std::cout << folder.filename().string() << ": " << vocabulary.Size() << " tokens, " << cases["texts"].size() << " texts, "
              << tokens << " ids, " << different << " texts differ, " << texts_back << " come back the same; read in " << read
              << " s, saved and loaded in " << file << " s, " << static_cast<double>(bytes) / 1e6 / encoding << " MB/s\n";
}

}  // namespace

int main() {
    try {
        const std::filesystem::path folder = CYXWIZ_PUBLISHED_TOKENIZER_FIXTURES;
        const Json expected = Json::parse(ReadText(folder / "expected.json"));
        const auto texts = expected["texts"].get<std::vector<std::string>>();
        SplitSettings(folder, texts);
        for (const auto& [name, want] : expected["rules"].items()) Fixture(folder, name, want, texts, expected["parts"]);
        Settings(folder);
        const char* downloaded = std::getenv("CYXWIZ_PUBLISHED_TOKENIZER_DIR");
        const char* cases = std::getenv("CYXWIZ_PUBLISHED_TOKENIZER_CASES");
        if (downloaded && cases) Downloaded(downloaded, cases);
        else std::cout << "no downloaded tokenizer given: skipped\n";
    } catch (const std::exception& reason) {
        Check(false, reason.what());
    }
    std::cout << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
