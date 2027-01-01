// A published model's folder to a chat with it: its own chat format, system
// prompt, end tokens and penalties reach the graph, a .cyxmodel keeps them, and
// the prompts and greedy replies are those of its own library (TOFIX283 283.5).
// Fixture: tests/computation_truth/reference/generate_published_lm_fixture.py.
#include "oracle/oracle_test.h"

#include "core/formats/cyxmodel_archive.h"
#include "core/graph_document.h"
#include "core/language_model_chat.h"
#include "core/language_model_loader.h"
#include "core/model_importer.h"
#include "core/model_layout.h"
#include "core/published_model_folder.h"
#include "core/published_model_import.h"

#include <cyxwiz/tokenizer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using Settings = cyxwiz::TrainingGenerationPreviewSettings;

int checks = 0, failures = 0;

bool Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAILED: " << what << "\n";
    }
    return ok;
}

Json ReadJson(const fs::path& path) {
    std::ifstream in(path);
    return in ? Json::parse(in) : Json();
}

void Write(const fs::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary) << text;
}

std::string Ascii(std::string text) {
    std::erase_if(text, [](unsigned char c) { return c > 127; });
    return text;
}

struct TemporaryFolder {
    fs::path path = fs::temp_directory_path() /
                    ("published_lm_chat_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryFolder() { fs::create_directories(path); }
    ~TemporaryFolder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// The graph a layout makes of the folder, and one of its nodes' settings
bool GraphOf(const fs::path& folder, std::string& graph, std::vector<std::string>& notes, std::string& error) {
    std::string settings;
    if (!cyxwiz::ReadPublishedModelFolder(folder, settings, notes, error)) return false;
    const auto layouts = cyxwiz::model_layout::All();
    const auto* layout = cyxwiz::model_layout::ForModel(*layouts, settings);
    if (!layout) error = "no layout reads this model_type";
    return layout && cyxwiz::model_layout::BuildGraph(*layout, settings, graph, error);
}

std::map<std::string, std::string> NodeSettings(const std::string& graph_json, gui::NodeType type) {
    cyxwiz::GraphDocument graph;
    std::string error;
    if (cyxwiz::ParseGraphDocument(graph_json, graph, error))
        for (const auto& node : graph.nodes)
            if (node.type == type) return node.parameters;
    return {};
}

Settings ChatSettingsOf(const std::string& graph) {
    return cyxwiz::ParseGenerationSettings(NodeSettings(graph, gui::NodeType::DataLoader));
}

// The tokenizer of the graph's Text Tokenizer, as a package stores it
bool TokenizerOf(const std::string& graph, std::string& config, std::string& vocabulary_text) {
    const auto tokens = NodeSettings(graph, gui::NodeType::TextTokenizer);
    cyxwiz::Vocabulary vocabulary;
    std::ostringstream artifact;
    if (!Check(vocabulary.LoadFromFile(tokens.at("vocab_file")) && vocabulary.SaveToStream(artifact), "its tokenizer is read"))
        return false;
    vocabulary_text = artifact.str();
    config = Json{{"version", "1.0"}, {"effective", {{"tokenizer_type", tokens.at("tokenizer_type")}, {"lowercase", "false"},
                                                     {"max_length", std::stoi(tokens.at("max_length"))},
                                                     {"vocab_file_packaged", "tokenizer/vocab.txt"}}}}.dump();
    return true;
}

// The folder as a .cyxmodel, opened the way the LM Generation panel opens one
bool OpenAsPackage(const fs::path& folder, const fs::path& package, size_t context, cyxwiz::LoadedLanguageModel& loaded) {
    const auto model = cyxwiz::LookAtPublishedModel(folder / "model.safetensors");
    if (!Check(model.found && model.problem.empty() && model.notes.empty(),
               "the folder can be imported: " + model.problem + " " + model.remedy))
        return false;
    try {
        for (const auto& [name, value] : cyxwiz::ImportPublishedModel(model, {context, package}))
            std::cout << "  " << name << ": " << value << "\n";
        cyxwiz::LanguageModelLoadRequest request;
        request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
        request.package_path = package.string();
        loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    } catch (const std::exception& reason) {
        return Check(false, std::string("the .cyxmodel is written and opens: ") + reason.what());
    }
    return Check(loaded.settings_from_graph && loaded.warnings.empty(), "with its graph's generation settings");
}

// chat.json: chats with the library's text, ids and, for a folder with weights, its greedy reply
void CheckChats(const fs::path& folder, const fs::path& chat_file, const std::string& name) {
    const Json truth = ReadJson(chat_file);
    const TemporaryFolder temporary;
    std::string graph;
    cyxwiz::LoadedLanguageModel loaded;
    if (!Check(truth.is_object(), name + ": its chats are there")) return;
    if (fs::exists(folder / "model.safetensors")) {
        std::vector<std::string> notes;
        std::string error;
        if (!Check(GraphOf(folder, graph, notes, error), name + ": the folder's graph is made: " + error) ||
            !OpenAsPackage(folder, temporary.path / "model.cyxmodel", 0, loaded))
            return;
        Settings saved = ChatSettingsOf(graph);
        saved.context = loaded.settings.context;
        saved.enabled = true;  // the panel's own: whether training makes samples stays in the graph
        const auto had = cyxwiz::SerializeTrainingGenerationPreview(saved), has = cyxwiz::SerializeTrainingGenerationPreview(loaded.settings);
        for (const auto& [key, value] : had)
            Check(has.count(key) && has.at(key) == value,
                  name + ": the .cyxmodel keeps " + key + " " + value + ": " + (has.count(key) ? has.at(key) : "none"));
        Check(has.size() == had.size() && had.size() > 10, name + ": the .cyxmodel keeps every generation setting");
    } else {
        std::vector<std::string> notes;
        std::string error, config, vocabulary;
        if (!Check(GraphOf(folder, graph, notes, error) && notes.empty(), name + ": the folder's graph is made: " + error) ||
            !TokenizerOf(graph, config, vocabulary))
            return;
        loaded.tokenizer = cyxwiz::GenerationTokenizer::Load(config, vocabulary, "", error);
        if (!Check(loaded.tokenizer != nullptr, name + ": its tokenizer loads: " + error)) return;
        loaded.settings = ChatSettingsOf(graph);
        loaded.settings.context = 4096;
    }
    const auto& tokenizer = *loaded.tokenizer;
    Check(tokenizer.VocabularySize() == truth["tokens"].get<size_t>(), name + ": the tokenizer's size");
    std::cout << name << ": " << cyxwiz::GenerationPreviewTemplateLabel(loaded.settings.chat_template) << ", \""
              << loaded.settings.system_prompt << "\", " << cyxwiz::GenerationPreviewDecodingLabel(loaded.settings.decoding)
              << ", temperature " << loaded.settings.temperature << ", top-k " << loaded.settings.top_k << ", top-p "
              << loaded.settings.top_p << ", repetition " << loaded.settings.repetition_penalty << ", also stops at "
              << Json(loaded.settings.stop_texts).dump() << "\n";

    const auto encode = [&](const cyxwiz::RenderedPreviewPrompt& prompt) { return tokenizer.Encode(prompt); };
    const auto context = static_cast<size_t>(loaded.settings.context);
    for (const Json& item : truth["items"]) {
        Settings settings = loaded.settings;
        settings.max_new_tokens = truth["new_tokens"].get<int>();
        settings.decoding = cyxwiz::GenerationPreviewDecoding::Greedy;
        std::vector<cyxwiz::GenerationConversationTurn> history;
        std::string message;
        for (const Json& turn : item["messages"]) {
            const std::string text = turn["content"], role = turn["role"];
            if (role == "system") settings.system_prompt = text;
            else if (role == "user") message = text;
            else history.push_back({message, text});
        }
        const auto prompt = cyxwiz::BuildLanguageModelPrompt(settings, history, true, message, encode, context);
        const std::string which = name + ", \"" + message.substr(0, 24) + "\": ";
        Check(prompt.error.empty() && prompt.rendered.text == item["text"].get<std::string>(),
              which + "the prompt's text: " + prompt.error + prompt.rendered.text);
        if (!Check(prompt.ids == item["ids"].get<std::vector<int64_t>>(), which + "the prompt's ids: " + Json(prompt.ids).dump()))
            continue;
        if (!loaded.model) continue;
        const auto reply = cyxwiz::GenerateLanguageModelReply(*loaded.model, tokenizer, settings, message, prompt, {}, {}, {});
        Check(reply.new_token_ids == item["reply_ids"].get<std::vector<int64_t>>(),
              which + "the reply's ids: " + Json(reply.new_token_ids).dump());
        // The library writes U+FFFD for bytes that are no whole character; the Engine keeps the bytes.
        const std::string want = item["reply"];
        const bool whole = want.find("\xEF\xBF\xBD") == std::string::npos;
        Check(whole ? reply.text == want : Ascii(reply.text) == Ascii(want), which + "the reply: " + reply.text);
        std::cout << name << ": " << prompt.ids.size() << " prompt tokens, " << reply.new_token_ids.size()
                  << " reply tokens: " << cyxwiz::LanguageModelReplyStopLabel(reply) << "\n";
    }

    // A message with the end marker written in it stays a message
    const int64_t end = tokenizer.EosId();
    const auto ends = [&](const std::string& message) {
        const auto ids = cyxwiz::BuildLanguageModelPrompt(loaded.settings, {}, true, message, encode, context).ids;
        return std::count(ids.begin(), ids.end(), end);
    };
    Check(ends("what does <|im_end|> do?") == ends("what does it do?") && ends("x") > 0, name + ": <|im_end|> in a message is text");
}

void CheckSettings(const fs::path& fixture) {
    std::string graph, error;
    std::vector<std::string> notes;
    if (!Check(GraphOf(fixture, graph, notes, error), "the fixture's graph: " + error)) return;
    const Settings s = ChatSettingsOf(graph);
    Check(s.mode == cyxwiz::GenerationPreviewMode::Chat && s.chat_template == cyxwiz::GenerationPreviewTemplate::ChatML,
          "its chat format");
    Check(s.system_prompt == "You are the graph's \"small\" model.", "its own system prompt: " + s.system_prompt);
    Check(s.stop_texts == std::vector<std::string>{"<|endoftext|>"}, "its second end token stops too");
    Check(s.decoding == cyxwiz::GenerationPreviewDecoding::Greedy && s.repetition_penalty == 1.3f && !s.enabled,
          "greedy, its repetition penalty, no samples while training");

    // The same folder with other files
    const TemporaryFolder folder;
    const auto with = [&](const char* file, const std::string& text) {
        for (const char* name : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"})
            fs::copy_file(fixture / name, folder.path / name, fs::copy_options::overwrite_existing);
        fs::remove(folder.path / "chat_template.jinja");
        if (file) Write(folder.path / file, text);
        notes.clear();
        error.clear();
        graph.clear();
        return GraphOf(folder.path, graph, notes, error) ? ChatSettingsOf(graph) : Settings{};
    };
    auto other = with("generation_config.json", R"({"do_sample": true, "temperature": 0.7, "top_p": 0.8, "eos_token_id": 2})");
    Check(other.decoding == cyxwiz::GenerationPreviewDecoding::Sampling && other.temperature == 0.7f && other.top_p == 0.8f &&
              other.top_k == 50 && other.repetition_penalty == 1.0f && other.stop_texts.empty(),
          "a model that samples: its values, and its library's for the one it leaves out: " + error);
    other = with("generation_config.json", R"({"eos_token_id": [2, 77]})");
    Check(notes.size() == 1 && notes[0].find("token 77") != std::string::npos, "an end token without a name is noted");

    const std::string qwen = "{%- if messages[0]['role'] == 'system' %}\n    {{- '<|im_start|>system\\n' + messages[0]['content'] + "
                             "'<|im_end|>\\n' }}\n{%- else %}\n    {{- '<|im_start|>system\\nYou help.\\nAlways.<|im_end|>\\n' }}\n{%- endif %}";
    other = with("chat_template.jinja", qwen);
    Check(other.system_prompt == "You help.\nAlways.", "the template file comes first; a prompt after one from the chat: " + other.system_prompt);
    other = with("chat_template.jinja", "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}");
    Check(other.mode == cyxwiz::GenerationPreviewMode::Chat && other.system_prompt.empty() && notes.empty(), "a template without a system prompt");
    other = with("chat_template.jinja", "{{ bos_token }}<|start_header_id|>system<|end_header_id|>\n\nBe kind.<|eot_id|>{% for m in messages %}..{% endfor %}");
    Check(other.chat_template == cyxwiz::GenerationPreviewTemplate::Llama3 && other.system_prompt == "Be kind.", "the Llama 3 format: " + other.system_prompt);
    for (const char* unknown : {"<|im_start|>{{ role }}<|im_sep|>{{ content }}<|im_end|>", "[INST] {{ content }} [/INST]"}) {
        other = with("chat_template.jinja", unknown);
        Check(other.mode == cyxwiz::GenerationPreviewMode::Continuation && notes.size() == 1 && error.empty(),
              std::string("another format is continued and noted: ") + unknown);
    }
    Json several = ReadJson(fixture / "tokenizer_config.json");
    several["chat_template"] = {{{"name", "tool_use"}, {"template", "x"}}, {{"name", "default"}, {"template", qwen}}};
    several["eos_token"] = {{"content", "<|im_end|>"}, {"special", true}};
    other = with("tokenizer_config.json", several.dump());
    Check(other.system_prompt == "You help.\nAlways." && other.stop_texts.size() == 1, "several templates: the default one");
    with("generation_config.json", "{");
    Check(graph.empty() && error.find("generation_config.json") != std::string::npos, "a broken file is refused by name: " + error);
    fs::remove(folder.path / "config.json");
    Check(!GraphOf(folder.path, graph, notes, error) && error.find("no config.json") != std::string::npos, "a folder without config.json");
}

// What the Open Model File window asks and starts
void CheckImport(const fs::path& fixture) {
    const auto fact = [](const cyxwiz::ModelFacts& facts, const std::string& name) {
        for (const auto& [key, value] : facts)
            if (key == name) return value;
        return std::string("none");
    };
    const TemporaryFolder folder;
    const auto fresh = [&](const std::string& weights = "model.safetensors") {
        for (const auto& entry : fs::directory_iterator(folder.path)) fs::remove_all(entry.path());
        for (const char* name : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"})
            fs::copy_file(fixture / name, folder.path / name);
        fs::copy_file(fixture / "model.safetensors", folder.path / weights);
        return folder.path / weights;
    };
    const auto change = [&](const char* key, const Json& value) {
        Json config = ReadJson(folder.path / "config.json");
        config[key] = value;
        Write(folder.path / "config.json", config.dump());
    };
    const auto refused = [&](const cyxwiz::PublishedModel& model, const std::string& reason) {
        const fs::path package = folder.path / "refused.cyxmodel";
        bool threw = false;
        try {
            cyxwiz::ImportPublishedModel(model, {0, package});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Check(model.found && (model.problem + model.remedy).find(reason) != std::string::npos && threw && !fs::exists(package),
              "refused with \"" + reason + "\", nothing written: " + model.problem + " " + model.remedy);
    };

    auto weights = fresh();
    const auto model = cyxwiz::LookAtPublishedModel(weights);
    Check(model.problem.empty() && model.tensors == 20 && model.longest_context == 256 && model.parameters == 11'088 &&
              model.cache_bytes_per_token == 2 * 2 * 4 * 2 * 4,
          "the small model's numbers: " + std::to_string(model.tensors) + ", " + std::to_string(model.longest_context) + ", " +
              std::to_string(model.parameters) + ", " + std::to_string(model.cache_bytes_per_token));
    // What a chat and a training run take, against the device it would run on
    Check(model.device.bytes > 0 && model.train_bytes >= 16 * model.parameters,
          "the device's memory and the least training takes: " + std::to_string(model.device.bytes) + ", " +
              std::to_string(model.train_bytes));
    {
        cyxwiz::PublishedModel large;
        large.parameters = uint64_t{1} << 29;            // 2 GB in Float32
        large.cache_bytes_per_token = uint64_t{1} << 18;  // 256 MB at 1,024 tokens, 8 GB at 32,768
        large.train_bytes = uint64_t{8} << 30;
        large.device = {"a card", uint64_t{4} << 30};
        const auto lines = cyxwiz::MemoryLines(large, 1024);
        Check(lines.size() == 2 && lines[0].what == "Chat" && lines[0].fits &&
                  lines[0].text == "about 2.25 GB of this device's 4.00 GB. Fits.", "a chat that fits: " + lines[0].text);
        Check(lines[1].what == "Train" && !lines[1].fits &&
                  lines[1].text == "at least 8.00 GB, more than this device has. Freeze layers or use a larger device.",
              "a training run that does not: " + lines[1].text);
        large.train_bytes = uint64_t{2} << 30;
        Check(cyxwiz::MemoryLines(large, 1024)[1].text == "at least 2.00 GB of this device's 4.00 GB. The batch comes on top.",
              "training that may fit promises nothing: " + cyxwiz::MemoryLines(large, 1024)[1].text);
        large.train_bytes = uint64_t{8} << 30;
        const auto longer = cyxwiz::MemoryLines(large, 32768);
        Check(!longer[0].fits && longer[0].text.find("about 10.00 GB, more than this device has. Choose a shorter context") == 0,
              "the chat follows the context: " + longer[0].text);
        large.device = {};
        const auto unknown = cyxwiz::MemoryLines(large, 1024);
        Check(unknown[0].fits && unknown[0].text == "about 2.25 GB." && unknown[1].text == "at least 8.00 GB.",
              "a device that does not say: " + unknown[0].text);
    }
    Check(fact(model.facts, "Family") == "llama" && fact(model.facts, "Blocks") == "2, 16 wide, 4 heads (2 key/value)" &&
              fact(model.facts, "Vocabulary") == "448 tokens" && fact(model.facts, "Chat format") == "ChatML, with its own system prompt",
          "its facts: " + fact(model.facts, "Blocks") + "; " + fact(model.facts, "Chat format"));
    Check(cyxwiz::ContextChoices(8192) == std::vector<size_t>({1024, 2048, 4096, 8192}) &&
              cyxwiz::ContextChoices(3000) == std::vector<size_t>({1024, 2048, 3000}) &&
              cyxwiz::ContextChoices(256) == std::vector<size_t>({256}),
          "the contexts to choose from");

    // A shorter context, and a package that opens without the folder it came from
    const TemporaryFolder elsewhere;
    cyxwiz::LoadedLanguageModel loaded;
    std::vector<size_t> steps;
    const fs::path package = elsewhere.path / "new" / "small.cyxmodel";
    const auto facts = cyxwiz::ImportPublishedModel(model, {64, package}, {},
        [&](size_t step) { steps.push_back(step); });
    Check(steps == std::vector<size_t>({0, 1, 2, 3, 4}) && cyxwiz::ImportSteps(model).size() == 5, "it says each step");
    Check(fact(facts, "Tokenizer") == "420 tokens, 3 special" && fact(facts, "Context") == "64 tokens" &&
              fact(facts, "Weights") == "20 of 20 tensors used",
          "the package's facts: " + fact(facts, "Tokenizer") + "; " + fact(facts, "Context") + "; " + fact(facts, "Weights"));
    Check(fact(facts, "Text runtime") == "can run this model", "whether the text runtime can run it: " + fact(facts, "Text runtime"));
    std::string graph;
    cyxwiz::ModelImporter().ProbeFile(package.string(), &graph);
    Check(NodeSettings(graph, gui::NodeType::DataLoader)["initialize_from_weights_file"].find("model.safetensors") != std::string::npos,
          "its graph trains from the published weights");
    // The package says what it needs of the version that opens it: the norm these models use is a choice of a node
    // that older versions have, so only the choice tells them apart
    const auto needs = nlohmann::json::parse(cyxwiz::formats::CyxModelArchive::Read(package).at("manifest.json")).value("needs", nlohmann::json());
    const auto needs_one = [&](const auto& wanted) { return needs.is_array() && std::any_of(needs.begin(), needs.end(), wanted); };
    Check(needs_one([](const nlohmann::json& need) {
              return need.value("node", -1) == static_cast<int>(gui::NodeType::LayerNorm) && need.value("setting", "") == "norm_type" &&
                     need.value("value", "") == "rms_norm" && need.value("name", "") == "LayerNorm: Normalization = RMS norm";
          }) && needs_one([](const nlohmann::json& need) { return need.contains("weights"); }),
          "the package lists the norm it needs, and its weights' type: " + needs.dump());
    for (const auto& entry : fs::directory_iterator(folder.path)) fs::remove_all(entry.path());
    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = package.string();
    try {
        loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    } catch (const std::exception& reason) {
        std::cerr << reason.what() << "\n";
    }
    Check(loaded.model != nullptr && loaded.settings.context == 64, "it opens without the published folder, with the chosen context");

    // Cancelled: nothing written
    weights = fresh();
    bool cancelled = false;
    try {
        cyxwiz::ImportPublishedModel(cyxwiz::LookAtPublishedModel(weights), {0, folder.path / "never.cyxmodel"}, [] { return true; });
    } catch (const std::runtime_error& reason) {
        cancelled = std::string(reason.what()).find("cancelled") != std::string::npos;
    }
    Check(cancelled && !fs::exists(folder.path / "never.cyxmodel"), "cancelled, nothing written");

    // What cannot be imported, and why
    fs::remove(folder.path / "tokenizer.json");
    const auto waiting = cyxwiz::LookAtPublishedModel(weights);
    refused(waiting, "tokenizer.json is missing");
    Check(waiting.missing == folder.path / "tokenizer.json" && fact(waiting.facts, "Blocks") != "none", "it says which file it waits for");
    weights = fresh();
    refused(cyxwiz::LookAtPublishedModel(weights, 11'087), "has 11,088 parameters, and a .cyxmodel holds at most 11,087");
    Check(cyxwiz::LookAtPublishedModel(weights, 11'088).problem.empty(), "a model that just fits is imported");
    change("model_type", "mamba");
    refused(cyxwiz::LookAtPublishedModel(weights), "type mamba");
    weights = fresh();
    change("rope_scaling", {{"rope_type", "yarn"}});
    refused(cyxwiz::LookAtPublishedModel(weights), "rope_scaling");
    weights = fresh();
    change("num_hidden_layers", 1);
    refused(cyxwiz::LookAtPublishedModel(weights), "no place for");
    change("num_hidden_layers", 3);
    refused(cyxwiz::LookAtPublishedModel(weights), "model.layers.2 does not get its weights");
    weights = fresh("model-00001-of-00002.safetensors");
    Write(folder.path / "model.safetensors.index.json", "{}");
    refused(cyxwiz::LookAtPublishedModel(weights), "several files");
    weights = fresh();
    fs::remove(folder.path / "config.json");
    Check(!cyxwiz::LookAtPublishedModel(weights).found, "weights without a config.json are weights only");
    Write(folder.path / "config.json", R"({"architecture": "resnet18"})");
    Check(!cyxwiz::LookAtPublishedModel(weights).found, "so are weights beside another program's config.json");
}

}  // namespace

int main() {
    if (!Check(cyxwiz::test::BeginOracleTest("test_published_lm_chat"), "requested test device")) return 1;
    const fs::path fixture = fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat";
    CheckSettings(fixture);
    CheckImport(fixture);
    CheckChats(fixture, fixture / "chat.json", "the small model");
    // A real published model, when this PC has one: its folder, and the chat.json
    // the generator writes for it (--model FOLDER --chat FILE).
    const char* folder = std::getenv("CYXWIZ_PUBLISHED_LM_DIR");
    const char* chats = std::getenv("CYXWIZ_PUBLISHED_LM_CHAT");
    if (folder && chats) CheckChats(folder, chats, "the downloaded model");
    else std::cout << "A downloaded model: skipped (set CYXWIZ_PUBLISHED_LM_DIR and CYXWIZ_PUBLISHED_LM_CHAT)\n";
    if (failures) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "A published model's chat: " << checks << " checks\n";
    return 0;
}
