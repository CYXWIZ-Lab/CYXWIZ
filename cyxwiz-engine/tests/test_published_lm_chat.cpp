// A published model's folder to a chat with it: its own chat format, system
// prompt, end tokens and penalties reach the graph, a .cyxmodel keeps them, and
// the prompts and greedy replies are those of its own library (TOFIX283 283.5).
// Fixture: tests/computation_truth/reference/generate_published_lm_fixture.py.
#include "oracle/oracle_test.h"

#include "core/graph_document.h"
#include "core/language_model_chat.h"
#include "core/language_model_loader.h"
#include "core/model_builder.h"
#include "core/model_exporter.h"
#include "core/model_graph_compile.h"
#include "core/model_layout.h"
#include "core/published_model_folder.h"
#include "core/training_export_metadata.h"
#include "core/weight_start.h"

#include <cyxwiz/tokenizer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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
bool OpenAsPackage(const fs::path& folder, const fs::path& package, std::string& graph, cyxwiz::LoadedLanguageModel& loaded) {
    std::vector<std::string> notes;
    std::string error;
    cyxwiz::TrainingConfiguration compiled;
    if (!Check(GraphOf(folder, graph, notes, error) && notes.empty(), "the folder's graph is made, with nothing to note: " + error) ||
        !Check(cyxwiz::CompileModelGraph(graph, compiled, error), "it compiles: " + error))
        return false;
    auto built = cyxwiz::BuildExecutableFromConfig(compiled);
    if (!Check(built.ok() && built.model, "the model is built: " + built.error_message)) return false;
    cyxwiz::weight_match::Report report;
    const bool started = cyxwiz::StartFromWeightsFile(folder / "model.safetensors", *built.model, built.module_provenance,
                                                      report, error);
    if (!Check(started && report.fresh == 0 && report.unused.empty(), "every tensor reaches the model: " + error)) return false;

    auto& sequence = compiled.sequence_batch;
    if (!TokenizerOf(graph, sequence.tokenizer_config_json, sequence.tokenizer_vocabulary_artifact)) return false;
    auto options = cyxwiz::TrainingExportMetadata(compiled);
    options.include_optimizer_state = false;
    options.include_training_history = false;
    const auto exported = cyxwiz::ModelExporter().ExportCyxModel(*built.model, nullptr, nullptr, graph, package.string(), options);
    if (!Check(exported.success, "it is saved as a .cyxmodel: " + exported.error_message)) return false;
    built = {};

    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = package.string();
    try {
        loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    } catch (const std::exception& reason) {
        return Check(false, std::string("the .cyxmodel opens: ") + reason.what());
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
        if (!OpenAsPackage(folder, temporary.path / "model.cyxmodel", graph, loaded)) return;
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

}  // namespace

int main() {
    if (!Check(cyxwiz::test::BeginOracleTest("test_published_lm_chat"), "requested test device")) return 1;
    const fs::path fixture = fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat";
    CheckSettings(fixture);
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
