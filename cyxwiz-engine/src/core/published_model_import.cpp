#include "published_model_import.h"

#include "compiled_node_presentation.h"
#include "generation_prompt.h"
#include "graph_document.h"
#include "language_model_generation.h"
#include "model_builder.h"
#include "model_exporter.h"
#include "model_graph_compile.h"
#include "model_layout.h"
#include "model_memory_estimate.h"
#include "published_model_folder.h"
#include "text_runtime/text_runtime_choice.h"
#include "training_export_metadata.h"
#include "training_generation_preview_settings.h"
#include "weight_file.h"
#include "weight_start.h"

#include <cyxwiz/device.h>
#include <cyxwiz/tokenizer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cyxwiz {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using Settings = std::map<std::string, std::string>;

std::string Count(uint64_t value) { return FormatCompiledCount(static_cast<long long>(value)); }

std::string Utf8(const fs::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

std::vector<Settings> SettingsOf(const std::string& graph_json, gui::NodeType type) {
    std::vector<Settings> found;
    GraphDocument graph;
    std::string error;
    if (!ParseGraphDocument(graph_json, graph, error)) throw std::runtime_error("the graph cannot be read: " + error);
    for (const auto& node : graph.nodes)
        if (node.type == type) found.push_back(node.parameters);
    return found;
}

size_t Number(const Settings& settings, const char* key) {
    const auto it = settings.find(key);
    return it == settings.end() || it->second.empty() ? 0 : std::stoull(it->second);
}

// The model's graph for a context (0: the longest), its weights file named in it for a training run
std::string GraphOf(const PublishedModel& model, size_t context) {
    Json settings = Json::parse(model.settings);
    if (context > 0) settings["import"]["context_length"] = context;
    settings["import"]["weights"] = Utf8(model.weights);
    const std::string text = settings.dump();
    const auto layouts = model_layout::All();
    const auto* layout = model_layout::ForModel(*layouts, text);
    if (!layout)
        throw std::runtime_error("No model layout builds a model of the type " + settings.value("model_type", "unknown") + ".");
    std::string graph, error;
    if (!model_layout::BuildGraph(*layout, text, graph, error)) throw std::runtime_error(error);
    return graph;
}

TrainingConfiguration Compiled(const std::string& graph) {
    TrainingConfiguration config;
    std::string error;
    if (!CompileModelGraph(graph, config, error)) throw std::runtime_error("The graph does not compile: " + error);
    return config;
}

// Empty when every tensor of the file has a place and every layer its weights
std::string Unmatched(const weight_match::Report& report) {
    for (const auto& layer : report.layers)
        if (!layer.loaded)
            return "The layer " + layer.node_name + " does not get its weights: " + layer.reason +
                   (report.fresh > 1 ? " (" + Count(report.fresh - 1) + " more)" : "");
    if (!report.unused.empty())
        return "The file holds a tensor the graph has no place for: " + report.unused.front().name + ", " +
               report.unused.front().reason +
               (report.unused.size() > 1 ? " (" + Count(report.unused.size() - 1) + " more)" : "");
    return {};
}

std::string ChatFormat(const std::string& graph) {
    const auto loaders = SettingsOf(graph, gui::NodeType::DataLoader);
    if (loaders.empty()) return "none";
    const auto chat = ParseGenerationSettings(loaders.front());
    if (chat.mode == GenerationPreviewMode::Continuation) return "none, it continues a text";
    return GenerationPreviewTemplateLabel(chat.chat_template) +
           std::string(chat.system_prompt.empty() ? "" : ", with its own system prompt");
}

void Look(PublishedModel& model, uint64_t most_parameters) {
    Device::ActivateProcessDeviceOnThisThread();
    const fs::path folder = model.weights.parent_path();
    std::string error;
    if (!ReadPublishedModelFolder(folder, model.settings, model.notes, error)) throw std::runtime_error(error);
    const Json settings = Json::parse(model.settings);
    model.facts.emplace_back("Family", settings.value("model_type", ""));

    weight_file::WeightFile file;
    if (!weight_file::Read(model.weights, file, error, false)) throw std::runtime_error(error);
    std::set<std::string> kinds;
    for (const auto& entry : file.entries) {
        uint64_t values = 1;
        for (const size_t size : entry.shape) values *= size;
        model.parameters += values;
        kinds.insert(entry.dtype);
    }
    model.tensors = file.entries.size();
    if (kinds == std::set<std::string>{"BF16"} || kinds == std::set<std::string>{"F16"}) model.bytes_a_weight = 2;
    std::string types;
    for (const auto& kind : kinds) types += (types.empty() ? "" : ", ") + kind;
    model.facts.emplace_back("Parameters", Count(model.parameters));

    const auto add_files = [&] {
        model.facts.emplace_back("Weights", Count(model.tensors) + " tensors, " + types + ", " +
                                                FormatCompiledBytes(fs::file_size(model.weights)));
        const bool tokenizer = fs::is_regular_file(folder / "tokenizer.json");
        model.facts.emplace_back("Also needed", std::string("config.json found, tokenizer.json ") +
                                                    (tokenizer ? "found" : "not in this folder"));
        return tokenizer;
    };
    // One of several files: the rest of the weights are in the others
    if (fs::is_regular_file(folder / "model.safetensors.index.json") &&
        Utf8(model.weights.filename()).find("-of-") != std::string::npos) {
        add_files();
        model.problem = "The weights are in several files, and this is one of them.";
        model.remedy = "The Engine reads a model from one .safetensors file. Save it as one file first.";
        return;
    }

    std::string graph;
    try {
        graph = GraphOf(model, 0);
    } catch (const std::exception&) {
        add_files();
        throw;
    }
    const auto blocks = SettingsOf(graph, gui::NodeType::TransformerDecoder);
    if (!blocks.empty()) {
        const size_t width = Number(blocks.front(), "d_model"), heads = Number(blocks.front(), "num_heads");
        const size_t shared = Number(blocks.front(), "num_kv_heads");
        model.facts.emplace_back("Blocks", Count(blocks.size()) + ", " + Count(width) + " wide, " + Count(heads) + " heads" +
                                               (shared > 0 && shared != heads ? " (" + Count(shared) + " key/value)" : ""));
        for (const auto& block : blocks) {
            const size_t all = (std::max)(size_t{1}, Number(block, "num_heads")), own = Number(block, "num_kv_heads");
            model.cache_bytes_per_token += 2 * sizeof(float) * (own > 0 ? own : all) * (Number(block, "d_model") / all);
        }
    }
    for (const auto& table : SettingsOf(graph, gui::NodeType::Embedding))
        model.facts.emplace_back("Vocabulary", Count(Number(table, "num_embeddings")) + " tokens");
    for (const auto& loader : SettingsOf(graph, gui::NodeType::DataLoader))
        model.longest_context = Number(loader, "max_sequence_length");
    model.facts.emplace_back("Chat format", ChatFormat(graph));
    const bool tokenizer = add_files();
    if (model.parameters > most_parameters) {
        model.problem = "This model is too large for a package.";
        model.remedy = "It has " + Count(model.parameters) + " parameters, and a .cyxmodel holds at most " +
                       Count(most_parameters) + ".";
        return;
    }
    if (!tokenizer) {
        model.missing = folder / "tokenizer.json";
        model.problem = "tokenizer.json is missing.";
        model.remedy = "Download it from the model's page into the same folder. This window looks again by itself.";
        model.notes.clear();  // the same, less plainly
        return;
    }

    ModelLayers layers;
    const TrainingConfiguration config = Compiled(graph);
    if (!ReadModelLayers(config, layers, error)) throw std::runtime_error("The model does not build: " + error);
    if (const auto estimate = EstimateTrainingMemory(config, layers); estimate.available)
        model.train_bytes = estimate.BytesWithoutBatch();
    model.device = SelectedDeviceMemory();
    const auto slots = WeightSlots(ParameterShapes(layers), layers.provenance);
    if (const auto why = Unmatched(weight_match::Match(file, slots)); !why.empty()) throw std::runtime_error(why);
}

// The graph's Text Tokenizer as a package stores one: its settings, and the
// vocabulary its file gives. Returns the tokenizer.
Tokenizer AddTokenizer(const std::string& graph, SequenceBatchConfig& sequence) {
    const auto nodes = SettingsOf(graph, gui::NodeType::TextTokenizer);
    if (nodes.empty()) throw std::runtime_error("The graph has no Text Tokenizer.");
    const Settings& settings = nodes.front();
    const auto text = [&](const char* key, const char* missing) {
        const auto it = settings.find(key);
        return it == settings.end() || it->second.empty() ? std::string(missing) : it->second;
    };
    Tokenizer tokenizer(static_cast<TokenizerType>(Number(settings, "tokenizer_type")));
    std::ostringstream vocabulary;
    if (!tokenizer.GetVocabulary().LoadFromFile(text("vocab_file", "")) || !tokenizer.GetVocabulary().SaveToStream(vocabulary))
        throw std::runtime_error("The tokenizer cannot be read: " + text("vocab_file", "it has no file"));
    tokenizer.SetLowercase(text("lowercase", "false") == "true");
    tokenizer.SetMaxLength(static_cast<int>(Number(settings, "max_length")));  // the graph compiled, so it is an int
    tokenizer.SetPadding(false);
    tokenizer.SetTruncation(false);
    sequence.tokenizer_vocabulary_artifact = vocabulary.str();
    sequence.tokenizer_config_json =
        Json{{"version", "1.0"}, {"source", "published_model"},
             {"effective", {{"tokenizer_type", text("tokenizer_type", "0")}, {"lowercase", text("lowercase", "false")},
                            {"max_length", Number(settings, "max_length")}, {"vocab_file_packaged", "tokenizer/vocab.txt"}}}}
            .dump();
    return tokenizer;
}

// One word more of a sentence, to see that the model gives scores
std::string NextWord(IExecutableModel& model, const Tokenizer& tokenizer) {
    static const std::string kText = "The capital of France is";
    LanguageModelGenerationConfig config;
    config.max_new_tokens = 1;
    config.eos_token_id = -1;
    config.include_prompt = false;
    config.token_count = tokenizer.GetVocabulary().Size();
    model.SetTraining(false);
    const auto ids = EncodeGenerationPrompt(tokenizer, {kText, {{kText, false}}});
    const auto next = GenerateTokenIdsWithReport(model, ids, config, 0).new_token_ids;
    return "\"" + kText + "\" continues with \"" + tokenizer.Decode({next.begin(), next.end()}) + "\"";
}

}  // namespace

PublishedModel LookAtPublishedModel(const fs::path& weights, uint64_t most_parameters) {
    PublishedModel model;
    model.weights = weights;
    std::error_code ec;
    const fs::path config = weights.parent_path() / "config.json";
    if (weights.extension() != ".safetensors" || !fs::is_regular_file(config, ec)) return model;
    std::string settings, error;
    std::vector<std::string> notes;
    if (ReadPublishedModelFolder(weights.parent_path(), settings, notes, error)) {
        const Json read = Json::parse(settings);
        const auto type = read.find("model_type");
        model.found = type != read.end() && type->is_string();
        if (!model.found) return model;  // some other program's config.json
    }
    model.found = true;
    try {
        Look(model, most_parameters);
    } catch (const std::exception& reason) {
        model.problem = "This model cannot be imported.";
        model.remedy = reason.what();
    }
    return model;
}

std::vector<MemoryLine> MemoryLines(const PublishedModel& model, size_t context) {
    const auto line = [&](const char* what, const char* about, uint64_t bytes, const char* advice, const char* fits) {
        MemoryLine made{what, about + FormatCompiledBytes(bytes)};
        made.fits = model.device.bytes == 0 || bytes <= model.device.bytes;
        if (!made.fits) made.text += ", more than this device has. " + std::string(advice);
        else if (model.device.bytes > 0) made.text += " of this device's " + FormatCompiledBytes(model.device.bytes) + ". " + fits;
        else made.text += ".";
        return made;
    };
    std::vector<MemoryLine> lines{line("Chat", "about ", model.WeightBytes() + model.cache_bytes_per_token * context,
                                       "Choose a shorter context, a smaller model or a larger device.", "Fits.")};
    if (model.train_bytes > 0)
        lines.push_back(line("Train", "at least ", model.train_bytes, "Freeze layers or use a larger device.",
                             "The batch comes on top."));
    return lines;
}

std::vector<size_t> ContextChoices(size_t longest) {
    std::vector<size_t> choices;
    for (size_t context = 1024; context < longest; context *= 2) choices.push_back(context);
    if (longest > 0) choices.push_back(longest);
    return choices;
}

std::vector<std::string> ImportSteps(const PublishedModel& model) {
    return {"Building the model", "Reading and placing " + Count(model.tensors) + " tensors", "Reading the tokenizer",
            "Checking the next word", "Saving the package"};
}

ModelFacts ImportPublishedModel(const PublishedModel& model, const PublishedModelImport& request,
                                const std::function<bool()>& cancel, const ImportProgress& progress) {
    size_t at = 0;
    const auto next_step = [&] {
        if (cancel && cancel()) throw std::runtime_error("The import was cancelled.");
        if (progress) progress(at);
        ++at;
    };
    if (!model.found || !model.problem.empty()) throw std::runtime_error(model.problem + " " + model.remedy);
    if (request.package.extension() != ".cyxmodel") throw std::runtime_error("The package's name must end in .cyxmodel.");

    next_step();  // building
    Device::ActivateProcessDeviceOnThisThread();
    const size_t context = request.context > 0 ? (std::min)(request.context, model.longest_context) : model.longest_context;
    const std::string graph = GraphOf(model, context);
    TrainingConfiguration config = Compiled(graph);
    BuiltExecutableModel built;
    {
        const WeightsFromFileScope from_file;  // every weight comes from the file, or the import stops below
        built = BuildExecutableFromConfig(config);
    }
    if (!built.ok() || !built.model) throw std::runtime_error("The model does not build: " + built.error_message);

    next_step();  // weights
    weight_match::Report report;
    std::string error;
    if (!StartFromWeightsFile(model.weights, *built.model, built.module_provenance, report, error)) throw std::runtime_error(error);
    if (const auto why = Unmatched(report); !why.empty()) throw std::runtime_error(why);
    report.tensors.clear();  // the values are in the model now

    next_step();  // tokenizer
    const Tokenizer tokenizer = AddTokenizer(graph, config.sequence_batch);

    next_step();  // next word
    const std::string next = NextWord(*built.model, tokenizer);
    // By the tokenizer's tokens and length, as what opens the package asks it
    const auto why_not = WhyTextRuntimeCannotRun(built.model->AsSequentialModel(), tokenizer.GetVocabulary().Size(),
                                                 static_cast<size_t>((std::max)(0, tokenizer.GetMaxLength())));

    next_step();  // saving
    auto options = TrainingExportMetadata(config);
    options.model_name = Utf8(request.package.stem());
    options.include_optimizer_state = false;
    options.include_training_history = false;
    if (request.package.has_parent_path()) fs::create_directories(request.package.parent_path());
    const auto saved = ModelExporter().ExportCyxModel(*built.model, nullptr, nullptr, graph, request.package.string(), options);
    if (!saved.success) throw std::runtime_error("The package cannot be saved: " + saved.error_message);

    const size_t tokens = tokenizer.GetVocabulary().Size();
    size_t special = 0;
    for (size_t id = 0; id < tokens; ++id) special += tokenizer.Decode({static_cast<int>(id)}).empty();
    ModelFacts facts{{"Package", Utf8(request.package)},
                     {"Weights", Count(model.tensors) + " of " + Count(model.tensors) + " tensors used"},
                     {"Tokenizer", Count(tokens) + " tokens, " + Count(special) + " special"},
                     {"Context", Count(context) + " tokens"},
                     {"Quick check", next}};
    if (why_not) facts.emplace_back("Text runtime", why_not->empty() ? "can run this model" : "cannot run this model: " + *why_not);
    return facts;
}

}  // namespace cyxwiz
