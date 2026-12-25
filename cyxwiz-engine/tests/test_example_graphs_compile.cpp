// The shipped examples compile: the text classifiers (TOFIX152 finding) and
// the image ResNet (TOFIX178 1.8). The audio examples and the text CNN also
// train on their samples; `--word-order <seed>...` only prints the text CNN's
// figures (its README quotes them). The graphs are loaded the way the canvas
// loads a starter: each node made by CreateGraphNode, so its pins are the
// registry's, then linked by pin index, and compiled by GraphCompiler.
// Before, every test built its own pins, so a stale pin type (Text
// Tokenizer's Tensor output feeding Data Split) shipped and no example with a
// tokenizer compiled.

#include "oracle/training_oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_clip_mode.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/code_export.h"
#include "../src/core/data_registry.h"
#include "../src/core/error_codes.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/graph_topology_utils.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/node_type_import_registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

fs::path FindRepoRoot() {
    for (auto dir = fs::current_path(); !dir.empty(); dir = dir.parent_path()) {
        if (fs::exists(dir / "examples" / "cyxgraph") && fs::exists(dir / "cyxwiz-engine" / "CMakeLists.txt"))
            return dir;
        if (dir.parent_path() == dir) break;
    }
    return fs::current_path();
}

// "$name" -> the template parameter's default.
std::string Substitute(std::string value, const std::map<std::string, std::string>& defaults) {
    for (const auto& [name, default_value] : defaults) {
        const std::string token = "$" + name;
        for (size_t at = value.find(token); at != std::string::npos; at = value.find(token, at + default_value.size()))
            value.replace(at, token.size(), default_value);
    }
    return value;
}

// `report`: a graph that does not load is a failure (false: it is skipped).
bool LoadTemplate(const fs::path& path, std::vector<gui::MLNode>& nodes, std::vector<gui::NodeLink>& links,
                  bool report = true) {
    const auto Check = [report](bool condition, const std::string& message) {
        if (report) ::Check(condition, message);
    };
    std::ifstream in(path);
    if (!in) return false;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json document = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (document.is_discarded()) {
        Check(false, path.filename().string() + ": not JSON");
        return false;
    }
    if (!document.contains("template")) {
        // A saved graph: read by the editor's own document loader.
        cyxwiz::GraphDocument graph;
        std::string error;
        const bool parsed = cyxwiz::ParseGraphDocument(text, graph, error);
        Check(parsed, path.filename().string() + ": " + error);
        nodes = std::move(graph.nodes);
        links = std::move(graph.links);
        return parsed;
    }
    std::map<std::string, std::string> defaults;
    for (const auto& parameter : document.value("parameters", json::array()))
        defaults[parameter.at("name").get<std::string>()] = parameter.value("default_value", std::string());
    const json& graph = document.at("template");
    int next_node_id = 1, next_pin_id = 1, next_link_id = 1;
    std::map<std::string, size_t> index_of;
    for (const auto& node_json : graph.at("nodes")) {
        const std::string type_name = node_json.at("type").get<std::string>();
        const auto type = gui::ResolveNodeTypeImportName(type_name);
        Check(type.has_value(), path.filename().string() + ": unknown node type " + type_name);
        if (!type) return false;
        gui::MLNode node = gui::CreateGraphNode(*type, node_json.value("name", type_name), next_node_id, next_pin_id);
        const json params = node_json.value("params", json::object());
        for (const auto& [key, value] : params.items())
            node.parameters[key] = Substitute(value.is_string() ? value.get<std::string>() : value.dump(), defaults);
        index_of[node_json.at("id").get<std::string>()] = nodes.size();
        nodes.push_back(std::move(node));
    }
    for (const auto& link_json : graph.at("links")) {
        const auto& from = nodes.at(index_of.at(link_json.at("from").get<std::string>()));
        const auto& to = nodes.at(index_of.at(link_json.at("to").get<std::string>()));
        const size_t from_pin = link_json.value("from_pin", 0), to_pin = link_json.value("to_pin", 0);
        Check(from_pin < from.outputs.size() && to_pin < to.inputs.size(),
              path.filename().string() + ": link " + from.name + " -> " + to.name + " names a missing pin");
        if (from_pin >= from.outputs.size() || to_pin >= to.inputs.size()) return false;
        links.push_back({next_link_id++, from.id, from.outputs[from_pin].id, to.id, to.inputs[to_pin].id});
    }
    return true;
}

// Every committed graph and pattern with a loss, against the loss / last-op
// table (TOFIX242 2.7a, loss_prediction_form.h): none is refused or warned;
// mnist_classifier's Softmax before Cross Entropy is left out with one Info.
void CheckLossAgainstLastActivation(const fs::path& repo) {
    const std::string form_code = cyxwiz::errors::Compiler::LossPredictionForm;
    size_t with_loss = 0;
    for (const fs::path& folder : {repo / "examples", repo / "cyxwiz-engine" / "resources",
                                  repo / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures"}) {
        if (!fs::exists(folder)) continue;
        for (const auto& entry : fs::recursive_directory_iterator(folder)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cyxgraph") continue;
            std::vector<gui::MLNode> nodes;
            std::vector<gui::NodeLink> links;
            const std::string name = fs::relative(entry.path(), repo).generic_string();
            try {
                if (!LoadTemplate(entry.path(), nodes, links, /*report=*/false)) continue;
            } catch (const std::exception&) {
                continue;
            }
            const bool has_loss = std::any_of(nodes.begin(), nodes.end(), [](const gui::MLNode& node) {
                return !node.outputs.empty() && node.outputs.front().type == gui::PinType::Loss;
            });
            if (!has_loss) continue;
            ++with_loss;
            cyxwiz::TrainingConfiguration config;
            try {
                config = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true);
            } catch (const std::exception& e) {
                Check(false, name + ": compile threw: " + e.what());
                continue;
            }
            size_t infos = 0;
            for (const auto& issue : config.issues) {
                if (issue.error_code != form_code) continue;
                if (issue.level == cyxwiz::IssueLevel::Info) {
                    ++infos;
                    continue;
                }
                Check(false, name + ": [" + issue.node_name + "] " + issue.message);
            }
            const bool mnist_classifier = entry.path().filename() == "mnist_classifier.cyxgraph";
            if (mnist_classifier) {
                // Its export trains the Engine's model (TOFIX242 2.7b): no
                // softmax before nn.CrossEntropyLoss.
                const std::string code =
                    cyxwiz::ExportGraphCode(nodes, links, cyxwiz::CodeFramework::PyTorch).code;
                // The model's forward is the last one (helper modules, such as
                // the attention one with its own softmax, come first).
                const size_t forward = code.rfind("def forward");
                const size_t softmax = forward == std::string::npos ? forward : code.find("softmax", forward);
                Check(code.find("nn.CrossEntropyLoss(") != std::string::npos && forward != std::string::npos &&
                          softmax == std::string::npos,
                      name + ": the PyTorch export's forward leaves the Softmax out, as the Engine does");
            }
            Check(infos == (mnist_classifier ? 1u : 0u),
                  name + ": " + std::to_string(infos) + " left-out activation note(s)");
        }
    }
    Check(with_loss >= 60, "the committed graphs with a loss were found (" + std::to_string(with_loss) + ")");
    std::cout << with_loss << " committed graphs with a loss checked against their last activation\n";
}

// The audio examples that name the spoken digits sample in the repo, as
// saved: the starter (one-second Head clips, a Dense network on the mel
// spectrogram), Dense on MFCC statistics (TOFIX251 251.10a), the Conv1D ones
// (251.10b) and the raw waveform (251.10d), each with its own clip length
// (Whole clip: the shapes are the longest clip's); the Mel Spectrogram's PCEN
// and extra values, the Voice Activity and the Audio Augmentation with its noise
// and room recordings (251.21a-c). They compile against the loaded recordings
// and train one epoch on the test device to a finite loss.
void TrainAudioExamples(const fs::path& repo) {
    auto hooks = cyxwiz::GetGraphCompilerDatasetHooks();
    hooks.is_dataset_registered = [](const std::string& name) {
        return cyxwiz::DataRegistry::Instance().IsAudioDataset(name);
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    const fs::path work = fs::temp_directory_path() /
                          ("cyxwiz_example_audio_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (const char* example : {"speech_command_classifier.cyxgraph", "audio/test_07_mfcc_statistics_pooling.cyxgraph",
                                "audio/test_08_mel_conv1d_cnn.cyxgraph",
                                "audio/test_09_mfcc_tdnn.cyxgraph", "audio/test_10_mfcc_deltas.cyxgraph",
                                "audio/test_11_raw_waveform_m5.cyxgraph",
                                "audio/test_12_pcen_frame_values.cyxgraph", "audio/test_13_voice_activity.cyxgraph",
                                "audio/test_14_noise_and_rooms.cyxgraph"}) {
        std::vector<gui::MLNode> nodes;
        std::vector<gui::NodeLink> links;
        if (!LoadTemplate(repo / "examples" / "cyxgraph" / example, nodes, links)) {
            Check(false, std::string(example) + ": not loaded");
            continue;
        }
        // The run's clips, and the recordings an Audio Augmentation's pins read.
        const auto recordings = cyxwiz::RecordingsInputIds(nodes, links);
        cyxwiz::DataRegistry::AudioDatasetEntry entry;
        std::vector<std::string> loaded;
        for (auto& node : nodes) {
            if (node.type != gui::NodeType::DataInput) continue;
            const bool of_run = !recordings.count(node.id);
            cyxwiz::DataRegistry::AudioDatasetEntry one;
            one.folder_path = repo / node.parameters.at("folder_path");
            one.target_sr = std::stoi(node.parameters.at("sample_rate"));
            // The node's clip length, as the Data Input dialog loads it
            // (Head and 5 s when the graph does not say).
            const auto mode = node.parameters.find("audio_clip_mode");
            Check(cyxwiz::ReadAudioClipMode(mode == node.parameters.end() ? "head" : mode->second, one.clip_mode),
                  std::string(example) + ": its clip length is one the Engine reads");
            const auto seconds = node.parameters.find("max_duration");
            one.max_duration = seconds == node.parameters.end() ? 5.0f : std::stof(seconds->second);
            loaded.push_back(of_run ? "example_spoken_digits" : "example " + node.name);
            node.parameters["dataset_name"] = loaded.back();
            node.parameters["data_loaded"] = "true";
            node.parameters["configured"] = "true";
            cyxwiz::LoadAudioManifest(one);
            cyxwiz::DataRegistry::Instance().RegisterAudioDataset(loaded.back(), one);
            if (of_run) entry = one;
        }
        Check(entry.num_samples == 400 && entry.num_classes == 10,
              std::string(example) + ": the sample's 400 clips of 10 digits load (" +
                  std::to_string(entry.num_samples) + ", " + std::to_string(entry.num_classes) + ")");
        auto config = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/false);
        for (const auto& issue : config.issues)
            Check(issue.level == cyxwiz::IssueLevel::Info,
                  std::string(example) + " on the sample: [" + issue.node_name + "] " + issue.message);
        if (config.is_valid) {
            config.epochs = 1;
            config.model_seed = 7;
            config.dataloader_seed = 7;
            config.checkpoint_dir = (work / "checkpoints").string();
            config.early_stopping_patience = 0;
            std::string error;
            auto executor = cyxwiz::AudioTrainingRecipe(entry).make(config, config.batch_size, error);
            Check(executor != nullptr, std::string(example) + ": no training run (" + error + ")");
            if (executor) {
                executor->Train(config.epochs, config.batch_size);
                const auto metrics = executor->GetMetrics();
                bool finite = !metrics.loss_history.empty();
                for (const float loss : metrics.loss_history) finite = finite && std::isfinite(loss);
                Check(metrics.terminal_status == "completed" && finite,
                      std::string(example) + ": one epoch on the sample ends with a finite loss (" +
                          metrics.terminal_reason + ")");
                if (finite)
                    std::printf("%s: %zu layers, input [%zu, %zu], one epoch, loss %.4f\n", example,
                                config.layers.size(), config.input_shape.at(0), config.input_shape.at(1),
                                static_cast<double>(metrics.loss_history.back()));
            }
        }
        Check(!loaded.empty() && config.audio_preprocessing.augmentation.RecordedNoise() == (loaded.size() > 1) &&
                  config.audio_preprocessing.augmentation.Room() == (loaded.size() > 1),
              std::string(example) + ": its noise and room recordings, and no others, reach the run");
        for (const auto& name : loaded) cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(name);
    }
    std::error_code ignored;
    fs::remove_all(work, ignored);
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "the example runs on the test device: " + device);
}

// The text CNN example on its committed sentences, trained and tested as the
// Engine does: the steps before the Data Split run in the pipeline run, the
// model trains on the Train rows, Run Test scores the held-out ones.
// `kernels`: other kernel sizes for its Conv1D layers, in the graph's order
// (empty: as saved).
struct WordOrderResult {
    std::string error;  // why there is no result
    size_t parameters = 0;
    int64_t tested = 0;
    float accuracy = 0.0f;
    std::map<size_t, std::pair<int, int>> by_phrase;  // the phrase's words -> right, tested
};

WordOrderResult TrainWordOrder(const fs::path& repo, const std::vector<std::string>& kernels, int seed) {
    constexpr const char* kDataset = "example_word_order";
    WordOrderResult result;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    if (!LoadTemplate(repo / "examples" / "cyxgraph" / "branching" / "text_cnn_word_order.cyxgraph", nodes, links)) {
        result.error = "not loaded";
        return result;
    }
    fs::path csv;
    std::vector<gui::MLNode*> convs;
    for (auto& node : nodes) {
        if (node.type == gui::NodeType::Conv1D) convs.push_back(&node);
        if (node.type != gui::NodeType::DataInput) continue;
        csv = repo / node.parameters.at("file_path");
        node.parameters["file_path"] = csv.string();
        node.parameters["dataset_name"] = kDataset;
        node.parameters["data_loaded"] = "true";
        node.parameters["configured"] = "true";
    }
    if (!kernels.empty()) {
        if (kernels.size() != convs.size()) {
            result.error = std::to_string(convs.size()) + " Conv1D layers, " + std::to_string(kernels.size()) + " kernels";
            return result;
        }
        for (size_t i = 0; i < convs.size(); ++i) convs[i]->parameters["kernel_size"] = kernels[i];
    }
    // A sentence's phrases have 3 words in one of 17, 4 of 19, 5 of 21.
    std::vector<size_t> phrase_of_row;
    {
        std::ifstream in(csv);
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line))
            phrase_of_row.push_back((static_cast<size_t>(std::count(line.begin(), line.end(), ' ')) + 1 - 11) / 2);
    }

    auto& registry = cyxwiz::DataRegistry::Instance();
    if (!registry.LoadCSVToArrow(csv.string(), kDataset)) {
        result.error = "the sentences did not load";
        return result;
    }
    auto hooks = cyxwiz::GetGraphCompilerDatasetHooks();
    hooks.is_dataset_registered = [](const std::string& name) {
        return cyxwiz::DataRegistry::Instance().GetArrowDataset(name) != nullptr;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    auto config = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/false);
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) result.error += "[" + issue.node_name + "] " + issue.message + " ";
    if (!config.is_valid || !result.error.empty()) {
        result.error = "Compile: " + result.error;
        return result;
    }

    const auto prepared =
        cyxwiz::PrepareStepResult(nodes, links, cyxwiz::TrainingInputFeeder(nodes, links), registry, {}, {});
    if (!prepared.ok) {
        result.error = "the tokenizer did not run: " + prepared.error;
        return result;
    }
    // Run Test compiles the graph again and reads the table the model trained on.
    auto test_config = config;
    const std::string graph_label = config.dataset_roles.train.label_column;
    const std::string label_error = cyxwiz::ReadTrainedTable(config, prepared.dataset, graph_label, nodes);
    const auto table = registry.GetArrowDataset(prepared.dataset);
    if (!label_error.empty() || !table) {
        result.error = table ? label_error : "the prepared table is not in memory";
        return result;
    }
    const std::string label = config.dataset_roles.train.label_column;
    if (label == graph_label || config.target.primary_column != label) {
        result.error = "the tokenizer's table names the label '" + label + "', the target '" +
                       config.target.primary_column + "'";
        return result;
    }
    cyxwiz::ReconcileRuntimeTabularFeatureWidth(prepared.dataset, label, config);
    // From the graph's own label (a loaded checkpoint) and from the trained
    // run's (this session) the test reads the same column.
    auto from_checkpoint = test_config;
    result.error = cyxwiz::ReadTrainedTable(from_checkpoint, prepared.dataset, graph_label, nodes);
    if (result.error.empty()) result.error = cyxwiz::ReadTrainedTable(test_config, prepared.dataset, label, nodes);
    if (result.error.empty() && (from_checkpoint.target.primary_column != label ||
                                 test_config.target.primary_column != label))
        result.error = "Run Test reads the label '" + test_config.target.primary_column + "', a loaded checkpoint '" +
                       from_checkpoint.target.primary_column + "'; the model trained on '" + label + "'";
    if (!result.error.empty()) return result;
    config.model_seed = seed;
    config.dataloader_seed = seed;
    const fs::path work = fs::temp_directory_path() /
                          ("cyxwiz_example_words_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    config.checkpoint_dir = (work / "checkpoints").string();

    const auto recipe = cyxwiz::ArrowTrainingRecipe(table, label);
    if (auto executor = recipe.make(config, config.batch_size, result.error)) {
        executor->Train(config.epochs, config.batch_size);
        const auto trained = executor->GetMetrics();
        if (trained.terminal_status != "completed") {
            result.error = "training ended: " + trained.terminal_reason;
        } else {
            const cyxwiz::TrainedRun run{executor->GetConfig(), executor->GetLabelPolicy()};
            std::shared_ptr<cyxwiz::IExecutableModel> model = executor->ReleaseModel();
            for (const auto& [name, value] : model->GetTrainableParameters()) result.parameters += value.NumElements();
            cyxwiz::TestExecutor tester(test_config, recipe.make_test);
            tester.SetTrainedRun(run);
            tester.SetModel(std::move(model));
            tester.Test(config.batch_size);
            const auto tested = tester.GetMetrics();
            if (!tested.is_complete || tested.row_ids.size() != tested.predictions.size() ||
                tested.ground_truth.size() != tested.predictions.size())
                result.error = "Run Test did not end with a result for each row: " + tested.status_message;
            result.tested = tested.total_samples;
            result.accuracy = tested.test_accuracy;
            for (size_t i = 0; result.error.empty() && i < tested.row_ids.size(); ++i) {
                auto& [right, all] = result.by_phrase[phrase_of_row.at(static_cast<size_t>(tested.row_ids[i]))];
                right += tested.predictions[i] == tested.ground_truth[i];
                ++all;
            }
        }
    }
    std::error_code ignored;
    fs::remove_all(work, ignored);
    registry.UnregisterTabularDataset(prepared.dataset);
    registry.UnregisterTabularDataset(kDataset);
    return result;
}

double Share(const WordOrderResult& result, size_t phrase) {
    const auto it = result.by_phrase.find(phrase);
    return it == result.by_phrase.end() || it->second.second == 0
               ? std::nan("")
               : static_cast<double>(it->second.first) / it->second.second;
}

void PrintWordOrder(const std::string& kernels, int seed, const WordOrderResult& result) {
    std::printf("text CNN, kernels %s, seed %d: held-out accuracy %.4f on %lld sentences; phrases of 3, 4, 5 words: "
                "%.4f, %.4f, %.4f; %zu parameters%s%s\n",
                kernels.c_str(), seed, static_cast<double>(result.accuracy), static_cast<long long>(result.tested),
                Share(result, 3), Share(result, 4), Share(result, 5), result.parameters,
                result.error.empty() ? "" : "; ", result.error.c_str());
    std::fflush(stdout);
}

// Three kernels side by side read the order of the words; the same graph with
// kernel 1 sees words without their order and can only guess, and with
// kernel 3 alone it reads the phrases of 3 words but not the longer ones.
void TrainWordOrderExample(const fs::path& repo) {
    const auto saved = TrainWordOrder(repo, {}, 1);
    PrintWordOrder("as saved", 1, saved);
    Check(saved.error.empty(), "text_cnn_word_order: " + saved.error);
    Check(saved.parameters == 4242, "text_cnn_word_order: every branch and its kernel are in the model (" +
                                        std::to_string(saved.parameters) + " parameters, 4242 by hand)");
    Check(saved.tested == 270, "text_cnn_word_order: 15 % of the 1,800 sentences are held out");
    Check(saved.accuracy >= 0.95f, "text_cnn_word_order: reads the order of the words");

    const auto words = TrainWordOrder(repo, {"1", "1", "1"}, 1);
    PrintWordOrder("1 1 1", 1, words);
    Check(words.error.empty(), "text_cnn_word_order with kernel 1: " + words.error);
    Check(words.accuracy < 0.6f, "text_cnn_word_order with kernel 1: the words alone do not tell the class");

    const auto short_phrases = TrainWordOrder(repo, {"3", "3", "3"}, 1);
    PrintWordOrder("3 3 3", 1, short_phrases);
    Check(short_phrases.error.empty(), "text_cnn_word_order with kernel 3: " + short_phrases.error);
    Check(Share(short_phrases, 3) >= 0.95 && Share(short_phrases, 4) < 0.7 && Share(short_phrases, 5) < 0.7,
          "text_cnn_word_order with kernel 3: reads the phrases of 3 words only");

    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "the text CNN runs on the test device: " + device);
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_example_graphs_compile")) return 1;
    // What the Engine's data loaders tell the compiler about a Data Input's
    // category (gui/loaders/data_loader.cpp installs these in the Engine).
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "text" || category == "image" || category == "audio" || category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "text") return cyxwiz::PreprocessingDomain::Text;
        if (category == "image") return cyxwiz::PreprocessingDomain::Image;
        if (category == "audio" || category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        if (category == "timeseries") return cyxwiz::PreprocessingDomain::TimeSeries;
        return cyxwiz::PreprocessingDomain::Tabular;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(std::move(hooks));

    if (argc > 1) {
        if (std::string(argv[1]) != "--word-order" || argc < 3) {
            std::cerr << "usage: test_example_graphs_compile [--word-order <seed>...]\n";
            return 1;
        }
        const std::vector<std::vector<std::string>> choices = {{}, {"3", "3", "3"}, {"1", "1", "1"}};
        bool ok = true;
        for (int i = 2; i < argc; ++i) {
            const int seed = std::atoi(argv[i]);
            for (const auto& kernels : choices) {
                const auto result = TrainWordOrder(FindRepoRoot(), kernels, seed);
                PrintWordOrder(kernels.empty() ? "as saved" : kernels[0] + " " + kernels[1] + " " + kernels[2], seed,
                               result);
                ok = ok && result.error.empty();
            }
        }
        return ok ? 0 : 1;
    }

    const fs::path root = FindRepoRoot() / "examples" / "cyxgraph";
    const std::vector<fs::path> graphs = {
        root / "Sentiment analysis" / "sentiment_analysis_gru_classifier.cyxgraph",
        root / "Sentiment analysis" / "sentiment_analysis_lstm_classifier.cyxgraph",
        root / "Sentiment analysis" / "sentiment_analysis_lstm_word_vectors.cyxgraph",
        root / "Sentiment analysis" / "sentiment_analysis_tfidf_mlp_classifier.cyxgraph",
        root / "Sentiment analysis" / "sentiment_analysis_tfidf_mlp_classifier_unigram_bigram_candidate.cyxgraph",
        root / "mental_health_sentiment_classifier.cyxgraph",
        root / "mental_health_sentiment_classifier_v2.cyxgraph",
        root / "call_center_sentiment.cyxgraph",
        root / "code_lang_feedback" / "codefeedback_lang_classifier_char.cyxgraph",
        root / "text" / "test_01_sentiment_basic.cyxgraph",
        root / "text" / "test_02_sentiment_lstm.cyxgraph",
        root / "text" / "test_03_sentiment_lstm_mini.cyxgraph",
        root / "text" / "test_04_sentiment_gru_mini.cyxgraph",
        root / "text" / "test_05_sentiment_transformer_mini.cyxgraph",
        // Decoder-only causal LM on token windows (text corpus -> Tokenizer)
        root / "text" / "causal_lm_decoder_generation_experiment.cyxgraph",
        root / "task50_gpt_generation_controls" / "causal_lm_decoder_generation_experiment.cyxgraph",
        // The Cyx Transformer Decoder on enwik8 (TOFIX124); it reads
        // data/enwik8.zip as a Text file (TOFIX248), not shipped.
        root / "cyx_transformer_enwik8" / "cyx_transformer_enwik8.cyxgraph",
        root / "cyx_transformer_enwik8" / "plain_decoder_6.cyxgraph",
        root / "cyx_transformer_enwik8" / "plain_decoder_3.cyxgraph",
        root / "cats_dogs_resnet_scratch.cyxgraph",
        root / "cats_dogs_image_filter.cyxgraph",
        root / "cats_dogs_edges_channel.cyxgraph",
        root / "cats_dogs_gabor_bank.cyxgraph",
        root / "cats_dogs_se_hardswish.cyxgraph",
        root / "cats_dogs_resnet18_finetune.cyxgraph",
        // The audio feature nodes, and test_05 with the Audio Augmentation.
        root / "audio" / "test_02_mel_spectrogram.cyxgraph",
        root / "audio" / "test_03_mfcc.cyxgraph",
        root / "audio" / "test_04_spectrogram.cyxgraph",
        root / "audio" / "test_05_audio_augmentation.cyxgraph",
        root / "audio" / "test_06_high_resolution_mel.cyxgraph",
        // Whole clips -> MFCC -> Normalize -> Global Avg Pool (mean + std)
        // -> Dense (TOFIX251 251.10a).
        root / "audio" / "test_07_mfcc_statistics_pooling.cyxgraph",
        // Whole clips -> a Conv1D section: a CNN on mel with a dilated
        // depthwise-separable block and Max Pool 1D, and a TDNN on MFCC
        // (TOFIX251 251.10b). They also train below.
        root / "audio" / "test_08_mel_conv1d_cnn.cyxgraph",
        root / "audio" / "test_09_mfcc_tdnn.cyxgraph",
        // The raw waveform: an M5-style CNN with Batch Norm in its Conv1D
        // section, no feature node (TOFIX251 251.10d). It also trains below.
        root / "audio" / "test_11_raw_waveform_m5.cyxgraph",
        // Pre-emphasis, PCEN and extra values per frame; the recordings
        // without their silence; recorded noise and rooms (TOFIX251
        // 251.21a-c). They also train below.
        root / "audio" / "test_12_pcen_frame_values.cyxgraph",
        root / "audio" / "test_13_voice_activity.cyxgraph",
        root / "audio" / "test_14_noise_and_rooms.cyxgraph",
        // Conv1D with kernels 3, 4 and 5 side by side on text (TOFIX251
        // 251.20a). It also trains below.
        root / "branching" / "text_cnn_word_order.cyxgraph",
        root / "drone_sound_detector.cyxgraph",
        // Text to speech on a paired speech set's pins, without and with the
        // recordings' pitch; test_tiny_tts_example and
        // test_tiny_tts_pitch_example train them and make them speak.
        root / "speech" / "tiny_tts.cyxgraph",
        root / "speech" / "tiny_tts_pitch.cyxgraph",
        // The five starters the empty canvas and the start page offer
        // (gui/starter_graphs.cpp); each trains on a sample in examples/datasets.
        root / "cats_dogs_classifier.cyxgraph",
        root / "mnist_mlp.cyxgraph",
        root / "review_sentiment_classifier.cyxgraph",
        root / "speech_command_classifier.cyxgraph",
        root / "timeseries" / "airline_passengers_dense.cyxgraph",
    };
    for (const auto& path : graphs) {
        std::vector<gui::MLNode> nodes;
        std::vector<gui::NodeLink> links;
        const std::string name = path.filename().string();
        try {
            if (!LoadTemplate(path, nodes, links)) {
                Check(false, name + ": not loaded");
                continue;
            }
        } catch (const std::exception& e) {
            Check(false, name + ": not loaded: " + e.what());
            continue;
        }
        // The data is not loaded here; everything else must hold.
        cyxwiz::TrainingConfiguration config;
        try {
            config = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true);
        } catch (const std::exception& e) {
            Check(false, name + ": compile threw: " + e.what());
            continue;
        }
        for (const auto& issue : config.issues) {
            Check(issue.level != cyxwiz::IssueLevel::Error,
                  name + ": [" + issue.node_name + "] " + issue.message + " " + issue.error_code);
        }
        if (config.is_valid) std::cout << name << ": compiles (" << config.layers.size() << " layers)\n";
    }
    // Each starter names a sample that is in the repo, by a repo-relative path,
    // so it trains right after it opens (owner 2026-11-17: small samples in the
    // repo).
    const fs::path repo = FindRepoRoot();
    for (const char* starter : {"cats_dogs_classifier.cyxgraph", "mnist_mlp.cyxgraph",
                                "review_sentiment_classifier.cyxgraph", "speech_command_classifier.cyxgraph",
                                "audio/test_07_mfcc_statistics_pooling.cyxgraph",
                                "audio/test_08_mel_conv1d_cnn.cyxgraph", "audio/test_09_mfcc_tdnn.cyxgraph",
                                "audio/test_10_mfcc_deltas.cyxgraph", "audio/test_11_raw_waveform_m5.cyxgraph",
                                "audio/test_12_pcen_frame_values.cyxgraph", "audio/test_13_voice_activity.cyxgraph",
                                "audio/test_14_noise_and_rooms.cyxgraph",
                                "branching/text_cnn_word_order.cyxgraph",
                                "timeseries/airline_passengers_dense.cyxgraph"}) {
        std::ifstream in(root / starter);
        const json document = json::parse(in);
        size_t inputs = 0;
        for (const auto& node : document.at("template").at("nodes")) {
            if (node.value("type", "") != "DataInput") continue;
            ++inputs;
            const json params = node.value("params", json::object());
            const std::string sample = params.value("folder_path", params.value("file_path", std::string()));
            Check(!sample.empty() && fs::path(sample).is_relative(),
                  std::string(starter) + ": names no repo-relative sample");
            Check(!sample.empty() && fs::exists(repo / sample), std::string(starter) + ": sample missing: " + sample);
        }
        Check(inputs > 0, std::string(starter) + ": has no Data Input");
    }
    CheckLossAgainstLastActivation(repo);
    TrainAudioExamples(repo);
    TrainWordOrderExample(repo);
    if (failures > 0) return 1;
    std::cout << "example graphs compile\n";
    return 0;
}
