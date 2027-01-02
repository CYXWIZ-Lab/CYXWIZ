// The matching pairs examples do what their README says, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (TOFIX222):
// examples/cyxgraph/matching_pairs, a text encoder and a sound encoder on
// examples/datasets/tiny_speech, once with the Softmax and once with the Sigmoid
// form.
//
//   - Both graphs compile with nothing to report, and differ only in the
//     settings of their Paired Embeddings.
//   - Their split gives 36 Test rows, and length alone finds there what the
//     README says.
//   - A short run of each lowers the loss and is judged by its mean recall.
//
//   test_matching_pairs_example                  the checks
//   test_matching_pairs_example --measure [GRAPH.cyxgraph ...] [--data SET]
//       [--set "NODE.SETTING=VALUE" ...] [SEED ...]
//
// --measure trains the graph files, the two of the example unless named, and
// prints the figures of the README as a table: a row for each start and seed (7,
// 1 and 2 unless given). A Sigmoid graph starts from the bias it holds and once
// more from -ln(batch size - 1), the bias at which a model that knows nothing
// says "one of the batch". SET is another table with the same columns: its file, its
// folder (with utterances.csv) or its folder's name in examples/datasets
// (ljspeech). --set changes one setting in every graph that has the node, as
// typing it in Properties would ("Data Loader.batch_size=64"). The prepared
// recordings and the checkpoints go to the temp folder: with a large set, point
// TMP (TMPDIR) at a disk with room.

#include "matching_pairs_run_test_util.h"
#include "oracle/train_oracle_support.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/graph_document.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_importer.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/pair_recall_collector.h"
#include "../src/core/run_pins.h"
#include "../src/core/sample_split.h"
#include "../src/core/sound_reader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
namespace runs = cyxwiz::test::pair_runs;
using T = gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const fs::path kRoot = CYXWIZ_SOURCE_ROOT;
const fs::path kFolder = kRoot / "examples" / "cyxgraph" / "matching_pairs";
const std::array<const char*, 2> kForms = {"softmax", "sigmoid"};

fs::path GraphOf(const std::string& form) { return kFolder / ("matching_pairs_" + form + ".cyxgraph"); }

std::string Fixed(double value, int decimals) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    return text;
}

std::string Percent(double share) { return Fixed(100.0 * share, 1); }

// --- The graphs -------------------------------------------------------------

struct Setting {
    std::string node, key, value;
};

struct Example {
    cyxwiz::GraphDocument graph;
    std::shared_ptr<arrow::Table> table;  // the one its Data Input names
};

// The one node of a type; `Graph` is a GraphDocument, const or not.
template <class Graph>
auto& Only(Graph& graph, T type, const std::string& what) {
    decltype(&graph.nodes.front()) found = nullptr;
    for (auto& node : graph.nodes) {
        if (node.type != type) continue;
        if (found) throw std::runtime_error("the graph has two " + what + " nodes");
        found = &node;
    }
    if (!found) throw std::runtime_error("the graph has no " + what);
    return *found;
}

// A setting the node has: a slip of the pen must not measure the graph unchanged.
bool HasSetting(const gui::MLNode& node, const std::string& key) {
    if (node.parameters.count(key)) return true;
    const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(node.type);
    return metadata && std::any_of(metadata->parameters.begin(), metadata->parameters.end(),
                                   [&key](const auto& parameter) { return parameter.name == key; });
}

// The table of the set `--data` names.
fs::path TableOf(const std::string& set) {
    for (fs::path path : {cyxwiz::PathFromText(set), kRoot / "examples" / "datasets" / cyxwiz::PathFromText(set)}) {
        if (fs::is_directory(path)) path /= "utterances.csv";
        if (fs::is_regular_file(path)) return fs::absolute(path);
    }
    throw std::runtime_error("'" + set + "' is no table, no folder with utterances.csv and no set of examples/datasets");
}

// A graph file with `settings` put in and its table, or the one in `table`,
// loaded as the Studio does.
Example Open(const fs::path& file, const std::vector<Setting>& settings = {}, const fs::path& table = {}) {
    Example example;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(cyxwiz::test::ReadText(file), example.graph, error))
        throw std::runtime_error(cyxwiz::PathText(file) + " does not load: " + error);
    gui::MLNode& input = Only(example.graph, T::DataInput, "Data Input");
    if (!table.empty()) {
        input.parameters["file_path"] = cyxwiz::PathText(table);
        input.parameters["dataset_name"] = cyxwiz::PathText(table.parent_path().filename());
    }
    for (const Setting& setting : settings) {
        const auto node = std::find_if(example.graph.nodes.begin(), example.graph.nodes.end(),
                                       [&setting](const gui::MLNode& n) { return n.name == setting.node; });
        if (node == example.graph.nodes.end() || !HasSetting(*node, setting.key))
            throw std::runtime_error(cyxwiz::PathText(file) + " has no '" + setting.node + "' with a setting '" +
                                     setting.key + "'");
        node->parameters[setting.key] = setting.value;
    }
    example.table = cyxwiz::test::LoadTableOf(input, kRoot);
    return example;
}

// The compiled graph; every issue but an Info is a failure.
cyxwiz::TrainingConfiguration CompileExample(const Example& example, const std::string& name) {
    const auto config = cyxwiz::GraphCompiler{}.Compile(example.graph.nodes, example.graph.links, false);
    std::string issues;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) issues += "[" + issue.node_name + "] " + issue.message + "; ";
    Check(config.is_valid && issues.empty(), name + " compiles, nothing to report " + issues);
    return config;
}

cyxwiz::SampleSplitParts PartsOf(const Example& example, const cyxwiz::TrainingConfiguration& config) {
    cyxwiz::SampleSplitParts parts;
    const std::vector<int8_t> of_row = cyxwiz::RunRowParts(config, example.table, "");
    for (size_t row = 0; row < of_row.size(); ++row) {
        if (of_row[row] < 0 || of_row[row] > 2) continue;
        (of_row[row] == 0 ? parts.train : of_row[row] == 1 ? parts.val : parts.test).push_back(row);
    }
    return parts;
}

// Each row's text and the seconds of its sound.
struct Spoken {
    std::vector<std::string> texts;
    std::vector<double> seconds;
};
Spoken SpokenIn(const Example& example, const cyxwiz::TrainingConfiguration& config) {
    const auto& pins = config.loader_pins;
    const auto pin = [&](const char* type) {
        return std::find_if(pins.pins.begin(), pins.pins.end(), [type](const cyxwiz::DataPin& p) { return p.type == type; })->columns.at(0);
    };
    const auto named = example.table->GetColumnByName(pin(cyxwiz::kSoundType)), said = example.table->GetColumnByName(pin(cyxwiz::kTextType));
    const auto sounds = cyxwiz::SoundsOfColumn(named, pins.folder, 0);
    Spoken spoken;
    for (int64_t row = 0; row < example.table->num_rows(); ++row) {
        spoken.texts.push_back((*said->GetScalar(row))->ToString());
        const auto* sound = sounds->Of(static_cast<size_t>(row));
        spoken.seconds.push_back(sound ? sound->Seconds() : 0.0);
    }
    return spoken;
}

// --- What length alone finds ------------------------------------------------

using Recalls = std::array<double, 6>;  // text -> audio @1, @5, @10, audio -> text @1, @5, @10

double Mean(const Recalls& recalls) { return std::accumulate(recalls.begin(), recalls.end(), 0.0) / recalls.size(); }

size_t Characters(const std::string& utf8) {
    return static_cast<size_t>(std::count_if(utf8.begin(), utf8.end(), [](char c) { return (c & 0xC0) != 0x80; }));
}

// The chance that one of the `own` rows among `equal` ones, in an order drawn at
// random after `closer` other rows, is among the first `k`.
double FoundAmongFirst(size_t closer, size_t equal, size_t own, size_t k) {
    double missed = 1.0;
    for (size_t place = closer, drawn = 0; place < k && drawn < equal; ++place, ++drawn)
        missed *= equal - drawn <= own
                      ? 0.0
                      : static_cast<double>(equal - drawn - own) / static_cast<double>(equal - drawn);
    return 1.0 - missed;
}

// The recall over the Test part of a search that reads nothing but lengths: the
// seconds a text of so many characters takes, a straight line through the Train
// rows, against the seconds each recording has; the nearest first.
Recalls LengthCue(const Spoken& spoken, const cyxwiz::SampleSplitParts& parts) {
    double n = 0.0, x = 0.0, y = 0.0, xx = 0.0, xy = 0.0;
    for (const size_t row : parts.train) {
        const double characters = static_cast<double>(Characters(spoken.texts[row])), seconds = spoken.seconds[row];
        n += 1.0;
        x += characters;
        y += seconds;
        xx += characters * characters;
        xy += characters * seconds;
    }
    const double spread = n * xx - x * x;
    const double slope = spread > 0.0 ? (n * xy - x * y) / spread : 0.0;
    const double start = n > 0.0 ? (y - slope * x) / n : 0.0;

    const std::vector<size_t>& test = parts.test;
    std::vector<double> told, heard;  // the seconds a text tells, and those its recording has
    for (const size_t row : test) {
        told.push_back(start + slope * static_cast<double>(Characters(spoken.texts[row])));
        heard.push_back(spoken.seconds[row]);
    }
    Recalls recalls{};
    for (size_t way = 0; way < 2; ++way) {
        const std::vector<double>& asks = way == 0 ? told : heard;
        const std::vector<double>& answers = way == 0 ? heard : told;
        for (size_t asking = 0; asking < test.size(); ++asking) {
            const auto is_own = [&](size_t row) { return spoken.texts[test[row]] == spoken.texts[test[asking]]; };
            double nearest = -1.0;
            for (size_t row = 0; row < test.size(); ++row) {
                const double off = std::fabs(asks[asking] - answers[row]);
                if (is_own(row) && (nearest < 0.0 || off < nearest)) nearest = off;
            }
            size_t closer = 0, equal = 0, own = 0;
            for (size_t row = 0; row < test.size(); ++row) {
                const double off = std::fabs(asks[asking] - answers[row]);
                if (std::fabs(off - nearest) <= 1e-9) {
                    ++equal;
                    if (is_own(row)) ++own;
                } else if (off < nearest) {
                    ++closer;
                }
            }
            for (size_t k = 0; k < cyxwiz::PairRecallCollector::kFirstRows.size(); ++k)
                recalls[3 * way + k] += FoundAmongFirst(closer, equal, own, cyxwiz::PairRecallCollector::kFirstRows[k]) /
                                        static_cast<double>(test.size());
        }
    }
    return recalls;
}

size_t Numbers(const runs::Run& run) {
    size_t numbers = 0;
    for (const auto& [name, values] : run.weights) numbers += values.size();
    return numbers;
}

// --- The checks -------------------------------------------------------------

// Same nodes, links and settings, but for those of the Paired Embeddings.
void TestOnlyTheFormDiffers(const cyxwiz::GraphDocument& softmax, const cyxwiz::GraphDocument& sigmoid) {
    std::puts("the two graphs side by side");
    const auto links = [](const cyxwiz::GraphDocument& graph) {
        std::set<std::array<int, 4>> all;
        for (const auto& link : graph.links) all.insert({link.from_node, link.from_pin, link.to_node, link.to_pin});
        return all;
    };
    std::string differs;
    if (links(softmax) != links(sigmoid)) differs += "the links; ";
    if (softmax.nodes.size() != sigmoid.nodes.size()) differs += "the number of nodes; ";
    for (size_t i = 0; i < std::min(softmax.nodes.size(), sigmoid.nodes.size()); ++i) {
        const gui::MLNode &a = softmax.nodes[i], &b = sigmoid.nodes[i];
        if (a.id != b.id || a.type != b.type || a.name != b.name) differs += "'" + a.name + "' and '" + b.name + "'; ";
        else if (a.type != T::PairedEmbeddings && a.parameters != b.parameters) differs += "'" + a.name + "'; ";
    }
    Check(differs.empty(), "they differ in nothing but the Paired Embeddings " + differs);
    for (const auto* graph : {&softmax, &sigmoid}) {
        const std::string form = graph == &softmax ? kForms[0] : kForms[1];
        const auto& pairs = Only(*graph, T::PairedEmbeddings, "Paired Embeddings");
        Check(pairs.parameters.at("form") == form, "one has the form " + form);
    }
}

// README.md's "What to expect": the rows of Test and what length finds there.
void TestLengthCue(const Example& example, const cyxwiz::TrainingConfiguration& config) {
    std::puts("what length alone finds");
    const auto parts = PartsOf(example, config);
    Check(parts.train.size() == 288 && parts.val.size() == 36 && parts.test.size() == 36,
          "288 recordings to train on, 36 for Validation and 36 for Test");
    const Recalls cue = LengthCue(SpokenIn(example, config), parts), said = {0.097, 0.280, 0.458, 0.094, 0.431, 0.573};
    std::string words;
    bool same = std::fabs(Mean(cue) - 0.322) < 0.0006;
    for (size_t i = 0; i < cue.size(); ++i) {
        words += Percent(cue[i]) + (i + 1 < cue.size() ? " / " : " %");
        same = same && std::fabs(cue[i] - said[i]) < 0.0006;
    }
    Check(same, "length finds what the README says: " + words + ", mean " + Percent(Mean(cue)) + " %");
}

// The trained graph as a package, opened by an Engine that has not loaded the
// recordings: nothing says there how long a text or a recording is.
void TestPackage(const runs::Run& run, const std::string& form, const fs::path& folder) {
    const fs::path package = folder / "model.cyxmodel";
    const auto exported = cyxwiz::ModelExporter{}.ExportCyxModel(*run.model, nullptr, &run.metrics,
                                                                 cyxwiz::test::ReadText(GraphOf(form)), package.string(),
                                                                 cyxwiz::ExportOptions{});
    const std::string& dataset = run.trained->config.dataset_name;
    std::shared_ptr<cyxwiz::IExecutableModel> opened;
    const auto result = [&] {
        const cyxwiz::test::UnloadedTable unloaded(dataset);
        return cyxwiz::ModelImporter{}.ImportExecutableModel(package.string(), opened, cyxwiz::ImportOptions{});
    }();
    Check(exported.success && result.success && opened && runs::WeightsOf(*opened) == run.weights,
          "a package of it opens without its recordings, every weight as trained " + exported.error_message +
              result.error_message);
}

void TestShortRun(cyxwiz::TrainingConfiguration config, const std::string& form, const fs::path& folder) {
    std::puts(("a short run, " + form).c_str());
    config.epochs = 6;
    const runs::Run run = runs::TrainAsConfigured(config, folder);
    Check(run.Completed() && run.metrics.loss_history.size() == 6, "it runs 6 epochs (" + run.Status() + ")");
    if (!run.Completed() || run.metrics.loss_history.empty()) return;
    const std::vector<float>& train = run.metrics.loss_history;
    const std::vector<float>& validation = run.metrics.val_loss_history;
    const auto ends = [](const std::vector<float>& losses) {
        return losses.empty() ? std::string("none") : Fixed(losses.front(), 3) + " to " + Fixed(losses.back(), 3);
    };
    Check(train.back() < train.front(), "the training loss falls: " + ends(train));
    Check(validation.size() == 6 && validation.back() < validation.front(), "so does Validation's: " + ends(validation));
    const size_t numbers = Numbers(run);
    Check(numbers == (form == "sigmoid" ? 58178u : 58177u), std::to_string(numbers) + " numbers trained");

    const auto& test = run.metrics.test_measure;
    const auto* chance = test.Figure("chance");
    Check(run.metrics.measure && run.metrics.measure->key == cyxwiz::kMeanRecallKey && run.metrics.best_val_measure &&
              run.metrics.best_measure_epoch >= 1 && test.value && test.Count("rows") == 36 && test.Count("items") == 36,
          "the best epoch goes by the mean recall, and Test has one over 36 different texts: " + test.text);
    Check(chance && std::fabs(chance->value - 16.0 / 108.0) < 1e-6, "luck gives 14.8 % there");
    TestPackage(run, form, folder);
}

void RunChecks(const fs::path& work) {
    std::array<Example, 2> examples;
    std::array<cyxwiz::TrainingConfiguration, 2> configs;
    for (size_t i = 0; i < kForms.size(); ++i) {
        std::puts((std::string("the ") + kForms[i] + " graph").c_str());
        examples[i] = Open(GraphOf(kForms[i]));
        const auto& path = Only(examples[i].graph, T::DataInput, "Data Input").parameters.at("file_path");
        Check(cyxwiz::PathFromText(path).is_relative() && examples[i].table->num_rows() == 360,
              "its Data Input names a file of the repository, 360 recordings");
        configs[i] = CompileExample(examples[i], kForms[i]);
    }
    TestOnlyTheFormDiffers(examples[0].graph, examples[1].graph);
    if (failures) return;
    TestLengthCue(examples[0], configs[0]);
    for (size_t i = 0; i < kForms.size(); ++i) TestShortRun(configs[i], kForms[i], work / kForms[i]);
}

// --- Measuring --------------------------------------------------------------

struct Request {
    std::vector<fs::path> graphs;
    std::vector<Setting> settings;
    std::vector<int> seeds;
    fs::path table;  // empty: the graphs' own
};

Request ReadRequest(const std::vector<std::string>& words) {
    Request request;
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& word = words[i];
        if (word == "--data" || word == "--set") {
            if (++i == words.size()) throw std::runtime_error(word + " needs a value");
            if (word == "--data") {
                request.table = TableOf(words[i]);
                continue;
            }
            // A node's name may hold a point, a setting's does not.
            const size_t equals = words[i].find('=');
            const size_t point = equals == std::string::npos ? equals : words[i].rfind('.', equals);
            if (point == std::string::npos)
                throw std::runtime_error("--set reads \"NODE.SETTING=VALUE\", not " + words[i]);
            request.settings.push_back(
                {words[i].substr(0, point), words[i].substr(point + 1, equals - point - 1), words[i].substr(equals + 1)});
        } else if (!word.empty() && word.find_first_not_of("0123456789") == std::string::npos) {
            request.seeds.push_back(std::stoi(word));
        } else {
            request.graphs.push_back(cyxwiz::PathFromText(word));
        }
    }
    if (request.graphs.empty())
        for (const char* form : kForms) request.graphs.push_back(GraphOf(form));
    if (request.seeds.empty()) request.seeds = {7, 1, 2};
    return request;
}

// The Paired Embeddings' own bias; "" for the Softmax form, which has none.
std::string BiasOf(const runs::Weights& weights) {
    const std::string scale = "log_scale";
    for (const auto& [name, values] : weights) {
        if (name.size() < scale.size() || name.compare(name.size() - scale.size(), scale.size(), scale) != 0) continue;
        const auto bias = weights.find(name.substr(0, name.size() - scale.size()) + "bias");
        return bias == weights.end() ? std::string() : Fixed(bias->second.at(0), 2);
    }
    return {};
}

struct Measured {
    std::string row;  // of the table; empty, and a failure, for a run that did not end
    size_t numbers = 0;
    std::string test;  // Test's rows and what luck gives there
};

Measured MeasureRun(cyxwiz::TrainingConfiguration config, const std::string& start, int seed, const fs::path& folder) {
    config.model_seed = config.dataloader_seed = seed;
    const runs::Run run = runs::TrainAsConfigured(config, folder);
    const auto& m = run.metrics;
    const std::string name = start + ", seed " + std::to_string(seed);
    const bool whole = run.error.empty() && (m.terminal_status == "completed" || m.terminal_status == "early_stopped");
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(whole && device.empty(), name + " trains on the test device (" + run.Status() + ") " + device);
    if (!whole) return {};
    Check(m.best_val_measure && m.test_measure.value && m.active_model_provenance == "restored_best_checkpoint",
          name + ": Test is read with the best epoch's weights: " + m.test_measure.text);
    if (!m.best_val_measure || !m.test_measure.value) return {};
    std::string row = "| " + start + " | " + std::to_string(seed) + " | " + Percent(*m.test_measure.value);
    for (const char* way : {"a_to_b_at_", "b_to_a_at_"})
        for (const size_t k : cyxwiz::PairRecallCollector::kFirstRows) {
            const auto* figure = m.test_measure.Figure(way + std::to_string(k));
            row += " | " + (figure ? Percent(figure->value) : std::string("none"));
        }
    const double seconds = std::accumulate(run.epoch_seconds.begin(), run.epoch_seconds.end(), 0.0);
    const std::string bias = BiasOf(run.weights);
    row += " | " + Percent(*m.best_val_measure) + " | " + std::to_string(m.best_measure_epoch) + " of " +
           std::to_string(run.epoch_seconds.size()) + " | " + Fixed(std::exp(runs::One(run.weights, "log_scale")), 2) +
           " | " + (bias.empty() ? "none" : bias) + " | " +
           Fixed(seconds / static_cast<double>(std::max<size_t>(run.epoch_seconds.size(), 1)), 2) + " |";
    return {row, Numbers(run), m.test_measure.detail};
}

void Measure(const Request& request, const fs::path& work) {
    struct Start {
        std::string name;
        Example example;
        cyxwiz::TrainingConfiguration config;
        Measured last;
    };
    std::vector<Start> starts;
    const auto add = [&starts](Example example, const std::string& file) {
        const auto& settings = Only(example.graph, T::PairedEmbeddings, "Paired Embeddings").parameters;
        const bool sigmoid = settings.at("form") == "sigmoid";
        const std::string name = sigmoid ? "Sigmoid, bias from " + settings.at("start_bias") : std::string("Softmax");
        auto config = CompileExample(example, file + ", " + name);
        if (!config.is_valid) throw std::runtime_error(file + " does not compile");
        starts.push_back({name, std::move(example), std::move(config), {}});
        return sigmoid;
    };
    for (const fs::path& file : request.graphs) {
        const Example example = Open(file, request.settings, request.table);
        const std::string name = cyxwiz::PathText(file.filename());
        if (!add(example, name) || starts.back().config.batch_size < 3) continue;
        Example level = example;
        Only(level.graph, T::PairedEmbeddings, "Paired Embeddings").parameters["start_bias"] =
            Fixed(-std::log(starts.back().config.batch_size - 1.0), 3);
        add(level, name);
    }

    std::vector<std::string> table = {
        "| Start | Seed | Mean recall | A to B @1 | @5 | @10 | B to A @1 | @5 | @10 | Validation | Best epoch | Scale "
        "| Bias | Seconds an epoch |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"};
    for (size_t s = 0; s < starts.size(); ++s)
        for (const int seed : request.seeds) {
            const fs::path folder = work / ("start" + std::to_string(s) + "_seed" + std::to_string(seed));
            const Measured run = MeasureRun(starts[s].config, starts[s].name, seed, folder);
            if (run.row.empty()) continue;
            starts[s].last = run;
            table.push_back(run.row);
            std::printf("%s\n", run.row.c_str());  // a long measurement that is stopped keeps what it has
            std::fflush(stdout);
            std::error_code ec;
            fs::remove_all(folder, ec);
        }

    std::puts("\nRecalls in %, of Test with the weights of the best Validation epoch. A and B: the sides of the Paired "
              "Embeddings. Scale and bias: of those weights.\n");
    for (const std::string& row : table) std::puts(row.c_str());
    std::puts("");
    for (const Start& start : starts) {
        const auto parts = PartsOf(start.example, start.config);
        const Recalls cue = LengthCue(SpokenIn(start.example, start.config), parts);
        std::string words;
        for (size_t i = 0; i < cue.size(); ++i)
            words += (i == 0 ? "" : i == 3 ? ", audio to text " : " / ") + Percent(cue[i]);
        std::printf("%s: %zu numbers trained; %zu / %zu / %zu rows, batches of %d, %d epochs, learning rate %g. "
                    "Test: %s; length alone gives a mean of %s %% (text to audio %s)\n",
                    start.name.c_str(), start.last.numbers, parts.train.size(), parts.val.size(), parts.test.size(),
                    start.config.batch_size, start.config.epochs, static_cast<double>(start.config.learning_rate),
                    start.last.test.c_str(), Percent(Mean(cue)).c_str(), words.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    if (!cyxwiz::test::BeginTrainingOracleTest("test_matching_pairs_example")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path work =
        fs::temp_directory_path() / ("cyxwiz_pairs_example_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        if (!arguments.empty() && arguments[0] == "--measure") {
            Measure(ReadRequest({arguments.begin() + 1, arguments.end()}), work);
        } else if (!arguments.empty()) {
            throw std::runtime_error("unknown word " + arguments[0] + ": see the top of test_matching_pairs_example.cpp");
        } else {
            RunChecks(work);
            const std::string device = cyxwiz::test::TrainingDeviceProblem();
            Check(device.empty(), "every run stayed on the test device " + device);
        }
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(work, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
