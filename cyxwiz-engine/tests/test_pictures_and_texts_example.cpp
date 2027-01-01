// The example of pictures and texts does what its README says, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (TOFIX222):
// examples/cyxgraph/pictures_and_texts, a table whose cells name picture files
// read by a Picture pin beside a Text pin, on examples/datasets/tiny_shapes.
//
//   - The graph compiles with nothing to report, and no picture is in two parts
//     of its split.
//   - A short run finds the picture of a caption, and the caption of a picture,
//     far oftener than luck does.
//
//   test_pictures_and_texts_example                     the checks
//   test_pictures_and_texts_example --measure [SEED ...]   the graph as it is,
//       from each seed (7, 1 and 2 unless given): the figures of the README

#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_document.h"
#include "../src/core/pair_recall_collector.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using T = gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("%s %s\n", condition ? "[PASS]" : "[FAIL]", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const fs::path kRoot = CYXWIZ_SOURCE_ROOT;

std::string Percent(double share) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", 100.0 * share);
    return text;
}

// The graph file, its table loaded as its Data Input's Apply loads it.
cyxwiz::GraphDocument Open() {
    cyxwiz::GraphDocument graph;
    std::string error;
    const fs::path file = kRoot / "examples" / "cyxgraph" / "pictures_and_texts" / "pictures_and_texts.cyxgraph";
    if (!cyxwiz::ParseGraphDocument(cyxwiz::test::ReadText(file), graph, error)) throw std::runtime_error("the graph does not load: " + error);
    for (auto& node : graph.nodes) {
        if (node.type != T::DataInput) continue;
        const fs::path table = cyxwiz::PathFromText(node.parameters.at("file_path"));
        Check(table.is_relative() && fs::is_regular_file(kRoot / table), "its Data Input names a file of the repository");
        if (cyxwiz::DataRegistry::Instance().LoadTabularCSV(cyxwiz::PathText(kRoot / table), node.parameters.at("dataset_name")) !=
            cyxwiz::DataRegistry::TabularLoadBackend::InMemory)
            throw std::runtime_error("the table does not load");
        node.parameters["data_loaded"] = "true";
    }
    return graph;
}

struct Run {
    cyxwiz::TrainingMetrics metrics;
    std::vector<double> epoch_seconds;
    size_t numbers = 0;
    std::string error;
};

Run Train(cyxwiz::TrainingConfiguration config, const fs::path& folder) {
    Run run;
    cyxwiz::RunDatasets data;
    data.arrow = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(name); };
    const auto recipe = cyxwiz::ResolveRun(config, data);
    run.error = recipe.error;
    const auto executor = recipe.make ? recipe.make(config, config.batch_size, run.error) : nullptr;
    if (!executor) return run;
    executor->SetRunFolder(folder);
    try {
        executor->Train(config.epochs, config.batch_size, {},
                        [&](int, float, float, float, float, float seconds) { run.epoch_seconds.push_back(seconds); });
    } catch (const std::exception& e) {
        run.error = e.what();
    }
    run.metrics = executor->GetMetrics();
    if (run.metrics.terminal_status != "completed" && run.error.empty()) run.error = run.metrics.terminal_status + ": " + run.metrics.status_message;
    if (const auto model = executor->ReleaseModel())
        for (const auto& [name, tensor] : model->GetParameters()) run.numbers += tensor.NumElements();
    return run;
}

// Test's recall among the first `k`, of texts that look for their picture or of
// pictures that look for a caption.
double Recall(const Run& run, const char* way, size_t k) {
    const auto* figure = run.metrics.test_measure.Figure(way + std::to_string(k));
    return figure ? figure->value : 0.0;
}

// The pictures whose rows lie in several parts of the split, and the pictures.
std::pair<size_t, size_t> SharedPictures(const cyxwiz::TrainingConfiguration& config) {
    const auto table = cyxwiz::DataRegistry::Instance().GetArrowDataset(config.dataset_name)->GetArrowTable();
    const std::vector<int8_t> parts = cyxwiz::RunRowParts(config, table, "");
    std::map<std::string, std::set<int>> seen;
    const auto files = table->GetColumnByName("file");
    for (int64_t row = 0; row < table->num_rows(); ++row) seen[files->GetScalar(row).ValueOrDie()->ToString()].insert(parts[static_cast<size_t>(row)]);
    return {static_cast<size_t>(std::count_if(seen.begin(), seen.end(), [](const auto& of) { return of.second.size() > 1; })), seen.size()};
}

void RunChecks(const fs::path& work) {
    const auto graph = Open();
    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    std::string issues;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) issues += " [" + issue.node_name + "] " + issue.message;
    Check(config.is_valid && issues.empty(), "it compiles, nothing to report" + issues);
    if (!config.is_valid) return;
    Check(config.fields.at(0).sample_shape == std::vector<size_t>{28, 28, 3}, "a picture is 28 x 28 after its steps");
    const auto [shared, pictures] = SharedPictures(config);
    Check(pictures == 200 && shared == 0, "no picture of the 200 is in two parts of the split");

    config.epochs = 12;
    const Run run = Train(config, work);
    Check(run.error.empty(), "12 epochs run " + run.error);
    const auto* luck = run.metrics.test_measure.Figure("chance");
    if (!luck) return Check(false, "Test has a mean recall");
    std::printf("       %zu numbers, Test: %s\n", run.numbers, run.metrics.test_measure.text.c_str());
    Check(run.metrics.loss_history.back() < 0.5f * run.metrics.loss_history.front(), "the training loss halves");
    for (const auto& [way, words] : {std::pair{"a_to_b_at_", "a caption finds its picture"}, std::pair{"b_to_a_at_", "a picture finds its caption"}}) {
        const double first = Recall(run, way, 1), five = Recall(run, way, 5);
        Check(first > 0.3 && five > 0.7, std::string(words) + " first of the 40 Test rows in " + Percent(first) + " % and among five in " + Percent(five) +
                                             " %; luck gives a mean recall of " + Percent(luck->value) + " %");
    }
}

void Measure(const std::vector<int>& seeds, const fs::path& work) {
    const auto graph = Open();
    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    if (!config.is_valid) throw std::runtime_error("the graph does not compile");
    for (const int seed : seeds) {
        config.model_seed = config.dataloader_seed = seed;
        const Run run = Train(config, work / std::to_string(seed));
        Check(run.error.empty() && run.metrics.test_measure.value, "seed " + std::to_string(seed) + " " + run.error);
        if (!run.metrics.test_measure.value) continue;
        std::string row = "| " + std::to_string(seed) + " | " + Percent(*run.metrics.test_measure.value) + " %";
        for (const char* way : {"a_to_b_at_", "b_to_a_at_"}) {
            row += " |";
            for (const size_t k : cyxwiz::PairRecallCollector::kFirstRows) row += (k == 1 ? " " : " / ") + Percent(Recall(run, way, k));
            row += " %";
        }
        const double seconds = std::accumulate(run.epoch_seconds.begin(), run.epoch_seconds.end(), 0.0);
        std::printf("%s | %d | %.1f s in all, %zu numbers; %s\n", row.c_str(), run.metrics.best_measure_epoch, seconds, run.numbers,
                    run.metrics.test_measure.detail.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_pictures_and_texts_example")) return 1;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_pictures_example_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        std::vector<int> seeds;
        for (int i = 2; i < argc; ++i) seeds.push_back(std::stoi(argv[i]));
        if (argc > 1 && std::string(argv[1]) == "--measure") Measure(seeds.empty() ? std::vector<int>{7, 1, 2} : seeds, work);
        else RunChecks(work);
        const std::string device = cyxwiz::test::TrainingDeviceProblem();
        Check(device.empty(), "every run stayed on the test device " + device);
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(work, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
