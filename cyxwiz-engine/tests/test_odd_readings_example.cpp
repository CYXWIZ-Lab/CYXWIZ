// The example of odd readings does what its README says, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (TOFIX222): examples/cyxgraph/odd_readings,
// a model that learns to give back the normal rows of a table, on
// examples/datasets/tiny_pump_readings.csv.
//
//   - The graph compiles with nothing to report and no label: the column that
//     says which rows are odd stays out of the model.
//   - A short run puts the odd rows of Test on top by their error, far oftener
//     than luck or the largest single reading does.
//
//   test_odd_readings_example                     the checks
//   test_odd_readings_example --measure [SEED ...]   the graph as it is, from
//       each seed (7, 1 and 2 unless given): the figures of the README

#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_document.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_resolver.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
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
constexpr int64_t kTrainRows = 1400;
constexpr const char* kSensors[] = {"current", "flow", "pressure", "vibration", "bearing", "casing"};

// The graph file, its table loaded as its Data Input's Apply loads it.
cyxwiz::GraphDocument Open() {
    cyxwiz::GraphDocument graph;
    std::string error;
    const fs::path file = kRoot / "examples" / "cyxgraph" / "odd_readings" / "odd_readings.cyxgraph";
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

// What a run says of the Test rows: how far the model is from each, by its row
// of the table.
struct Run {
    cyxwiz::TrainingMetrics metrics;
    cyxwiz::TestingMetrics test;
    double seconds = 0.0;
    size_t numbers = 0;
    std::string error;
};

Run Train(const cyxwiz::TrainingConfiguration& config, const fs::path& folder) {
    Run run;
    cyxwiz::RunDatasets data;
    data.arrow = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(name); };
    const auto recipe = cyxwiz::ResolveRun(config, data);
    run.error = recipe.error;
    const auto executor = recipe.make ? recipe.make(config, config.batch_size, run.error) : nullptr;
    if (!executor) return run;
    executor->SetRunFolder(folder);
    try {
        executor->Train(config.epochs, config.batch_size, {}, [&](int, float, float, float, float, float seconds) { run.seconds += seconds; });
        run.metrics = executor->GetMetrics();
        const std::shared_ptr<cyxwiz::IExecutableModel> model = executor->ReleaseModel();
        if (run.metrics.terminal_status != "completed" || !model) {
            run.error = run.metrics.terminal_status + ": " + run.metrics.status_message;
            return run;
        }
        for (const auto& [name, tensor] : model->GetParameters()) run.numbers += tensor.NumElements();
        // Run Test scales the rows as the run did.
        cyxwiz::TrainingConfiguration tested = config;
        run.error = cyxwiz::TakeTrainedNormalization(executor->GetConfig().preprocessing, tested.preprocessing);
        if (!run.error.empty()) return run;
        cyxwiz::TestExecutor tester(tested, recipe.make_test);
        tester.SetModel(model);
        tester.SetTrainedRun({executor->GetConfig(), executor->GetLabelPolicy()});
        tester.Test(config.batch_size);
        run.test = tester.GetMetrics();
        if (!run.test.is_complete) run.error = run.test.status_message;
    } catch (const std::exception& e) {
        run.error = e.what();
    }
    return run;
}

std::shared_ptr<arrow::Table> Readings() { return cyxwiz::DataRegistry::Instance().GetArrowDataset("tiny_pump_readings")->GetArrowTable(); }
bool Odd(const arrow::Table& table, int64_t row) { return table.GetColumnByName("state")->GetScalar(row).ValueOrDie()->ToString() == "odd"; }

// Of the `first` rows with the largest `error`, how many are odd.
int OddAmong(const std::vector<double>& error, const std::vector<int64_t>& rows, size_t first) {
    std::vector<size_t> order(error.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return error[a] > error[b]; });
    const auto table = Readings();
    return static_cast<int>(std::count_if(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(std::min(first, order.size())), [&](size_t at) { return Odd(*table, rows[at]); }));
}

// The plain way: how far the most unusual single reading of a row is from its
// sensor's mean, in the spread of the Train rows.
std::vector<double> LargestReading(const std::vector<int64_t>& rows) {
    const auto table = Readings();
    std::vector<double> largest(rows.size(), 0.0);
    for (const char* sensor : kSensors) {
        const auto column = table->GetColumnByName(sensor);
        const auto value = [&column](int64_t row) { return std::stod(column->GetScalar(row).ValueOrDie()->ToString()); };
        double sum = 0.0, squares = 0.0;
        for (int64_t row = 0; row < kTrainRows; ++row) sum += value(row), squares += value(row) * value(row);
        const double mean = sum / kTrainRows, spread = std::sqrt(squares / kTrainRows - mean * mean);
        for (size_t i = 0; i < rows.size(); ++i) largest[i] = std::max(largest[i], std::abs(value(rows[i]) - mean) / spread);
    }
    return largest;
}

void RunChecks(const fs::path& work) {
    const auto graph = Open();
    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    std::string issues;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) issues += " [" + issue.node_name + "] " + issue.message;
    Check(config.is_valid && issues.empty(), "it compiles, nothing to report" + issues);
    if (!config.is_valid) return;
    Check(config.target.origin == cyxwiz::TargetOrigin::Input && config.input_shape == std::vector<size_t>{6}, "the model reads the six sensors and learns them; `state` stays out");

    config.epochs = 20;
    const Run run = Train(config, work);
    const std::vector<double> errors(run.test.row_errors.begin(), run.test.row_errors.end());
    Check(run.error.empty() && errors.size() == 400 && run.test.row_ids.size() == 400, "20 epochs run, and Run Test gives each of the 400 Test rows an error " + run.error);
    if (errors.size() != 400 || run.test.row_ids.size() != 400) return;
    Check(run.metrics.loss_history.back() < 0.1f * run.metrics.loss_history.front(), "the training loss falls to a tenth");
    const int found = OddAmong(errors, run.test.row_ids, 40), plain = OddAmong(LargestReading(run.test.row_ids), run.test.row_ids, 40);
    Check(OddAmong(errors, run.test.row_ids, 400) == 40, "40 of the Test rows are odd, so luck finds 4 in 40");
    Check(found >= 32 && plain <= 12, std::to_string(found) + " of the 40 rows with the largest error are odd; by the largest single reading " + std::to_string(plain));
}

void Measure(const std::vector<int>& seeds, const fs::path& work) {
    const auto graph = Open();
    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    if (!config.is_valid) throw std::runtime_error("the graph does not compile");
    const auto row = [](const std::string& name, const std::vector<double>& error, const std::vector<int64_t>& rows) {
        std::printf("| %s |", name.c_str());
        for (const size_t first : {10, 20, 40, 60}) std::printf(" %d |", OddAmong(error, rows, first));
    };
    for (const int seed : seeds) {
        config.model_seed = config.dataloader_seed = seed;
        const Run run = Train(config, work / std::to_string(seed));
        Check(run.error.empty(), "seed " + std::to_string(seed) + " " + run.error);
        if (!run.error.empty()) continue;
        if (seed == seeds.front()) {
            row("largest single reading", LargestReading(run.test.row_ids), run.test.row_ids);
            std::printf("\n");
        }
        const std::vector<double> errors(run.test.row_errors.begin(), run.test.row_errors.end());
        row("seed " + std::to_string(seed), errors, run.test.row_ids);
        double normal = 0.0, odd = 0.0;
        const auto table = Readings();
        for (size_t i = 0; i < errors.size(); ++i) (Odd(*table, run.test.row_ids[i]) ? odd : normal) += errors[i];
        std::printf(" mean error of a normal row %.3f, of an odd one %.3f; Test loss %.5f; %.1f s in all, %zu numbers\n", normal / 360, odd / 40, run.test.test_loss, run.seconds, run.numbers);
        if (seed != seeds.front()) continue;
        std::vector<size_t> order(errors.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return errors[a] > errors[b]; });
        for (size_t i = 0; i < 5; ++i) {
            const int64_t at = run.test.row_ids[order[i]];
            std::printf("| %lld | %.3f |", static_cast<long long>(at), errors[order[i]]);
            for (const char* sensor : kSensors) std::printf(" %s |", table->GetColumnByName(sensor)->GetScalar(at).ValueOrDie()->ToString().c_str());
            std::printf(" %s |\n", Odd(*table, at) ? "odd" : "normal");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_odd_readings_example")) return 1;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_odd_readings_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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
