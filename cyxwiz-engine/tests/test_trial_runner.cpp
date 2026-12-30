// A search trial trains from Train's recipe (TOFIX178 trial runner): the
// graph prepared by Train's launcher, the recipe its dispatch would start,
// then RunTrial with node properties changed. A trial with no changes gives
// the same validation loss as Train for the same seed; a changed learning
// rate gives another; a changed epoch count runs that many; a property that
// is not a training target is refused; cancel stops it; TrainingManager (the
// model in use) is never touched.
#include "../src/core/async_task_manager.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_document.h"
#include "../src/core/training_manager.h"
#include "../src/core/trial_runner.h"
#include "../src/gui/engine_graph_training_dispatch.h"
#include "../src/gui/graph_training_launcher.h"
#include "causal_lm_token_window_fixture.h"
#include "route_qualification_test_fixture.h"

#include <parquet/arrow/reader.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <thread>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

bool WaitFor(const std::function<bool()>& predicate, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    return predicate();
}

std::shared_ptr<arrow::Table> ReadParquet(const fs::path& path) {
    auto input = arrow::io::ReadableFile::Open(path.string());
    if (!input.ok()) return nullptr;
    auto reader = parquet::arrow::OpenFile(*input, arrow::default_memory_pool());
    if (!reader.ok()) return nullptr;
    std::shared_ptr<arrow::Table> table;
    if (!(*reader)->ReadTable(&table).ok()) return nullptr;
    return table;
}

bool Close(float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(a)); }

}  // namespace

int main() {
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_trial_runner";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path parquet = work / "tokens.parquet";
    if (!cyxwiz::test::WriteTokenWindows(root, parquet, 0, 8)) {
        std::cerr << "could not write the Parquet fixture\n";
        return EXIT_FAILURE;
    }
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    constexpr int kEpochs = 3;
    const std::string dataset = "tiny_causal_lm_tokens";
    auto graph = cyxwiz::test::LoadTokenWindowGraph(root);
    for (auto& node : graph["nodes"]) {
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataLoader)) {
            node["parameters"]["epochs"] = std::to_string(kEpochs);
            node["parameters"]["model_seed"] = "52";
            node["parameters"]["checkpoint_dir"] = (work / "train_checkpoints").string();
        }
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataInput)) {
            node["parameters"]["file_path"] = parquet.string();
        }
        if (node.value("type", -1) == static_cast<int>(gui::NodeType::DataSplit)) {
            node["parameters"]["train_ratio"] = "0.6";
            node["parameters"]["val_ratio"] = "0.2";
            node["parameters"]["test_ratio"] = "0.2";
        }
    }

    auto& registry = cyxwiz::DataRegistry::Instance();
    auto table = ReadParquet(parquet);
    Check(table != nullptr && registry.RegisterArrowTable(table, dataset) != nullptr, "dataset applied");

    // The Engine's own store (TOFIX242 2.3b): raw text keeps its table under
    // the same name, yet Train refuses it as raw text instead of training the
    // table; the same kind of table under a plain name trains as a table.
    {
        const std::string text_name = "raw_reviews";
        Check(table != nullptr && registry.RegisterArrowTable(table, text_name) != nullptr, "the text's table applied");
        cyxwiz::DataRegistry::TextDatasetEntry text_entry;
        text_entry.source_path = "reviews.csv";
        registry.RegisterTextDataset(text_name, text_entry);
        cyxwiz::TrainingConfiguration probe;
        probe.dataset_name = text_name;
        const auto refused = gui::GraphTrainingRecipe(registry, probe);
        Check(!refused && refused.error.find("cannot train as raw text") != std::string::npos,
              "a raw text dataset is refused even with a table under its name: " + refused.error);
        probe.dataset_name = dataset;
        const auto table_recipe = gui::GraphTrainingRecipe(registry, probe);
        Check(static_cast<bool>(table_recipe) && table_recipe.task_name == "Training Model (Arrow)",
              "the same kind of table under a plain name trains as a table: " + table_recipe.task_name +
                  table_recipe.error);
        registry.UnregisterTextDataset(text_name);
        registry.UnregisterTabularDataset(text_name);
    }
    // A dataset training cannot place is refused by name, and the Engine's
    // dispatch throws the reason so the launcher shows it instead of a
    // generic failure (TOFIX242 2.3d). The older DatasetHandle map's own
    // refusal cannot be filled in this harness (its loaders are not linked).
    {
        cyxwiz::TrainingConfiguration probe;
        probe.dataset_name = "never_applied_rows";
        const auto refused = gui::GraphTrainingRecipe(registry, probe);
        Check(!refused && refused.error.find("never_applied_rows") != std::string::npos &&
                  refused.error.find("Data Input") != std::string::npos,
              "a dataset that is not loaded is refused, naming it and the Data Input: " + refused.error);
        bool thrown = false;
        try {
            auto& manager = cyxwiz::TrainingManager::Instance();
            const gui::GraphTrainingDispatch dispatch = gui::MakeEngineGraphTrainingDispatch(registry, manager);
            (void)dispatch(probe, 1, 2, std::weak_ptr<cyxwiz::TrainingPlotPanel>{}, nullptr);
        } catch (const std::exception& e) {
            thrown = std::string(e.what()) == refused.error;
        }
        Check(thrown, "the Engine's dispatch reports the refusal instead of a generic failure");
        // Run Test reads its data through the same recipe (TOFIX242 2.3e): a
        // dataset Train refuses gives Run Test no test role and the same
        // reason; a loaded table's recipe has its test part.
        Check(!refused.make_test, "Run Test gets no test role for a dataset Train refuses");
        probe.dataset_name = dataset;
        const auto loaded = gui::GraphTrainingRecipe(registry, probe);
        Check(static_cast<bool>(loaded) && static_cast<bool>(loaded.make_test),
              "Run Test reads a loaded table through the recipe's test role");
    }

    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [&registry](const std::string& name) {
        return registry.GetArrowDataset(name) != nullptr;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(std::move(hooks));

    cyxwiz::GraphDocument document;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(graph.dump(), document, error), "graph loaded " + error);
    const auto launch_with = [&](gui::GraphTrainingDispatch dispatch, std::atomic<bool>& done) {
        cyxwiz::GraphCompiler compiler;
        cyxwiz::TrainingConfiguration config = compiler.Compile(document.nodes, document.links);
        const auto preflight = gui::PreflightGraphMaterialization(document.nodes, document.links, config, registry);
        return gui::StartGraphTrainingFromCompiledConfig(
            document.nodes, document.links, std::move(config), registry, std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
            [&done](bool training) {
                if (!training) done = true;
            },
            std::move(dispatch), preflight.estimate_available ? std::make_optional(preflight.evidence) : std::nullopt,
            work);
    };

    std::cout << "Train (the reference)\n";
    auto& tm = cyxwiz::TrainingManager::Instance();
    float train_val_loss = 0.0f;
    {
        std::atomic<bool> done{false};
        const auto launch = launch_with(gui::MakeEngineGraphTrainingDispatch(registry, tm), done);
        Check(launch.started, "Train started " + launch.error_message);
        Check(WaitFor([&] { return done.load() && !tm.IsTrainingActive(); }, std::chrono::minutes(3)), "Train finished");
        tm.WaitForTrainingStop();
        const auto metrics = tm.GetCurrentMetrics();
        Check(metrics.val_loss_history.size() == static_cast<size_t>(kEpochs), "Train validated every epoch");
        if (!metrics.val_loss_history.empty()) train_val_loss = metrics.val_loss_history.back();
    }
    const auto model_in_use = tm.GetActiveModel();

    std::cout << "The trial setup: what Train's launcher hands its dispatch\n";
    cyxwiz::TrialSetup setup;
    setup.nodes = document.nodes;
    setup.links = document.links;
    bool captured = false;
    {
        std::atomic<bool> done{false};
        const auto launch = launch_with(
            [&](cyxwiz::TrainingConfiguration config, int, int,
                std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)>) {
                setup.recipe = gui::GraphTrainingRecipe(registry, config);
                setup.launched = std::move(config);
                captured = true;
                return true;
            },
            done);
        Check(launch.started && WaitFor([&] { return captured; }, std::chrono::minutes(1)),
              "the launcher handed on the prepared graph " + launch.error_message);
    }
    Check(static_cast<bool>(setup.recipe), "the recipe builds runs " + setup.recipe.error);

    int optimizer = setup.launched.optimizer_node_id;
    std::string lr_key = "learning_rate";
    int loader = -1, data_input = -1;
    for (const auto& node : setup.nodes) {
        if (node.id == optimizer && !node.parameters.count(lr_key) && node.parameters.count("lr")) lr_key = "lr";
        if (node.type == gui::NodeType::DataLoader) loader = node.id;
        if (node.type == gui::NodeType::DataInput) data_input = node.id;
    }

    std::cout << "A trial with no changes is Train\n";
    const auto same = cyxwiz::RunTrial(setup, {});
    Check(same.ok, "the trial ran " + same.error);
    Check(same.epochs == kEpochs, "for the graph's " + std::to_string(kEpochs) + " epochs");
    Check(same.score.has_validation && Close(same.score.val_loss, train_val_loss),
          "the same validation loss as Train: " + std::to_string(same.score.val_loss) + " vs " +
              std::to_string(train_val_loss));

    std::cout << "Changes\n";
    std::vector<int> epochs_seen;
    const auto faster = cyxwiz::RunTrial(setup, {{optimizer, lr_key, "0.05"}},
                                         {nullptr, [&](const cyxwiz::TrialProgress& p) { epochs_seen.push_back(p.epoch); }});
    Check(faster.ok && !Close(faster.score.val_loss, same.score.val_loss),
          "another learning rate trains to another loss " + faster.error);
    std::string seen;
    for (const int e : epochs_seen) seen += std::to_string(e) + " ";
    Check(epochs_seen == std::vector<int>({1, 2, 3}), "each epoch is reported: " + seen);
    const auto shorter = cyxwiz::RunTrial(setup, {{loader, "epochs", "1"}});
    Check(shorter.ok && shorter.epochs == 1, "the DataLoader's epochs set the trial's length " + shorter.error);

    std::cout << "Another architecture\n";
    {
        // A layer before the head twice as wide: an architecture search's
        // version, trained only when marked as another architecture.
        cyxwiz::TrialSetup other = setup;
        bool resized = false;
        for (size_t li = 0; li + 1 < other.launched.layers.size() && !resized; ++li) {
            for (auto& node : other.nodes) {
                if (node.id != other.launched.layers[li].node_id) continue;
                for (const char* key : {"units", "hidden_size", "ff_dim", "dim_feedforward"}) {
                    const auto it = node.parameters.find(key);
                    if (it == node.parameters.end()) continue;
                    it->second = std::to_string(std::stoi(it->second) * 2);
                    resized = true;
                }
            }
        }
        Check(resized, "a layer before the head to widen");
        const auto unmarked = cyxwiz::RunTrial(other, {});
        Check(unmarked.ok && Close(unmarked.score.val_loss, same.score.val_loss),
              "unmarked, the launched model trains " + unmarked.error);
        // The version kept from before the data was loaded still has the
        // dataset's old name: it trains on the data launched.
        for (auto& node : other.nodes)
            if (node.id == data_input) node.parameters["dataset_name"] = "a name from before the load";
        const cyxwiz::TrialSetup version = cyxwiz::ArchitectureTrial(setup, other.nodes, other.links);
        const auto input = std::find_if(version.nodes.begin(), version.nodes.end(),
                                        [&](const gui::MLNode& node) { return node.id == data_input; });
        Check(version.other_architecture && input != version.nodes.end() &&
                  input->parameters.at("dataset_name") == dataset,
              "a version's Data Input is the launched graph's");
        const auto rebuilt = cyxwiz::RunTrial(version, {});
        Check(rebuilt.ok && !Close(rebuilt.score.val_loss, same.score.val_loss),
              "marked, the wider model trains to another loss " + rebuilt.error);
    }

    std::cout << "Refusals\n";
    const auto file = cyxwiz::RunTrial(setup, {{data_input, "file_path", "elsewhere.parquet"}});
    Check(!file.ok && file.error.find("not a layer") != std::string::npos, "a data property is refused: " + file.error);
    const auto missing = cyxwiz::RunTrial(setup, {{optimizer, "no_such_property", "1"}});
    Check(!missing.ok && missing.error.find("no property") != std::string::npos, "an unknown property is refused");
    const auto cancelled = cyxwiz::RunTrial(setup, {}, {[] { return true; }, nullptr});
    Check(!cancelled.ok && cancelled.cancelled, "a cancel stops the trial");

    std::cout << "TrainingManager is untouched\n";
    Check(!tm.IsTrainingActive() && tm.GetActiveModel() == model_in_use, "the model in use is still Train's");
    Check(!fs::exists(fs::temp_directory_path() / "cyxwiz_trials") ||
              fs::is_empty(fs::temp_directory_path() / "cyxwiz_trials"),
          "the trials' scratch checkpoints are gone");

    fs::remove_all(work, ec);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "Trial runner test passed\n";
    return EXIT_SUCCESS;
}
