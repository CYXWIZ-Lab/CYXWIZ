// One way into a training run (Engine 2.0 core, step 2.3f): every kind of
// data reaches TrainingExecutor through its one constructor, and trains the
// same batches, in the same order, with the same losses as before it.
#include "oracle/training_oracle_test.h"
#include "core/arrow_dataset.h"
#include "core/debug_run_paths.h"
#include "core/parquet_backed_dataset.h"
#include "core/run_resolver.h"
#include "core/sequence_batcher.h"
#include "core/sparse_feature_dataset.h"
#include "core/training_batcher_setup.h"
#include "core/training_executor.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

// The one way in: a configuration and the run's batchers. The constructors
// for a table, a Parquet file, role batchers, a host's factory and a sequence
// batcher are gone (their DatasetMode with them).
static_assert(std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration, cyxwiz::RunBatchers>);
static_assert(!std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration,
                                       std::shared_ptr<cyxwiz::ArrowDataset>, std::string>);
static_assert(!std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration,
                                       std::shared_ptr<cyxwiz::ParquetBackedDataset>, std::string>);
static_assert(!std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration,
                                       std::unique_ptr<cyxwiz::IBatcher>, std::vector<std::string>>);
static_assert(!std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration, cyxwiz::RoleBatchers>);
static_assert(
    !std::is_constructible_v<cyxwiz::TrainingExecutor, cyxwiz::TrainingConfiguration, cyxwiz::RoleBatcherFactory>);

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

constexpr int kRows = 24;
constexpr int kBatch = 4;
constexpr int kEpochs = 2;

// Two features and a two-class label; `offset` makes another table's rows.
std::shared_ptr<arrow::Table> MakeTable(int offset = 0) {
    arrow::FloatBuilder x0, x1;
    arrow::Int32Builder label;
    for (int row = 0; row < kRows; ++row) {
        const int r = row + offset;
        const bool ok = x0.Append(static_cast<float>(r % 11) / 11.0f).ok() &&
                        x1.Append(static_cast<float>((r * 7) % 5) / 5.0f).ok() &&
                        label.Append((r * 3) % 7 > 3 ? 1 : 0).ok();
        if (!ok) return nullptr;
    }
    std::shared_ptr<arrow::Array> x0_values, x1_values, label_values;
    if (!x0.Finish(&x0_values).ok() || !x1.Finish(&x1_values).ok() || !label.Finish(&label_values).ok()) {
        return nullptr;
    }
    return arrow::Table::Make(arrow::schema({arrow::field("x0", arrow::float32()),
                                             arrow::field("x1", arrow::float32()),
                                             arrow::field("label", arrow::int32())}),
                              {x0_values, x1_values, label_values}, kRows);
}

bool WriteParquet(const arrow::Table& table, const fs::path& path) {
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(table, arrow::default_memory_pool(), *out, 8).ok() &&
           (*out)->Close().ok();
}

// Eight rows of four sparse features (CSR) and a two-class label.
std::shared_ptr<const cyxwiz::SparseFeatureDataset> MakeSparse() {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = "tfidf";
    contents.num_rows = 8;
    contents.num_features = 4;
    contents.row_offsets = {0, 2, 4, 6, 8, 9, 10, 11, 12};
    contents.column_indices = {0, 2, 1, 3, 0, 3, 1, 2, 0, 1, 2, 3};
    contents.values = {1.0f, 0.5f, 1.0f, 0.5f, 0.5f, 1.0f, 0.5f, 1.0f, 0.25f, 0.75f, 1.0f, 0.5f};
    contents.feature_names = {"a", "b", "c", "d"};
    arrow::Int32Builder codes;
    std::shared_ptr<arrow::Array> code_values;
    if (!codes.AppendValues({0, 1, 0, 1, 1, 0, 1, 0}).ok() || !codes.Finish(&code_values).ok()) return nullptr;
    contents.labels = std::make_shared<arrow::ChunkedArray>(code_values);
    contents.label_name = "label";
    auto sparse = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
    return sparse.ok() ? *sparse : nullptr;
}

// A seeded, shuffled run over the three parts, so the batches' order, the
// split and the model's start all count.
cyxwiz::TrainingConfiguration MakeConfig(const std::string& dataset, const fs::path& work) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = dataset;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.1f;
    config.train_ratio = 0.5f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.25f;
    config.has_data_split = true;
    config.split_seed = 5;
    config.dataset_roles.policy.shuffle = true;
    config.shuffle = true;
    config.model_seed = 7;
    config.dataloader_seed = 11;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = kBatch;
    config.epochs = kEpochs;
    config.log_interval = 1;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.strict_execution = true;
    config.checkpoint_dir = (work / "checkpoints" / dataset).string();
    config.target.primary_column = "label";
    config.dataset_roles.train = {dataset, "label", 1, true};
    config.dataset_roles.policy.train_ratio = 0.5f;
    config.dataset_roles.policy.dev_ratio = 0.25f;
    config.dataset_roles.policy.test_ratio = 0.25f;
    config.dataset_roles.policy.seed = 5;
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

// Token tagging: an Embedding and a Dense per token over four-token windows.
cyxwiz::TrainingConfiguration MakeSequenceConfig(const fs::path& work) {
    auto config = MakeConfig("tags", work);
    config.input_size = 4;
    config.input_shape = {4};
    config.output_size = 3;
    config.loss_params["ignore_index"] = "-100";
    config.sequence_batch.enabled = true;
    config.sequence_batch.ignore_index = -100;
    config.sequence_batch.max_sequence_length = 4;
    config.layers.clear();
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.parameters = {{"num_embeddings", "8"}, {"embedding_dim", "4"}};
    config.layers.push_back(embedding);
    cyxwiz::CompiledLayer head;
    head.type = gui::NodeType::TimeDistributed;
    head.units = 3;
    config.layers.push_back(head);
    return config;
}

std::unique_ptr<cyxwiz::IBatcher> MakeTagWindows(int batch_size) {
    std::vector<cyxwiz::SequenceSample> samples;
    for (int s = 0; s < 12; ++s) {
        cyxwiz::SequenceSample sample;
        const int length = 2 + s % 3;
        for (int t = 0; t < length; ++t) {
            sample.word_ids.push_back(1 + (s * 3 + t * 5) % 7);
            sample.tag_ids.push_back((s + t) % 3);
        }
        samples.push_back(std::move(sample));
    }
    cyxwiz::SequenceBatcherConfig batcher;
    batcher.batch_size = static_cast<size_t>(batch_size);
    batcher.max_sequence_length = 4;
    batcher.shuffle = true;
    batcher.seed = 11;
    batcher.word_pad_id = 0;
    batcher.tag_ignore_index = -100;
    batcher.train_indices = {0, 1, 2, 3, 4, 5, 6, 7};
    batcher.val_indices = {8, 9};
    batcher.test_indices = {10, 11};
    return std::make_unique<cyxwiz::SequenceBatcher>(std::move(samples), batcher);
}

struct Trained {
    std::vector<double> batch_losses;
    cyxwiz::TrainingMetrics metrics;
};

Trained Train(cyxwiz::TrainingExecutor& executor) {
    Trained run;
    try {
        executor.Train(
            kEpochs, kBatch, [&](int, int, int, float loss, float) { run.batch_losses.push_back(loss); }, nullptr,
            nullptr);
    } catch (const std::exception& e) {
        std::cout << "  (the run threw: " << e.what() << ")\n";
    }
    run.metrics = executor.GetMetrics();
    return run;
}

// What the run gave before the one constructor (recorded on CPU from the
// executor's five constructors at f33ae29a2, two runs alike); a device may
// differ in the last float bits.
struct Golden {
    std::vector<double> batch_losses;
    double val_loss = 0.0;
    double test_loss = 0.0;
};
const Golden kArrow = {{0.784256279, 0.700767159, 0.698228717, 0.708106637, 0.69839704, 0.671171546}, 0.768158317, 0.743960559};
const Golden kParquet = {{0.501673996, 0.695993662, 0.70097065, 0.757631421, 0.744102001, 0.674688697}, 0.768852293, 0.735501349};
const Golden kRoles = {{0.681247354, 0.734955847, 0.72175014, 0.755373001, 0.641245008, 0.734063387, 0.697270215, 0.718150079}, 0.778782666, 0.722365677};
const Golden kSparse = {{1.02410984, 1.00002861}, 0.933830559, 0.855442882};
const Golden kSequence = {{1.82396936, 1.85867226, 1.65981185, 1.47055352}, 1.09149802, 1.37650323};

void Print(const std::string& kind, const Trained& run) {
    std::printf("  golden %s: {{", kind.c_str());
    for (size_t i = 0; i < run.batch_losses.size(); ++i)
        std::printf("%s%.9g", i ? ", " : "", run.batch_losses[i]);
    std::printf("}, %.9g, %.9g}\n", run.metrics.val_loss, run.metrics.test_loss);
    std::fflush(stdout);
}

bool Near(double a, double b) { return std::fabs(a - b) <= 2e-5 + 2e-5 * std::fabs(b); }

void CheckRun(const std::string& kind, const Trained& run, const Golden& golden) {
    Print(kind, run);
    Check(run.metrics.terminal_status == "completed",
          kind + ": the run completes (" + run.metrics.terminal_status + ": " + run.metrics.terminal_reason + ")");
    bool same = run.batch_losses.size() == golden.batch_losses.size();
    for (size_t i = 0; same && i < run.batch_losses.size(); ++i) same = Near(run.batch_losses[i], golden.batch_losses[i]);
    Check(same, kind + ": every batch's loss as before (" + std::to_string(run.batch_losses.size()) + " batches)");
    Check(Near(run.metrics.val_loss, golden.val_loss) && Near(run.metrics.test_loss, golden.test_loss),
          kind + ": validation and test losses as before");
}

// A recipe's run, made and trained.
Trained TrainRecipe(const cyxwiz::TrainingRecipe& recipe, const cyxwiz::TrainingConfiguration& config,
                    const std::string& kind) {
    Check(static_cast<bool>(recipe), kind + ": resolved " + recipe.error);
    if (!recipe) return {};
    std::string error;
    auto executor = recipe.make(config, config.batch_size, error);
    Check(executor != nullptr, kind + ": the recipe builds the run " + error);
    if (!executor) return {};
    return Train(*executor);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_training_executor_one_entry")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_training_executor_one_entry";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");

    const auto table = MakeTable();
    const auto other = MakeTable(100);
    const auto sparse = MakeSparse();
    if (!table || !other || !sparse || !WriteParquet(*table, work / "on_disk.parquet")) {
        std::cerr << "could not make the fixtures\n";
        return EXIT_FAILURE;
    }
    std::map<std::string, std::shared_ptr<cyxwiz::ArrowDataset>> memory = {
        {"train", std::make_shared<cyxwiz::ArrowDataset>(table, "train")},
        {"validation", std::make_shared<cyxwiz::ArrowDataset>(other, "validation")}};
    std::map<std::string, std::shared_ptr<cyxwiz::ParquetBackedDataset>> disk = {
        {"on_disk", cyxwiz::ParquetBackedDataset::Open((work / "on_disk.parquet").string(), "on_disk")}};
    Check(disk["on_disk"] != nullptr, "the Parquet fixture opens");
    cyxwiz::RunDatasets data;
    data.arrow = [&memory](const std::string& name) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        const auto it = memory.find(name);
        return it == memory.end() ? nullptr : it->second;
    };
    data.parquet = [&disk](const std::string& name) -> std::shared_ptr<cyxwiz::ParquetBackedDataset> {
        const auto it = disk.find(name);
        return it == disk.end() ? nullptr : it->second;
    };
    data.sparse = [&sparse](const std::string& name) -> std::shared_ptr<const cyxwiz::SparseFeatureDataset> {
        return name == "tfidf" ? sparse : nullptr;
    };

    std::cout << "a table in memory\n";
    {
        const auto config = MakeConfig("train", work);
        CheckRun("arrow", TrainRecipe(cyxwiz::ResolveRun(config, data), config, "arrow"), kArrow);
    }
    std::cout << "a Parquet file kept on disk\n";
    {
        const auto config = MakeConfig("on_disk", work);
        CheckRun("parquet", TrainRecipe(cyxwiz::ResolveRun(config, data), config, "parquet"), kParquet);
    }
    std::cout << "a supplied validation dataset (resolved roles)\n";
    {
        auto config = MakeConfig("train", work);
        config.dataset_roles.dev = {"validation", "label", 2, true};
        CheckRun("roles", TrainRecipe(cyxwiz::ResolveRun(config, data), config, "roles"), kRoles);
    }
    std::cout << "a sparse feature set\n";
    {
        auto config = MakeConfig("tfidf", work);
        config.input_size = 4;
        config.input_shape = {4};
        CheckRun("sparse", TrainRecipe(cyxwiz::ResolveRun(config, data), config, "sparse"), kSparse);
    }
    std::cout << "token windows (a sequence graph)\n";
    {
        const auto config = MakeSequenceConfig(work);
        const auto recipe = cyxwiz::SequenceTrainingRecipe(
            [](cyxwiz::TrainingConfiguration&, int batch_size, std::unique_ptr<cyxwiz::IBatcher>& batcher,
               std::vector<std::string>& id_to_label, std::string&) {
                batcher = MakeTagWindows(batch_size);
                id_to_label = {"O", "B", "I"};
                return true;
            });
        CheckRun("sequence", TrainRecipe(recipe, config, "sequence"), kSequence);
    }
    std::cout << "role batchers built when the run is made (audio)\n";
    {
        const auto config = MakeConfig("train", work);
        const auto recipe = cyxwiz::ResolvedBatchersTrainingRecipe(
            [table = memory["train"]](cyxwiz::TrainingConfiguration& run, int batch_size,
                                      cyxwiz::RoleBatchers& batchers, std::string&) {
                batchers = cyxwiz::TakeRoleBatchers(
                    cyxwiz::BuildArrowTrainingBatchers(run, table, "label", batch_size));
                return true;
            },
            "Training Model (Prebuilt)", "Training from prebuilt role batchers");
        // The same table and split as the Arrow run: the same losses.
        CheckRun("prebuilt", TrainRecipe(recipe, config, "prebuilt"), kArrow);
    }
    std::cout << "role batchers a host builds on the training thread (images)\n";
    {
        const auto config = MakeConfig("train", work);
        cyxwiz::TrainingExecutor executor(
            config, cyxwiz::RunBatchers::RolesFrom(
                        [table = memory["train"]](const cyxwiz::TrainingConfiguration& run, int batch_size) {
                            return cyxwiz::TakeRoleBatchers(
                                cyxwiz::BuildArrowTrainingBatchers(run, table, "label", batch_size));
                        }));
        CheckRun("host factory", Train(executor), kArrow);
    }
    std::cout << "a build that fails\n";
    {
        // One rule for every kind: batchers that fail to build (a table's
        // split, a host's batchers) end the run with the setup reason, and
        // Train does not throw.
        auto config = MakeConfig("train", work);
        config.target.primary_column = "nowhere";
        cyxwiz::TrainingExecutor table_run(config, cyxwiz::RunBatchers::Table(memory["train"], "nowhere"));
        bool thrown = false;
        try {
            table_run.Train(1, kBatch, nullptr, nullptr, nullptr);
        } catch (const std::exception&) {
            thrown = true;
        }
        const auto table_metrics = table_run.GetMetrics();
        Check(!thrown && table_metrics.terminal_status == "failed" &&
                  table_metrics.terminal_reason.rfind("dataset_batcher_setup_failed: ", 0) == 0,
              "a table whose label is missing ends the run with the setup reason (" + table_metrics.terminal_reason + ")");
        cyxwiz::TrainingExecutor host_run(
            config, cyxwiz::RunBatchers::RolesFrom(
                        [table = memory["train"]](const cyxwiz::TrainingConfiguration& run, int batch_size) {
                            return cyxwiz::TakeRoleBatchers(
                                cyxwiz::BuildArrowTrainingBatchers(run, table, "nowhere", batch_size));
                        }));
        thrown = false;
        try {
            host_run.Train(1, kBatch, nullptr, nullptr, nullptr);
        } catch (const std::exception&) {
            thrown = true;
        }
        const auto host_metrics = host_run.GetMetrics();
        Check(!thrown && host_metrics.terminal_status == "failed" &&
                  host_metrics.terminal_reason.rfind("dataset_batcher_setup_failed: ", 0) == 0,
              "a host's batchers that fail end the run with the setup reason (" + host_metrics.terminal_reason + ")");
        cyxwiz::TrainingExecutor empty_run(config, cyxwiz::RunBatchers::Roles({}));
        empty_run.Train(1, kBatch, nullptr, nullptr, nullptr);
        Check(empty_run.GetMetrics().terminal_reason == "missing_external_train_batcher",
              "role batchers without a Train batcher are refused");
    }
    std::cout << "the Pair / Triplet Dataset Builder reads a split table only\n";
    {
        const std::string gate = "Pair / Triplet Dataset Builder trains on table datasets";
        auto config = MakeConfig("train", work);
        config.metric_sampling = cyxwiz::MetricSampling::Triplets;
        cyxwiz::TrainingExecutor table_run(config, cyxwiz::RunBatchers::Table(memory["train"], "label"));
        const auto on_table = Train(table_run);
        Check(on_table.metrics.terminal_reason.find(gate) == std::string::npos,
              "a table's rows pass to the sampler (" + on_table.metrics.terminal_reason + ")");
        cyxwiz::TrainingExecutor roles_run(
            config, cyxwiz::RunBatchers::Roles(cyxwiz::TakeRoleBatchers(
                        cyxwiz::BuildArrowTrainingBatchers(config, memory["train"], "label", kBatch))));
        const auto on_roles = Train(roles_run);
        Check(on_roles.metrics.terminal_status == "failed" &&
                  on_roles.metrics.terminal_reason.find(gate) != std::string::npos,
              "other role batchers are refused by the sampler (" + on_roles.metrics.terminal_reason + ")");
    }

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "the training device: " + problem);
    fs::remove_all(work, ec);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "one executor entry test passed\n";
    return EXIT_SUCCESS;
}
