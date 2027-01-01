#include "../src/core/arrow_dataset.h"
#include "role_transform_test_util.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/debug_preparation.h"
#include "../src/core/smoke_run_executor.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/debug_operator_trace_producer.h"
#include "computation_truth/test_device_selection.h"
#include <algorithm>
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_builder.h"
#include "../src/core/data_registry.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckFinite(float value, const std::string& message) {
    Check(std::isfinite(value), message);
}

std::filesystem::path WriteTextCsv(const std::filesystem::path& dir) {
    const auto path = dir / "runtime_text.csv";
    std::ofstream out(path, std::ios::binary);
    out << "text,label\n"
           "Small happy text sample,positive\n"
           "Another happy sample,positive\n"
           "Sad text pipeline example,negative\n"
           "Another sad example,negative\n";
    return path;
}

gui::MLNode WithPins(gui::MLNode node) {
    node.inputs = {{0, gui::PinType::Tensor, "in", true}};
    node.outputs = {{0, gui::PinType::Tensor, "out", false}};
    return node;
}

gui::MLNode MakeDataInputNode(const std::filesystem::path& csv) {
    gui::MLNode node;
    node.id = 1;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Data Input";
    node.parameters = {{"source_type", "file"}, {"file_path", csv.string()},
                       {"type", "csv"}, {"has_header", "true"}};
    return WithPins(node);
}

gui::MLNode MakeTokenizerNode() {
    gui::MLNode node;
    node.id = 2;
    node.type = gui::NodeType::TextTokenizer;
    node.category = gui::NodeCategory::TextProcessing;
    node.name = "Text Tokenizer";
    node.parameters = {
        {"text_col", "text"},
        {"label_col", "label"},
        {"tokenizer_type", "1"},
        {"max_length", "4"},
        {"lowercase", "true"},
        {"min_word_freq", "1"},
        {"max_vocab_size", "100"},
    };
    return WithPins(node);
}

cyxwiz::TrainingConfiguration MakeTrainingConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "runtime_text";
    config.input_size = 4;
    config.input_shape = {4};
    config.output_size = 2;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Text;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.001f;
    // Train the first three quarters, Validation the rest, in file order (the
    // cut a run without a Data Split once got; it is now the seeded rule at
    // its three shares, so the cut is asked for).
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = checkpoint_dir.string();

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

void CheckGroupedSmoke(const std::filesystem::path& dir) {
    using namespace cyxwiz;
    auto config = MakeTrainingConfig(dir);
    config.preprocessing_domain = PreprocessingDomain::Tabular;
    config.train_ratio = 1.f;
    config.val_ratio = config.test_ratio = 0.f;
    config.batch_size = 5;
    config.input_size = config.output_size = config.layers.front().units = 1;
    config.input_shape = {1};
    config.layers.front().input_shape = config.layers.front().output_shape = {1};
    config.target.value_kind = TargetValueKind::TimeToEvent;
    config.target.event_column = "event";
    config.loss_type = gui::NodeType::CoxLoss;
    auto table = [](const std::vector<int>& events, bool forecast, bool marked) {
        arrow::FloatBuilder x, y, flags;
        arrow::Int8Builder split;
        arrow::Int64Builder first, last;
        for (int i = 0; i < 5; ++i) {
            const float times[] = {5,3,8,3,1};
            Check(x.Append(static_cast<float>(i)).ok() && y.Append(times[i]).ok() &&
                  flags.Append(static_cast<float>(events[i])).ok() &&
                  split.Append(static_cast<int8_t>(i == 1 ? -1 : i == 4 ? 1 : 0)).ok() &&
                  first.Append(i+2).ok() && last.Append(i+2).ok(), "grouped table");
        }
        std::vector<std::shared_ptr<arrow::Array>> a{x.Finish().ValueOrDie(), y.Finish().ValueOrDie()};
        std::vector<std::string> names{"x", "y"};
        auto add = [&](auto& b, const std::string& name) {
            a.push_back(b.Finish().ValueOrDie());
            names.push_back(name);
        };
        if (!forecast) add(flags,"event");
        else {
            add(first,"__target_start_index");
            add(last,"__target_end_index");
            if (marked) add(split,"__partition__");
        }
        std::vector<std::shared_ptr<arrow::Field>> fields;
        for (size_t j=0; j<a.size(); ++j) fields.push_back(arrow::field(names[j],a[j]->type()));
        return arrow::Table::Make(arrow::schema(fields),a);
    };
    const auto run = [&](const std::string& name, bool event, bool marked = true) {
        auto rows = table({0,event?1:0,0,0,0}, config.is_time_series, marked);
        DataRegistry::Instance().RegisterArrowTable(rows, name);
        config.dataset_name = config.dataset_roles.train.dataset_name = name;
        config.dataset_roles.train.label_column = "y";
        return SmokeRunExecutor{}.Run(config, {}, {}, name, 1);
    };
    auto risk = run("smoke_tied",true);
    Check(risk.success && risk.samples_seen == 5 && risk.batches_seen == 1, "complete risk set: " + risk.summary);
    Check(risk.traces.at(0).payload.at("recipe").at("rows").at(1).at("at_risk") == 4 &&
          !risk.traces.at(1).payload.contains("accuracy"), "tie included and no fabricated accuracy");
    auto censored = run("smoke_censored",false);
    Check(!censored.supported && !censored.success && censored.traces.size() == 1 &&
          censored.summary.find("no observed events") != std::string::npos, "censored inspection: " + censored.summary);
    config.batch_size = 4;
    auto over = run("smoke_oversize",true);
    Check(!over.supported && !over.success && over.traces.empty(), "never truncate a risk set");
    config.loss_type = gui::NodeType::MSELoss;
    config.target.value_kind = TargetValueKind::Continuous;
    config.target.event_column.clear();
    config.is_time_series = true;
    auto forecast = run("smoke_windows",false);
    Check(forecast.success && forecast.train_samples == 3 && forecast.samples_seen == 3, "forecast: " + forecast.summary);
    const auto& rows = forecast.traces.at(0).payload.at("recipe").at("rows");
    Check(rows.at(1).at("row") == 2 && rows.at(2).at("first") == 5, "respect excluded and held-out rows");
    auto missing = run("smoke_unmarked",false,false);
    Check(!missing.supported && !missing.success, "no ratio fallback for missing window proof");
    std::cout << "Grouped Smoke passed for tied, censored, oversized and partitioned windows\n";
}

void CheckPreparedNumericRows(const std::filesystem::path& dir) {
    using namespace cyxwiz;
    const ScopedDebugRunRootOverrideForTesting sandbox(dir / "f6_runs");
    const auto csv = dir / "f6.csv";
    {
        std::ofstream file(csv);
        file << "x,constant,label\n";
        for (int i = 0; i < 50; ++i) {
            if (i != 0 && i != 47) file << (i < 40 ? i : i + 1000);
            file << ",3," << i % 2 << "\n";
        }
    }
    const std::string name = "prepare_numeric";
    auto source = MakeDataInputNode(csv);
    source.parameters["dataset_name"] = name;
    auto fill = MakeTokenizerNode();
    fill.name = "Replace missing";
    fill.type = gui::NodeType::FillMissingValues;
    fill.parameters = {{"strategy", "mean"}, {"columns", "x"}, {"label_col", "label"}};
    gui::MLNode split{};
    split.type = gui::NodeType::DataSplit;
    split.id = 3;
    split.name = "Split";
    split.inputs = {{31, gui::PinType::Dataset, "Training Dataset", true}};
    split.parameters = {{"stratified", "false"}, {"shuffle", "false"}, {"seed", "61"},
                        {"train_ratio", "0.8"},  {"val_ratio", "0.1"}, {"test_ratio", "0.1"}};
    gui::MLNode loader{}, norm{};
    loader.id = 4;
    loader.type = gui::NodeType::DataLoader;
    norm.id = 5;
    norm.type = gui::NodeType::Normalize;
    std::vector<gui::MLNode> nodes = {split, source, loader, fill, norm};
    std::vector<gui::NodeLink> links = {{1, 1, 0, 2, 0}, {2, 2, 0, 3, 31}, {3, 3, 0, 4, 0}, {4, 4, 0, 5, 0}};
    auto& registry = DataRegistry::Instance();
    Check(registry.LoadTabularCSV(csv.string(), name, true, ',', 0, 0, false) ==
              DataRegistry::TabularLoadBackend::InMemory,
          "numeric source");
    DebugSampleRequest req;
    req.nodes = &nodes;
    req.links = &links;
    req.cache_config.cache_root = dir / "f6_cache";
    req.roots.artifacts = (dir / "f6_artifacts").string();
    req.cache_config.mode = MaterializationCacheMode::Rebuild;
    for (size_t index : {0u, 42u, 47u}) {
        auto config = MakeTrainingConfig(dir);
        config.preprocessing_domain = PreprocessingDomain::Tabular;
        config.train_ratio = 0.8f;
        config.val_ratio = config.test_ratio = 0.1f;
        config.split_seed = 61;
        config.training_data_needs_pipeline_run = true;
        config.dataset_name = config.dataset_roles.train.dataset_name = name;
        config.dataset_roles.train.label_column = "label";
        config.has_data_split = true;
        config.data_source_node_id = 1;
        config.data_split_node_id = 3;
        config.input_size = 2;
        config.input_shape = {2};
        auto& pre = config.preprocessing;
        pre.has_normalization = true;
        pre.norm_statistics = "training";
        pre.norm_per_column = true;
        pre.norm_node_id = 5;
        req.index = index;
        debug_prep::History h;
        req.preparation = &h;
        if (index == 47) {
            // Smoke uses an actual Train batch, independent of the Local sample selector.
            auto smoke_config = config;
            smoke_config.batch_size = 8;
            SmokeRunOptions options;
            options.cache_config = req.cache_config;
            options.roots = req.roots;
            options.preparation = &h;
            const auto smoke = SmokeRunExecutor{}.Run(smoke_config, nodes, links, "numeric-smoke", 8, options);
            Check(smoke.success && smoke.batches_seen == 1, "numeric Smoke Run: " + smoke.summary);
            if (std::getenv("CYXWIZ_BENCH_SMOKE")) {
                options.preparation = nullptr;
                for (int repeat = 0; repeat < 9; ++repeat) {
                    const auto begin = std::chrono::steady_clock::now();
                    auto run = SmokeRunExecutor{}.Run(smoke_config, nodes, links, "numeric-bench", 40, options);
                    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin);
                    Check(run.success && run.samples_seen == 40 && run.batches_seen == 5, run.summary);
                    size_t bytes = 0;
                    for (const auto& record : run.traces) bytes += record.payload.dump().size();
                    std::cout << "Smoke benchmark repeat=" << repeat << " batches=5 samples=40 ms="
                              << ms.count() << " trace_payload=" << bytes << "\n";
                }
            }
            Check(h.Valid() && h.At(h.selected) && h.At(h.selected)->part == 0 && h.fitted == 40 && h.selected < 40 &&
                      h.columns.front().normalized && std::abs(h.columns.front().mean - 20) < 1e-5,
                  "Smoke uses an observed Train row and measured normalization");
        }
        auto sample = MakeDebugSample(config, req);
        Check(sample.ok() && sample.table_split.has_value(), "numeric Local Debug " + sample.unavailable);
        Check(h.Valid() && h.mapped && h.columns.size() == 2 && h.whole && h.At(index),
              "mapped, numeric features only: " + h.reason);
        Check(h.origin == (index == 0 ? "Prepared" : "Cache hit") && h.stages.empty() == (index == 42),
              "distinguish step execution from a cache hit: " + h.origin);
        Check(h.fill == 2 && h.split == 3 && h.normalize == 5 && h.loader == 4 && h.source == 1,
              "record node identities from graph edges");
        Check(h.Filter(3) == std::vector<size_t>{0, 47} && h.Filter(0).size() == 40 && h.Filter(1).size() == 5 &&
                  h.Filter(2).size() == 5 && !h.At(50),
              "actual membership and empty rows");
        const auto& feature = h.columns.front();
        Check(feature.name == "x" && feature.normalized && feature.contributors == 39 && h.fitted == 40 &&
                  feature.missing == 1 && std::abs(feature.fill - 20.) < 1e-5 && std::abs(feature.mean - 20.) < 1e-5 &&
                  std::abs(feature.deviation - std::sqrt(123.5)) < 1e-4,
              "Train-only fit and population deviation");
        Check(std::abs(h.At(47)->values[0] - 20.) < 1e-5 && h.columns.back().deviation == 1.,
              "held-out missing cell uses training mean and constant retains unit deviation");
        const auto expected = (h.At(index)->values[0] - feature.mean) / feature.deviation;
        Check(std::abs(double(sample.features.Data<float>()[0]) - expected) < 1e-4,
              "the model receives the normalized row");
        auto traces = DebugOperatorTraceProducer{}.TracePreprocessingGraph(
            "f6", nodes, links, registry.GetArrowDataset(name)->GetArrowTable(), name, index, 1, &*sample.table_split,
            nullptr, &h);
        Check(traces.size() == 2 && traces[0].status == "ok" && traces[1].status == "ok",
              "Fill and Split node debug use actual preparation");
        Check(debug_prep::Save(h, "numeric-test", 37), "save row history");
        const auto recovered = debug_prep::Load("numeric-test", 37);
        Check(recovered && recovered->selected == index && recovered->At(index)->values == h.At(index)->values &&
                  !debug_prep::Load("numeric-test", 38) && !debug_prep::Load("../numeric-test", 37),
              "run, path and graph identity guard");
        auto invalid = h;
        invalid.rows.front().values.clear();
        Check(!invalid.Valid() && !debug_prep::Save(invalid, "bad-record", 37), "reject inconsistent row shape");
        registry.UnregisterTabularDataset(config.dataset_name);
        req.cache_config.mode = MaterializationCacheMode::Auto;
    }
    registry.UnregisterTabularDataset(name);
}

void CheckPreparedTextSplit(const std::filesystem::path& dir) {
    const auto csv = dir / "sources.csv";
    {
        std::ofstream out(csv);
        out << "text,origin,other\n";
        for (int i = 0; i < 50; ++i)
            out << "document " << i << "," << (i < 20 ? "north" : "south") << "," << (i % 2) << "\n";
    }
    auto source = MakeDataInputNode(csv);
    source.parameters["file_category"] = "text";
    source.parameters["text_label_column"] = "origin";
    auto tokenizer = MakeTokenizerNode();
    tokenizer.parameters["label_col"] = "origin";
    gui::MLNode split{};
    split.id = 3;
    split.type = gui::NodeType::DataSplit;
    split.inputs = {{31, gui::PinType::Dataset, "Training Dataset", true}};
    split.parameters = {{"stratified", "true"}, {"seed", "73"}};
    const std::vector<gui::NodeLink> links = {{1, 1, 0, 2, 0}, {2, 2, 0, 3, 31}};
    auto& registry = cyxwiz::DataRegistry::Instance();
    // The GUI loads the source before computing the prepared-cache key.
    const std::string dataset_name = "review_sources";
    source.parameters["dataset_name"] = dataset_name;
    Check(registry.LoadTabularCSV(csv.string(), dataset_name, true, ',', 0, 0, false) ==
              cyxwiz::DataRegistry::TabularLoadBackend::InMemory, "register the source schema");
    cyxwiz::MaterializationCacheConfig cache;
    cache.cache_root = dir / "split_cache";
    cache.mode = cyxwiz::MaterializationCacheMode::Rebuild;
    const auto prepare = [&](bool cached) {
        const auto result = cyxwiz::PrepareStepResult({split, tokenizer, source}, links, 2, registry, {}, cache);
        Check(result.ok && result.from_disk == cached, "text split cache selection: " + result.error);
        const auto dataset = registry.GetArrowDataset(result.dataset);
        Check(dataset && dataset->GetArrowTable(), "prepared text table");
        const auto table = dataset->GetArrowTable();
        const auto field = table->schema()->GetFieldByName(cyxwiz::kSplitPartitionColumn);
        Check(field && field->metadata() &&
                  field->metadata()->Get("cyxwiz.partition.method").ValueOr("") == "By class",
              "class split survives tokenization and reload");
        const auto parts = cyxwiz::PartitionValues(table);
        Check(parts.size() == 50, "each source row keeps its role");
        registry.UnregisterTabularDataset(result.dataset);
        return parts;
    };
    const auto first = prepare(false);
    std::vector<int> counts(6);
    for (size_t i = 0; i < first.size(); ++i) {
        Check(first[i] >= 0 && first[i] < 3, "valid split role");
        ++counts[(i < 20 ? 0 : 3) + first[i]];
    }
    Check(counts == std::vector<int>({16, 2, 2, 24, 3, 3}), "preserve unequal class shares");
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    Check(prepare(true) == first, "reload the identical assignments");
    split.parameters["seed"] = "74";
    cache.mode = cyxwiz::MaterializationCacheMode::Rebuild;
    const auto second = prepare(false);
    Check(second != first, "new seed changes assignments");
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    split.parameters["seed"] = "73";
    Check(prepare(true) == first, "a different seed cannot overwrite the first split");
    // The compiler can leave the general preparation flag off for text.
    // Local Debug must still select the requested tokenized row, in file order.
    const std::vector<gui::MLNode> nodes = {split, tokenizer, source};
    const char* parts[] = {"train", "validation", "test"};
    for (int role = 0; role < 3; ++role) {
        auto config = MakeTrainingConfig(dir);
        config.dataset_name = dataset_name;
        config.dataset_roles.train.label_column = "origin";
        config.dataset_roles.train.dataset_name = dataset_name;
        config.data_source_node_id = source.id;
        config.data_split_node_id = split.id;
        config.has_data_split = true;
        config.training_data_needs_pipeline_run = false;
        config.input_size = 1;
        config.input_shape = {1};
        cyxwiz::DebugSampleRequest request;
        request.nodes = &nodes;
        request.links = &links;
        request.cache_config = cache;
        request.index = static_cast<size_t>(std::find(first.begin(), first.end(), role) - first.begin());
        const auto sample = cyxwiz::MakeDebugSample(config, request);
        Check(sample.ok(), "Local Debug on prepared text: " + sample.unavailable);
        Check(config.dataset_name != dataset_name && config.dataset_roles.train.label_column == "y" &&
              config.input_size == 4 && sample.features.Shape() == std::vector<size_t>{1, 4},
              "use the prepared token width and renamed target");
        Check(sample.description.find(dataset_name + " (4 prepared features)") != std::string::npos,
              "name the graph source and feature width in the sample description");
        Check(sample.item_indices == std::vector<size_t>{request.index} && sample.table_split &&
              sample.table_split->selected_part == parts[role] && sample.table_split->train == 40 &&
              sample.table_split->validation == 5 && sample.table_split->test == 5,
              "report the original selected row and real prepared split for " + std::string(parts[role]));
        registry.UnregisterTabularDataset(config.dataset_name);
    }
    registry.UnregisterTabularDataset(dataset_name);
}

} // namespace

int main() {
    const auto work_dir =
        std::filesystem::temp_directory_path() /
        "cyxwiz_text_arrow_training_launch";
    std::filesystem::create_directories(work_dir);
    std::filesystem::current_path(work_dir);
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested device");
    CheckPreparedNumericRows(work_dir);
    CheckGroupedSmoke(work_dir);
    CheckPreparedTextSplit(work_dir);

    // The step before training runs in the pipeline run (TOFIX178 S0-e),
    // the same engine as the canvas; training reads its result.
    std::vector<gui::MLNode> nodes = {
        MakeDataInputNode(WriteTextCsv(work_dir)),
        MakeTokenizerNode(),
    };
    std::vector<gui::NodeLink> links = {
        {1, 1, 0, 2, 0, gui::LinkType::TensorFlow},
    };
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto prepared = cyxwiz::PrepareStepResult(nodes, links, 2, registry, {}, {});
    Check(prepared.ok && prepared.ran, "the tokenizer step runs: " + prepared.error);
    auto dataset = registry.GetArrowDataset(prepared.dataset);
    Check(dataset != nullptr && dataset->GetArrowTable() != nullptr, "the prepared table should be registered");
    Check(dataset->GetArrowTable()->GetColumnByName("y") != nullptr,
          "the prepared table should expose the y label column");

    std::atomic<bool> started{false};
    std::atomic<bool> completed{false};
    std::atomic<bool> success{false};

    const auto checkpoint_dir = work_dir / "checkpoints";
    auto config = MakeTrainingConfig(checkpoint_dir);
    std::thread worker([&]() {
        started.store(true);

        cyxwiz::ArrowDatasetBatcher batcher(
            dataset,
            "y",
            /*batch_size=*/2,
            /*shuffle=*/false,
            config.train_ratio,
            /*is_training=*/true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));

        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid(), "worker training batch should be valid");
        Check(batch.data.Shape().size() == 2,
              "worker feature tensor should be 2D");
        Check(batch.data.Shape()[1] == 4,
              "worker feature width should equal max_length");

        auto built = cyxwiz::BuildSequentialFromConfig(config);
        Check(built.ok(), "worker should build model/loss/optimizer");
        Check(built.model != nullptr, "worker missing model");
        Check(built.loss != nullptr, "worker missing loss");
        Check(built.optimizer != nullptr, "worker missing optimizer");

        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1, "worker loss should be scalar");
        CheckFinite(loss.Data<float>()[0], "worker loss should be finite");

        auto grad = built.loss->Backward(predictions, batch.labels);
        built.model->Backward(grad);
        built.model->UpdateParameters(built.optimizer.get());

        success.store(true);
        completed.store(true);
    });
    worker.join();

    Check(started.load(), "worker training launch should start");
    Check(completed.load(), "worker training launch should complete");
    Check(success.load(), "worker training launch should succeed");

    registry.UnregisterTabularDataset(prepared.dataset);
    std::cout << "Text Arrow runtime training launch passed\n";
    return 0;
}
