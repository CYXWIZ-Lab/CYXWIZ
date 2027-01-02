// The decision boundary of a network trained in the Engine (TOFIX134,
// decision boundary slice S2), and the example graph
// examples/cyxgraph/decision_boundary/decision_boundary_mlp.cyxgraph (its
// seeded figures pinned, D6): a Dense 2-16-16-2 trained on two moons with
// Normalize "From the training rows". Before Run Test the dots are a
// training sample; after it the plot's test rows and wrong count are the
// test's; the grid's class is the model's class on the same row from a
// batcher batch; each refusal says why; a held claim gives the busy words.
// MakeNetworkBoundary (slice S3), what the Plot node and the Model window
// both draw: not trained, the graph changed, tested or not by the model's
// serial, the Model window's refusal words, rows read once for two drawings
// (and again for a table applied again under the same name, never kept when
// the test's rows could not be read), and a supplied Test file read whole.

#include "../src/core/active_model_use.h"
#include "../src/core/arrow_number.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/plot/node_result_plan.h"
#include "../src/core/classification_decision.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/plot/neural_boundary_source.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_predictions_metrics.h"
#include "../src/core/test_predictions_table.h"
#include "../src/core/training_batcher_setup.h"
#include "support/moons_mlp_fixture.h"
#include "support/test_device_switch.h"

#include <arrow/csv/api.h>
#include <arrow/io/file.h>
#include <cmath>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::plot;

namespace {

// The example's wrong test rows with its seeds on the CPU test device (D6):
// 4 of 80, accuracy 95.0%. scikit-learn's MLP of the same shape on the same
// files gets 2 (make_data.py prints it). A GPU device computes in float32
// and may differ by a row.
constexpr size_t kExampleWrong = 4;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

TrainedBoundaryRequest Request(const test::TrainedMoons& moons, const std::string& dataset, uint64_t serial,
                               std::shared_ptr<arrow::Table> predictions) {
    TrainedBoundaryRequest r;
    r.model = moons.model;
    r.trained = moons.trained;
    r.model_serial = serial;
    r.dataset = dataset;
    r.label = "label";
    r.model_node = "Dense 3";
    r.test_predictions = std::move(predictions);
    return r;
}

// The test's table with its row_id column replaced by `ids` (NaN: missing).
std::shared_ptr<arrow::Table> WithRowIds(const std::shared_ptr<arrow::Table>& table, const std::vector<double>& ids) {
    arrow::DoubleBuilder builder;
    for (const double id : ids) {
        if (std::isnan(id)) (void)builder.AppendNull();
        else (void)builder.Append(id);
    }
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "the row numbers are built");
    const int at = table->schema()->GetFieldIndex("row_id");
    Check(at >= 0, "the test's table has row_id");
    auto replaced = table->SetColumn(at, arrow::field("row_id", arrow::float64()),
                                     std::make_shared<arrow::ChunkedArray>(array));
    Check(replaced.ok(), "the row numbers are replaced");
    return (*replaced)->ReplaceSchemaMetadata(table->schema()->metadata());
}

BoundaryMap Draw(const TrainedBoundary& t, BoundaryRowsOnTop rows) {
    BoundarySettings settings;
    settings.rows = rows;
    settings.grid = kBoundaryGridMin;
    std::string problem;
    BoundaryMap map = BuildBoundary(t.model, t.fit, t.test, settings, BackendPca(), problem);
    Check(problem.empty(), "the boundary is built: " + problem);
    return map;
}

void CheckRefusals() {
    TrainingConfiguration t = test::MoonsMlpConfig("moons");
    Check(NeuralBoundaryRefusal(t, 2).empty(), "a Dense classifier on two features gets a boundary");
    TrainingConfiguration images = t;
    images.input_shape = {28, 28, 1};
    Check(Has(NeuralBoundaryRefusal(images, 784), "images") && Has(NeuralBoundaryRefusal(images, 784), "Projector"),
          "images point to the Projector");
    TrainingConfiguration regressor = t;
    regressor.loss_type = gui::NodeType::MSELoss;
    Check(Has(NeuralBoundaryRefusal(regressor, 2), "regressor"), "a regressor is refused");
    TrainingConfiguration tokens = t;
    CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    tokens.layers.insert(tokens.layers.begin(), embedding);
    Check(Has(NeuralBoundaryRefusal(tokens, 2), "sequences"), "an Embedding first is refused");
    TrainingConfiguration sequence = t;
    sequence.is_time_series = true;
    Check(Has(NeuralBoundaryRefusal(sequence, 2), "sequences"), "time windows are refused");
    TrainingConfiguration several = t;
    several.multi_input_layer_node_ids = {7};
    Check(Has(NeuralBoundaryRefusal(several, 2), "several inputs"), "several inputs are refused");
    TrainingConfiguration pins = t;
    pins.fields.resize(1);
    Check(Has(NeuralBoundaryRefusal(pins, 2), "several inputs"), "and so are the pins of a Data Loader");
    TrainingConfiguration metric = t;
    metric.metric_learning_graph.detected = true;
    Check(Has(NeuralBoundaryRefusal(metric, 2), "metric learning") && Has(NeuralBoundaryRefusal(metric, 2), "Projector"),
          "metric learning points to the Projector");
    Check(Has(NeuralBoundaryRefusal(t, 2, true), "sparse"), "sparse rows are refused");
    Check(Has(NeuralBoundaryRefusal(t, 1), "one feature"), "one feature is refused");

    // In the Model window the way out is its Projector tab, not a node.
    bool to_projector = false;
    const std::string window = NeuralBoundaryRefusal(images, 784, false, BoundaryPlace::ModelWindow, &to_projector);
    Check(to_projector && Has(window, "use the Projector tab") && !Has(window, "link the layer"),
          "the Model window's image refusal points to its Projector tab: " + window);
    Check(Has(NeuralBoundaryRefusal(metric, 2, false, BoundaryPlace::ModelWindow), "use the Projector tab"),
          "the Model window's metric learning refusal points to its Projector tab");
    NeuralBoundaryRefusal(regressor, 2, false, BoundaryPlace::ModelWindow, &to_projector);
    Check(!to_projector, "a regressor's refusal has no Projector to point to");
    to_projector = true;
    Check(NeuralBoundaryRefusal(t, 2, false, BoundaryPlace::ModelWindow, &to_projector).empty() && !to_projector,
          "a classifier on two features is not refused");
}

// The inputs the Plot node and the Model window hand MakeNetworkBoundary.
NetworkBoundaryInputs Inputs(const test::TrainedMoons& moons, const std::string& dataset, uint64_t serial,
                             std::shared_ptr<arrow::Table> predictions) {
    NetworkBoundaryInputs in;
    in.model = moons.model;
    in.trained = moons.trained;
    in.serial = serial;
    in.model_fingerprint = "graph-a";
    in.graph_fingerprint = "graph-a";
    in.dataset = dataset;
    in.label = "label";
    in.test_predictions = std::move(predictions);
    in.output.layer_id = 104;
    in.output.layer_name = "Dense 3";
    in.model_node = "Dense 3";
    return in;
}

bool SameMap(const BoundaryMap& a, const BoundaryMap& b) {
    return a.cell_class == b.cell_class && a.wrong == b.wrong && a.rows_in_set == b.rows_in_set &&
           a.fit_rows == b.fit_rows && a.summary == b.summary;
}


std::shared_ptr<ArrowDataset> ReadCsv(const std::filesystem::path& path, const std::string& name) {
    auto file = arrow::io::ReadableFile::Open(path.string());
    Check(file.ok(), "open " + path.string());
    auto reader = arrow::csv::TableReader::Make(arrow::io::default_io_context(), *file, arrow::csv::ReadOptions::Defaults(),
                                                arrow::csv::ParseOptions::Defaults(),
                                                arrow::csv::ConvertOptions::Defaults());
    Check(reader.ok(), "read " + path.string());
    auto table = (*reader)->Read();
    Check(table.ok(), "read " + path.string());
    return std::make_shared<ArrowDataset>(*table, name);
}

// The example: compiled as Train compiles it, trained, tested on its
// supplied test rows; the plot on the output layer draws those rows.
void CheckExample() {
    namespace fs = std::filesystem;
    const fs::path folder = fs::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "decision_boundary";
    std::ifstream in(folder / "decision_boundary_mlp.cyxgraph");
    Check(in.good(), "the example graph opens");
    std::stringstream text;
    text << in.rdbuf();
    GraphDocument document;
    std::string error;
    Check(ParseGraphDocument(text.str(), document, error), "the example parses: " + error);

    const auto train = ReadCsv(folder / "moons_train.csv", "moons_train");
    const auto test = ReadCsv(folder / "moons_test.csv", "moons_test");
    for (auto& n : document.nodes)
        if (n.type == gui::NodeType::DataInput)
            n.parameters["dataset_name"] = n.parameters["file_path"] == "moons_test.csv" ? "moons_test" : "moons_train";
    GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string& name) { return name == "moons_train" || name == "moons_test"; };
    SetGraphCompilerDatasetHooks(hooks);
    GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [train, test](const std::string& name) {
        return name == "moons_train" ? train : name == "moons_test" ? test : nullptr;
    };
    SetGraphDatasetCatalog(catalog);

    // The Plot is on the output layer: the active model is drawn (D1).
    int plot_id = -1;
    for (const auto& n : document.nodes)
        if (n.type == gui::NodeType::Plot) plot_id = n.id;
    const NodeResultPlan plan = PlanNodeResult(plot_id, document.nodes, document.links, [](const std::string&) { return true; });
    Check(plan.state == NodeResultPlan::State::TrainedModel && plan.feeder_name == "Output layer",
          "the example's plot draws the trained network: " + plan.reason);

    GraphCompiler compiler;
    TrainingConfiguration config = compiler.Compile(document.nodes, document.links);
    Check(config.is_valid, "the example compiles: " + config.error_message);
    Check(config.preprocessing.norm_statistics == "training" && config.model_seed == 7 && config.epochs == 60,
          "Normalize from the training rows, seed 7, 60 epochs");
    test::PinTrainingDevice();
    TrainingExecutor executor(config, RunBatchers::Table(train, "label"));
    TrainingMetrics done;
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr, [&done](const TrainingMetrics& m) { done = m; });
    Check(done.is_complete, "the example trains: " + done.status_message);
    const TrainingConfiguration trained = executor.GetConfig();
    const std::shared_ptr<IExecutableModel> model(executor.ReleaseModel());

    TestExecutor run(trained, test, "label", TestDatasetScope::EntireProvidedDataset);
    run.SetModel(model);
    run.Test(32);
    const TestingMetrics metrics = run.GetMetrics();
    size_t wrong = 0;
    for (size_t i = 0; i < metrics.predictions.size(); ++i) wrong += metrics.predictions[i] != metrics.ground_truth[i];
    std::cout << "  example: " << metrics.ground_truth.size() << " test rows, " << wrong << " wrong, accuracy "
              << metrics.test_accuracy << "\n";
    Check(metrics.ground_truth.size() == 80, "the 80 supplied test rows");
    const bool cpu = test::ProcessTestDevice().type == DeviceType::CPU && !test::ProcessTestDevice().is_default;
    const size_t off = wrong > kExampleWrong ? wrong - kExampleWrong : kExampleWrong - wrong;
    Check(cpu ? off == 0 : off <= 1, "the example's seeded figure: " + std::to_string(wrong) + " wrong (pinned " +
                                         std::to_string(kExampleWrong) + ")");

    test::TrainedMoons moons{model, trained};
    TrainedBoundaryRequest request = Request(moons, "moons_train", 3, PredictionsTableFromMetrics(metrics, 3));
    request.model_node = plan.feeder_name;
    TrainedBoundary loaded = LoadTrainedBoundary(request);
    Check(loaded.problem.empty(), "the example's boundary loads: " + loaded.problem);
    const BoundaryMap map = Draw(loaded, BoundaryRowsOnTop::Test);
    Check(map.rows_in_set == 80 && map.wrong == wrong, "the plot counts the test's wrong rows: " + map.summary);
    std::cout << "  example plot: " << map.header << " | " << map.summary << "\n";

    loaded = TrainedBoundary{};  // lets go of the model

    {
        // Test rows that could not be read are not kept: with the Test file
        // not loaded the drawing has no test rows; once it is loaded the next
        // drawing of the same request reads them.
        TrainedBoundaryRequest kept = Request(moons, "moons_train", 3, PredictionsTableFromMetrics(metrics, 3));
        kept.rows = std::make_shared<NeuralBoundaryRowsCache>();
        GraphDatasetCatalog no_test;
        no_test.arrow_dataset = [train](const std::string& name) { return name == "moons_train" ? train : nullptr; };
        SetGraphDatasetCatalog(no_test);
        {
            const TrainedBoundary partial = LoadTrainedBoundary(kept);
            Check(partial.problem.empty() && partial.test.x.empty() && !kept.rows->filled,
                  "a test that could not be read draws without test rows and is not kept: " + partial.problem);
        }
        SetGraphDatasetCatalog(catalog);
        const TrainedBoundary with_test = LoadTrainedBoundary(kept);
        Check(with_test.problem.empty() && with_test.test.x.size() == 80 && kept.rows->filled,
              "the Test file loaded: the next drawing reads its rows and keeps them");
    }

    // The supplied Test file is read whole, as Run Test read it: never split
    // with the training ratios (0.875 / 0.125 here), all 80 rows found.
    const TrainingConfiguration whole = NeuralBoundaryReadConfig(trained, true);
    Check(whole.train_ratio == 1.0f && whole.val_ratio == 0.0f && whole.test_ratio == 0.0f && !whole.stratified &&
              !whole.shuffle && !whole.preprocessing.has_normalization,
          "the test file is read whole, raw");
    const TrainingConfiguration fit = NeuralBoundaryReadConfig(trained, false);
    Check(fit.train_ratio == trained.train_ratio && !fit.preprocessing.has_normalization,
          "the training rows keep the training ratios, raw");
    NetworkBoundaryInputs inputs = Inputs(moons, "moons_train", 3, PredictionsTableFromMetrics(metrics, 3));
    inputs.model_node = plan.feeder_name;
    const NetworkBoundary network = MakeNetworkBoundary(inputs);
    Check(network.trained && network.tested && network.boundary, "the example's network is tested");
    const TrainedBoundary drawn = network.boundary->trained({});
    Check(drawn.problem.empty() && drawn.test.x.size() == 80 && drawn.test.left_out == 0,
          "all 80 rows of the test file are read: " + std::to_string(drawn.test.x.size()) + " " + drawn.problem);
    Check(Draw(drawn, BoundaryRowsOnTop::Test).wrong == wrong, "the same wrong rows as the test");
}
}  // namespace

int main() {
    try {
        if (!test::ActivateTestDevice(test::TrainingTestDevice())) return 1;
        test::PinTrainingDevice();
        CheckRefusals();
        CheckExample();

        const auto dataset = test::MoonsDataset(400, 21, 50.0, 0.2, "moons_boundary");
        GraphDatasetCatalog catalog;
        catalog.arrow_dataset = [dataset](const std::string& name) {
            return name == dataset->GetName() ? dataset : nullptr;
        };
        SetGraphDatasetCatalog(catalog);
        const test::TrainedMoons moons = test::TrainMoonsMlp(dataset, 40);

        // Before Run Test: a training sample, no test rows.
        TrainedBoundary before = LoadTrainedBoundary(Request(moons, dataset->GetName(), 1, nullptr));
        Check(before.problem.empty() && before.hold, "the model and its rows load: " + before.problem);
        Check(before.model.features == std::vector<std::string>({"x1", "x2"}), "the model's inputs by name");
        Check(before.test.x.empty() && before.fit.x.size() == 280, "280 training rows, no test rows");
        const BoundaryMap sample = Draw(before, BoundaryRowsOnTop::Test);
        Check(sample.no_test_rows && Has(sample.notice, "Run Test"), "no test rows yet says Run Test: " + sample.notice);
        Check(sample.header.find("network 2-16-16-2") != std::string::npos, "the header names the network: " + sample.header);

        // A second claim waits for the first.
        std::string busy;
        Check(!ActiveModelUse::TryClaim("Explain", false, false, &busy), "the boundary holds the model");
        before = TrainedBoundary{};
        auto explain = ActiveModelUse::TryClaim("Explain", false, false, &busy);
        Check(explain != nullptr, "released with the result");
        const TrainedBoundary waiting = LoadTrainedBoundary(Request(moons, dataset->GetName(), 1, nullptr));
        Check(waiting.busy && Has(waiting.problem, "Explain"), "a held claim gives the busy words: " + waiting.problem);
        {
            // The plot is told it was busy (the Plot window asks again by itself).
            BoundarySource src;
            src.trained = [&](const std::function<bool()>& stop) {
                return LoadTrainedBoundary(Request(moons, dataset->GetName(), 1, nullptr), stop);
            };
            BoundarySettings settings;
            settings.grid = kBoundaryGridMin;
            const Prepared busy_plot = PrepareDecisionBoundary(PlotSpec{}, src, settings);
            Check(busy_plot.busy && !busy_plot.boundary && Has(busy_plot.problem, "drawn when it has finished"),
                  "a busy model: no plot, marked busy: " + busy_plot.problem);
        }
        explain.reset();

        // The axes say which units they are in: the Data Input's as they are,
        // or the table steps before training made (a scaler).
        {
            BoundarySource src;
            src.model_node = "Dense 3";
            src.trained = [&](const std::function<bool()>& stop) {
                return LoadTrainedBoundary(Request(moons, dataset->GetName(), 1, nullptr), stop);
            };
            PlotSpec spec;
            BoundarySettings settings;
            settings.grid = kBoundaryGridMin;
            const Prepared raw = PrepareDecisionBoundary(spec, src, settings);
            Check(raw.problem.empty() && !raw.busy && raw.boundary && Has(raw.boundary->caption, "Real units") &&
                      raw.boundary->before_model.empty(),
                  "no step before training: real units");
            src.before_model = "Standard Scaler";
            const Prepared prepared = PrepareDecisionBoundary(spec, src, settings);
            Check(prepared.problem.empty() && prepared.boundary &&
                      prepared.boundary->before_model == "Standard Scaler" &&
                      Has(prepared.boundary->before_note, "not the Data Input's") &&
                      Has(prepared.boundary->caption, "after Standard Scaler"),
                  "a scaler before training: its units, said so: " + (prepared.boundary ? prepared.boundary->caption : prepared.problem));
        }

        // A window closed while the rows load: nothing is drawn, the claim is let go.
        {
            const TrainedBoundary stopped =
                LoadTrainedBoundary(Request(moons, dataset->GetName(), 1, nullptr), []() { return true; });
            Check(!stopped.hold && stopped.fit.x.empty() && !stopped.model.predict && Has(stopped.problem, "Stopped"),
                  "a stop ends the load: " + stopped.problem);
            std::string held;
            Check(ActiveModelUse::TryClaim("Explain", false, false, &held) != nullptr, "the stopped load let go of the model");
        }

        // What both places draw (slice S3): not trained, changed, tested.
        {
            NetworkBoundaryInputs none = Inputs(moons, dataset->GetName(), 1, nullptr);
            none.model.reset();
            none.trained.reset();
            const NetworkBoundary untrained = MakeNetworkBoundary(none);
            Check(!untrained.trained && !untrained.boundary && Has(untrained.reason, "Not trained yet") &&
                      Has(untrained.reason, "Dense 3"),
                  "no model: Not trained yet, naming the layer: " + untrained.reason);
            NetworkBoundaryInputs in = Inputs(moons, dataset->GetName(), 1, nullptr);
            NetworkBoundary same = MakeNetworkBoundary(in);
            Check(same.trained && !same.changed && !same.tested && same.refusal.empty() && same.boundary &&
                      !same.boundary->test_rows,
                  "the graph it was trained on, no test yet");
            in.graph_fingerprint = "graph-b";
            Check(MakeNetworkBoundary(in).changed, "another graph: changed");
            in.graph_fingerprint = in.model_fingerprint = "";
            Check(MakeNetworkBoundary(in).changed, "a model without a fingerprint counts as changed");
            in = Inputs(moons, dataset->GetName(), 1, nullptr);
            in.place = BoundaryPlace::ModelWindow;
            in.trained->input_shape = {28, 28, 1};
            const NetworkBoundary image = MakeNetworkBoundary(in);
            Check(image.to_projector && Has(image.refusal, "Projector tab"), "an image model's refusal in the Model window");

            // Two drawings of one source read the rows once: the second only
            // asks which table is registered under the name.
            const NetworkBoundary network = MakeNetworkBoundary(Inputs(moons, dataset->GetName(), 1, nullptr));
            size_t lookups = 0;
            GraphDatasetCatalog counting;
            counting.arrow_dataset = [dataset, &lookups](const std::string& name) {
                ++lookups;
                return name == dataset->GetName() ? dataset : nullptr;
            };
            SetGraphDatasetCatalog(counting);
            BoundaryMap first;
            size_t first_lookups = 0;
            {
                const TrainedBoundary one = network.boundary->trained({});
                Check(one.problem.empty(), "the first drawing reads the rows: " + one.problem);
                first = Draw(one, BoundaryRowsOnTop::Training);
                first_lookups = lookups;
            }
            lookups = 0;
            {
                const TrainedBoundary two = network.boundary->trained({});
                Check(two.problem.empty() && two.fit.x.size() == 280 && lookups < first_lookups,
                      "the second drawing reads no rows: " + two.problem);
                Check(SameMap(first, Draw(two, BoundaryRowsOnTop::Training)), "two drawings, the same map");
            }
            {
                // A Data Input applied again: another table under the same
                // name. The next drawing of the same source reads it.
                const auto again = test::MoonsDataset(200, 21, 50.0, 0.2, dataset->GetName());
                GraphDatasetCatalog applied;
                applied.arrow_dataset = [again](const std::string& name) { return name == again->GetName() ? again : nullptr; };
                SetGraphDatasetCatalog(applied);
                const TrainedBoundary three = network.boundary->trained({});
                Check(three.problem.empty() && three.fit.x.size() == 140,
                      "a table registered again under the same name is read again: " + std::to_string(three.fit.x.size()) +
                          " " + three.problem);
            }
            SetGraphDatasetCatalog(GraphDatasetCatalog{});
            {
                const NetworkBoundary fresh = MakeNetworkBoundary(Inputs(moons, dataset->GetName(), 1, nullptr));
                const TrainedBoundary unread = fresh.boundary->trained({});
                Check(Has(unread.problem, "not loaded"), "a new source reads the rows (the table is gone): " + unread.problem);
            }
            SetGraphDatasetCatalog(catalog);
        }

        // Run Test, then the plot's test rows are the test's.
        TestExecutor run(moons.trained, dataset, "label", TestDatasetScope::ConfiguredTestSplit);
        run.SetModel(moons.model);
        run.Test(32);
        const TestingMetrics metrics = run.GetMetrics();
        size_t wrong = 0;
        for (size_t i = 0; i < metrics.predictions.size(); ++i) wrong += metrics.predictions[i] != metrics.ground_truth[i];
        const auto predictions = PredictionsTableFromMetrics(metrics, 7);
        Check(predictions && TestPredictionsModelSerial(*predictions) == 7, "the test's table keeps the model serial");

        {
            // The claim is held while a drawn result lives: this one ends here.
            const TrainedBoundary other_model = LoadTrainedBoundary(Request(moons, dataset->GetName(), 8, predictions));
            Check(other_model.problem.empty() && other_model.test.x.empty(), "another model's test is not drawn");
        }
        {
            // Tested by the model's serial: the test drawn, or not (another model's).
            const NetworkBoundary tested = MakeNetworkBoundary(Inputs(moons, dataset->GetName(), 7, predictions));
            Check(tested.tested && tested.test == predictions.get() && tested.boundary->test_rows == predictions &&
                      tested.boundary->test_node == "Run Test" && tested.boundary->test_dataset == kTestPredictionsDataset,
                  "the test of this model is drawn");
            const NetworkBoundary other = MakeNetworkBoundary(Inputs(moons, dataset->GetName(), 8, predictions));
            Check(!other.tested && other.test == nullptr && !other.boundary->test_rows, "another model's test is not");
        }


        // Row numbers that cannot be found (missing, negative, not whole,
        // past the table) are left out and counted, the others drawn.
        {
            const std::vector<double> kept = ArrowNumbers(predictions->GetColumnByName("row_id"));
            std::vector<double> ids = kept;
            ids[0] = std::nan("");
            ids[1] = -1.0;
            ids[2] = 2.5;
            ids[3] = 1.0e9;
            const TrainedBoundary broken = LoadTrainedBoundary(Request(moons, dataset->GetName(), 7, WithRowIds(predictions, ids)));
            Check(broken.problem.empty() && broken.test.left_out == 4 && broken.test.x.size() == kept.size() - 4,
                  "four test rows left out, the others read: " + std::to_string(broken.test.left_out) + " / " +
                      std::to_string(broken.test.x.size()));
            const BoundaryMap some = Draw(broken, BoundaryRowsOnTop::Test);
            Check(some.test_rows && Has(some.summary, "4 left out (row not found)"),
                  "the summary counts them: " + some.summary);
        }
        {
            const std::vector<double> kept = ArrowNumbers(predictions->GetColumnByName("row_id"));
            const TrainedBoundary none =
                LoadTrainedBoundary(Request(moons, dataset->GetName(), 7,
                                            WithRowIds(predictions, std::vector<double>(kept.size(), std::nan("")))));
            Check(none.problem.empty() && none.test.x.empty() && none.test.left_out == kept.size(),
                  "no test row can be found");
            const BoundaryMap nothing = Draw(none, BoundaryRowsOnTop::Test);
            Check(nothing.no_test_rows && Has(nothing.notice, "could be found") &&
                      Has(nothing.summary, "test rows not found"),
                  "the notice says the test's rows were not found: " + nothing.notice);
        }

        const TrainedBoundary after = LoadTrainedBoundary(Request(moons, dataset->GetName(), 7, predictions));
        Check(after.problem.empty(), "loads with the test: " + after.problem);
        const BoundaryMap tested = Draw(after, BoundaryRowsOnTop::Test);
        Check(tested.test_rows && tested.rows_in_set == metrics.ground_truth.size(),
              "the test rows are the test's: " + std::to_string(tested.rows_in_set));
        Check(tested.wrong == wrong, "the wrong count is the test's: " + std::to_string(tested.wrong) + " vs " +
                                         std::to_string(wrong));
        Check(std::fabs(tested.accuracy - metrics.test_accuracy) < 1e-6, "the accuracy is the test's");
        std::cout << "  moons network: " << metrics.ground_truth.size() << " test rows, " << wrong << " wrong, accuracy "
                  << metrics.test_accuracy << "\n";

        // The grid's class is the model's class on a batcher batch of the same rows.
        auto set = BuildArrowTrainingBatchers(moons.trained, dataset, "label", 64);
        ApplyNormalization(moons.trained.preprocessing, *set.arrow_test);
        std::vector<size_t> items;
        for (size_t i = 0; i < 40; ++i) items.push_back(i * 9);
        const auto batch = set.arrow_test->GetSourceSamples(items);
        Check(batch.has_value(), "a batch of the rows");
        moons.model->SetTraining(false);
        const Tensor out = moons.model->Forward(batch->data);
        const float* o = out.ReadData<float>();
        const auto mode = ClassificationDecisionModeForLoss(moons.trained.loss_type);
        const auto table = dataset->GetArrowTable();
        const auto x1 = std::static_pointer_cast<arrow::DoubleArray>(table->GetColumnByName("x1")->chunk(0));
        const auto x2 = std::static_pointer_cast<arrow::DoubleArray>(table->GetColumnByName("x2")->chunk(0));
        BoundaryMatrix raw;
        for (const size_t i : items) raw.push_back({x1->Value(static_cast<int64_t>(i)), x2->Value(static_cast<int64_t>(i))});
        std::vector<int> labels;
        BoundaryMatrix probabilities;
        std::string error;
        Check(!after.model.predict({{1.0, 2.0}, {3.0}}, labels, probabilities, error) && !error.empty() &&
                  labels.empty() && probabilities.empty(), "ragged grid rows are refused before prediction");
        Check(!after.model.predict({{1.0, 1e300}}, labels, probabilities, error) &&
                  error.find("Float32") != std::string::npos, "grid values must fit the trained input");
        Check(after.model.predict(raw, labels, probabilities, error) && error.empty(), "the grid model runs: " + error);
        for (size_t r = 0; r < items.size(); ++r)
            Check(labels[r] == ClassificationPredictedClass(o + r * 2, 2, mode), "row " + std::to_string(items[r]) +
                                                                                     ": the grid's class is the model's");
        const std::string device_error = test::TrainingDeviceProblem();
        Check(device_error.empty(), device_error);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_neural_boundary_source: all checks passed\n";
    return 0;
}
