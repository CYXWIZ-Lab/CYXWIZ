// The decision boundary of a network trained in the Engine (TOFIX134,
// decision boundary slice S2): a Dense 2-16-16-2 trained on two moons with
// Normalize "From the training rows". Before Run Test the dots are a
// training sample; after it the plot's test rows and wrong count are the
// test's; the grid's class is the model's class on the same row from a
// batcher batch; each refusal says why; a held claim gives the busy words.

#include "../src/core/active_model_use.h"
#include "../src/core/classification_decision.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/plot/neural_boundary_source.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_predictions_metrics.h"
#include "../src/core/test_predictions_table.h"
#include "../src/core/training_batcher_setup.h"
#include "support/moons_mlp_fixture.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::plot;

namespace {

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
    TrainingConfiguration metric = t;
    metric.metric_learning_graph.detected = true;
    Check(Has(NeuralBoundaryRefusal(metric, 2), "metric learning") && Has(NeuralBoundaryRefusal(metric, 2), "Projector"),
          "metric learning points to the Projector");
    Check(Has(NeuralBoundaryRefusal(t, 2, true), "sparse"), "sparse rows are refused");
    Check(Has(NeuralBoundaryRefusal(t, 1), "one feature"), "one feature is refused");
}

}  // namespace

int main() {
    try {
        CheckRefusals();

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
        explain.reset();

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
        Check(after.model.predict(raw, labels, probabilities, error), "the grid model runs: " + error);
        for (size_t r = 0; r < items.size(); ++r)
            Check(labels[r] == ClassificationPredictedClass(o + r * 2, 2, mode), "row " + std::to_string(items[r]) +
                                                                                     ": the grid's class is the model's");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_neural_boundary_source: all checks passed\n";
    return 0;
}
