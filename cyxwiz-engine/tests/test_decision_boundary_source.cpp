// The decision boundary of the Engine's fitted classic models (TOFIX134,
// decision boundary slice S1): the trainers fit on the example's files
// (examples/cyxgraph/decision_boundary), save their model, and the plot runs
// that model on the grid and on the test rows. The counts are the ones
// scikit-learn gives on the same files (make_data.py prints them), and the
// test rows' predictions are the Classic Model Predictor's.

#include "../src/core/node_executors/classic_model_predictor_operator.h"
#include "../src/core/node_executors/knn_operator.h"
#include "../src/core/node_executors/logistic_regression_operator.h"
#include "../src/core/node_executors/naive_bayes_operator.h"
#include "../src/core/node_executors/svm_operators.h"
#include "../src/core/node_executors/tree_model_artifact.h"
#include "../src/core/plot/decision_boundary_source.h"
#include "../src/core/plot/plot_arrow_source.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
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

// A CSV of numbers with one text or number label column (the example's files).
std::shared_ptr<arrow::Table> ReadCsv(const fs::path& path, const std::string& text_column = "") {
    std::ifstream in(path);
    Check(in.good(), "open " + path.string());
    std::string line;
    std::getline(in, line);
    std::vector<std::string> names;
    {
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) names.push_back(cell);
    }
    std::vector<std::vector<double>> numbers(names.size());
    std::vector<std::string> text;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        for (size_t c = 0; c < names.size() && std::getline(ss, cell, ','); ++c) {
            if (names[c] == text_column) text.push_back(cell);
            else numbers[c].push_back(std::strtod(cell.c_str(), nullptr));
        }
    }
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (size_t c = 0; c < names.size(); ++c) {
        std::shared_ptr<arrow::Array> array;
        if (names[c] == text_column) {
            arrow::StringBuilder b;
            Check(b.AppendValues(text).ok() && b.Finish(&array).ok(), "text column");
            fields.push_back(arrow::field(names[c], arrow::utf8()));
        } else {
            arrow::DoubleBuilder b;
            Check(b.AppendValues(numbers[c]).ok() && b.Finish(&array).ok(), "number column");
            fields.push_back(arrow::field(names[c], arrow::float64()));
        }
        arrays.push_back(array);
    }
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

// Fits `op` on `train` (its model saved to `model`), runs the Classic Model
// Predictor on `test`; returns the predictor's table.
template <typename Op>
std::shared_ptr<arrow::Table> FitAndTest(Op& op, std::map<std::string, std::string> params, const fs::path& model,
                                         const std::shared_ptr<arrow::Table>& train, const std::shared_ptr<arrow::Table>& test,
                                         const std::string& what) {
    std::string error;
    params["model_path"] = model.string();
    Check(op.Configure(params, error), what + " configures: " + error);
    auto fitted = op.Apply(train);
    Check(fitted.ok(), what + " fits: " + fitted.status().ToString());
    ClassicModelPredictorOperator predictor;
    Check(predictor.Configure({{"model_path", model.string()}, {"prediction_col", "predicted"}}, error), "predictor configures: " + error);
    auto tested = predictor.Apply(test);
    Check(tested.ok(), what + " predicts: " + tested.status().ToString());
    return *tested;
}

// The Classic Model Predictor's wrong rows (its "predicted" column against `target`).
size_t PredictorWrong(const std::shared_ptr<arrow::Table>& t, const std::string& target) {
    const Source s = SourceFromArrow(*t, {target, "predicted"});
    size_t wrong = 0;
    for (size_t i = 0; i < s.columns[0].size(); ++i) {
        const bool same = s.columns[0].numeric && s.columns[1].numeric ? s.columns[0].numbers[i] == s.columns[1].numbers[i]
                          : !s.columns[0].numeric && !s.columns[1].numeric ? s.columns[0].text[i] == s.columns[1].text[i]
                                                                             : false;
        if (!same) ++wrong;
    }
    return wrong;
}

// `table` with x1 and x2 as (x - mean) / std of `train`'s (a Standard Scaler
// fitted on the training rows); `mean_std` gets the four numbers.
std::shared_ptr<arrow::Table> Standardized(const std::shared_ptr<arrow::Table>& train, const std::shared_ptr<arrow::Table>& table,
                                           std::vector<double>& mean_std) {
    mean_std.clear();
    auto out = table;
    for (const char* name : {"x1", "x2"}) {
        const auto values = [](const std::shared_ptr<arrow::Table>& t, const char* column) {
            const auto chunk = std::static_pointer_cast<arrow::DoubleArray>(t->GetColumnByName(column)->chunk(0));
            return std::vector<double>(chunk->raw_values(), chunk->raw_values() + chunk->length());
        };
        const auto fit = values(train, name);
        double mean = 0, var = 0;
        for (double v : fit) mean += v;
        mean /= static_cast<double>(fit.size());
        for (double v : fit) var += (v - mean) * (v - mean);
        const double sd = std::sqrt(var / static_cast<double>(fit.size()));
        mean_std.push_back(mean);
        mean_std.push_back(sd);
        std::vector<double> scaled;
        for (double v : values(table, name)) scaled.push_back((v - mean) / sd);
        arrow::DoubleBuilder b;
        std::shared_ptr<arrow::Array> array;
        Check(b.AppendValues(scaled).ok() && b.Finish(&array).ok(), "scaled column");
        const int at = out->schema()->GetFieldIndex(name);
        out = *out->SetColumn(at, arrow::field(name, arrow::float64()), std::make_shared<arrow::ChunkedArray>(array));
    }
    return out;
}

}  // namespace

int main() {
    const fs::path examples = fs::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "decision_boundary";
    const fs::path tmp = fs::temp_directory_path() / "cyxwiz_decision_boundary_source_test";
    fs::create_directories(tmp);
    const auto moons_train = ReadCsv(examples / "moons_train.csv");
    const auto moons_test = ReadCsv(examples / "moons_test.csv");
    Check(moons_train->num_rows() == 320 && moons_test->num_rows() == 80, "the moons files: 320 and 80 rows");

    BoundarySettings settings;  // a slice, probability shading, test rows, grid 200
    const auto run = [&](const fs::path& model, const std::shared_ptr<arrow::Table>& fit,
                         const std::shared_ptr<arrow::Table>& test, const std::string& target, const std::string& name) {
        BoundarySource src;
        src.model_path = model.string();
        src.model_node = name;
        src.target_column = target;
        src.fit_rows = fit;
        src.test_rows = test;
        src.test_node = "Classic Model Predictor";
        PlotSpec spec;
        spec.kind = Kind::DecisionBoundary;
        return PrepareDecisionBoundary(spec, src, settings);
    };

    // SVM (rbf, C 3, with probabilities): 3 of 80 test rows wrong, as scikit-learn.
    {
        SVMClassifierOperator op;
        const fs::path model = tmp / "svm.json";
        const auto tested = FitAndTest(op, {{"target_col", "label"}, {"C", "3"}, {"probability_columns", "true"}}, model,
                                       moons_train, moons_test, "SVM");
        const Prepared p = run(model, moons_train, tested, "label", "SVM Classifier");
        Check(p.problem.empty() && p.boundary, "SVM boundary drawn: " + p.problem);
        const BoundaryMap& m = *p.boundary;
        Check(m.rows_in_set == 80 && m.rows_counted == 80, "80 test rows with a class");
        Check(m.wrong == PredictorWrong(tested, "label"), "the plot's wrong rows are the predictor's");
        Check(m.wrong == 3, "SVM: 3 wrong (scikit-learn: 3), got " + std::to_string(m.wrong));
        Check(m.summary == "80 test rows \xC2\xB7 3 wrong \xC2\xB7 accuracy 96.2%", "summary: " + m.summary);
        Check(m.fit_rows_of == 0 && m.test_rows_of == 0, "every row read: no sample");
        // Results kept on disk are read as a sample: the plot says of how many.
        {
            BoundarySource sampled;
            sampled.model_path = model.string();
            sampled.model_node = "SVM Classifier";
            sampled.target_column = "label";
            sampled.fit_rows = moons_train;
            sampled.test_rows = tested;
            sampled.fit_rows_total = 3200;
            sampled.test_rows_total = 800;
            PlotSpec sampled_spec;
            sampled_spec.kind = Kind::DecisionBoundary;
            const Prepared s = PrepareDecisionBoundary(sampled_spec, sampled, settings);
            Check(s.boundary && s.boundary->fit_rows_of == 3200 && s.boundary->test_rows_of == 800 &&
                      s.boundary->summary.rfind("80 test rows (sample of 800) \xC2\xB7 3 wrong", 0) == 0,
                  "a sample says of how many rows: " + (s.boundary ? s.boundary->summary : s.problem));
            BoundarySettings training = settings;
            training.rows = BoundaryRowsOnTop::Training;
            const Prepared tr = PrepareDecisionBoundary(sampled_spec, sampled, training);
            Check(tr.boundary && tr.boundary->summary.rfind("320 training rows (sample of 3,200)", 0) == 0,
                  "a training sample of a sample: " + (tr.boundary ? tr.boundary->summary : tr.problem));
        }
        Check(m.shading == BoundaryShading::Probability && m.grid == 200 && m.cell_class.size() == 40000, "probability shading on 200 x 200");
        Check(m.header == "Decision boundary \xC2\xB7 SVM (rbf kernel) \xC2\xB7 2 features \xC2\xB7 grid 200 \xC3\x97 200", "header: " + m.header);
        Check(m.classes.size() == 2 && m.classes[0] == "0" && m.classes[1] == "1", "classes 0 and 1");
        Check(!m.edges.empty(), "the decision changes inside the grid");
        // The range: the rows' x1 / x2 widened by a tenth each side.
        Check(m.x_min < -1.0 && m.x_max > 2.0, "x range covers the moons");

        // Without probabilities: classes, and the caption says why.
        SVMClassifierOperator plain;
        const fs::path plain_model = tmp / "svm_plain.json";
        const auto plain_tested = FitAndTest(plain, {{"target_col", "label"}, {"C", "3"}}, plain_model, moons_train, moons_test, "SVM plain");
        const Prepared q = run(plain_model, moons_train, plain_tested, "label", "SVM Classifier");
        Check(q.boundary && q.boundary->shading == BoundaryShading::Class && Has(q.boundary->caption, "without Probability columns"),
              "an SVM without probabilities draws classes");
        Check(q.boundary->no_probabilities == "the SVM was fitted without Probability columns",
              "the window says why Probability is not drawn: " + q.boundary->no_probabilities);

        // No test rows: a training sample, and the plot says so.
        const Prepared t = run(model, moons_train, nullptr, "label", "SVM Classifier");
        Check(t.boundary && !t.boundary->test_rows && t.boundary->points.size() == 320 && Has(t.boundary->notice, "No test rows yet"),
              "no test rows: the 320 training rows");
    }

    // A Standard Scaler fitted on the training rows before the SVM (TOFIX253
    // 1.6): real units, each grid point through the scaler; the same wrong
    // rows as the predictor on the scaled test rows. Not exact: scaled axes.
    {
        std::vector<double> ms;
        const auto train = Standardized(moons_train, moons_train, ms);
        const auto test = Standardized(moons_train, moons_test, ms);
        SVMClassifierOperator op;
        const fs::path model = tmp / "svm_scaled.json";
        const auto tested = FitAndTest(op, {{"target_col", "label"}, {"C", "3"}}, model, train, test, "SVM on scaled rows");
        BoundarySource src;
        src.model_path = model.string();
        src.model_node = "SVM Classifier";
        src.target_column = "label";
        src.fit_rows = train;
        src.test_rows = tested;
        src.test_node = "Classic Model Predictor";
        src.before_model = "Standard Scaler, fitted on the training rows";
        src.steps_word = "the scaler";
        src.real_units = true;
        src.fit_raw_rows = moons_train;
        src.test_raw_rows = moons_test;
        int calls = 0;
        int setups = 0;
        src.to_model = [ms, &calls, &setups](const std::vector<std::string>& features, const arrow::Table&,
                                             std::string&) -> BoundarySource::ToModel {
            ++setups;
            return [ms, &calls, features](const BoundaryMatrix& rows, BoundaryMatrix& out, std::string&) {
                ++calls;
                out = rows;
                for (auto& row : out)
                    for (size_t f = 0; f < features.size(); ++f) row[f] = (row[f] - ms[2 * f]) / ms[2 * f + 1];
                return true;
            };
        };
        PlotSpec spec;
        spec.kind = Kind::DecisionBoundary;
        const Prepared p = PrepareDecisionBoundary(spec, src, settings);
        Check(p.problem.empty() && p.boundary, "real units: " + p.problem);
        const BoundaryMap& m = *p.boundary;
        Check(calls > 0 && m.wrong == PredictorWrong(tested, "label"), "real units: the predictor's wrong rows");
        Check(setups == 1 && calls > 1, "the steps are set up once for the drawing, then take every chunk");
        const auto x1 = [](const std::shared_ptr<arrow::Table>& t, size_t row) {
            return std::static_pointer_cast<arrow::DoubleArray>(t->GetColumnByName("x1")->chunk(0))->Value(static_cast<int64_t>(row - 1));
        };
        Check(!m.points.empty() && m.points[0].x == x1(moons_test, m.points[0].row) && m.x_label == "x1",
              "real units: the rows sit at the moons' own x1");
        Check(m.before_model == "Standard Scaler, fitted on the training rows" && !m.scaled_axes, "before the model");
        Check(m.before_note == "The grid is in real units: each grid point goes through the scaler, then the model. The "
                               "axes read real x1 and x2.",
              "real units note: " + m.before_note);
        // In real units a sample is counted on the rows before the steps.
        src.fit_rows_total = 3200;
        src.test_rows_total = 900;
        src.test_raw_rows_total = 800;
        const Prepared counted = PrepareDecisionBoundary(spec, src, settings);
        Check(counted.boundary && counted.boundary->fit_rows_of == 0 && counted.boundary->test_rows_of == 800,
              "real units: the raw tables' counts");
        src.fit_rows_total = src.test_rows_total = src.test_raw_rows_total = 0;

        // The test rows' real units unknown (the predictor does not read
        // them through a copy of the scaler): the predictor's own rows, on
        // scaled axes, never the training rows' units mixed with the test's.
        src.test_raw_rows = nullptr;
        const Prepared u = PrepareDecisionBoundary(spec, src, settings);
        Check(u.boundary && u.boundary->scaled_axes && u.boundary->x_label == "x1 (scaled)" &&
                  u.boundary->rows_in_set == 80 && !u.boundary->points.empty() &&
                  u.boundary->points[0].x == x1(test, u.boundary->points[0].row) &&
                  u.boundary->before_note == "The test rows before the scaler could not be read, so the axes show the "
                                             "values the model sees, labelled scaled.",
              "no raw test rows: the predictor's rows on scaled axes: " + (u.boundary ? u.boundary->before_note : u.problem));
        src.test_raw_rows = moons_test;

        // Steps that cannot be set up (a saved column the rows do not have):
        // scaled axes, with the reason.
        auto working = src.to_model;
        src.to_model = [](const std::vector<std::string>&, const arrow::Table&, std::string& error) -> BoundarySource::ToModel {
            error = "Standard Scaler also scales 'label', which the rows before it give no numbers for";
            return {};
        };
        const Prepared v = PrepareDecisionBoundary(spec, src, settings);
        Check(v.boundary && v.boundary->scaled_axes &&
                  v.boundary->before_note == "Standard Scaler also scales 'label', which the rows before it give no numbers "
                                             "for, so the axes show the values the model sees, labelled scaled.",
              "steps that cannot be set up: scaled axes: " + (v.boundary ? v.boundary->before_note : v.problem));
        src.to_model = working;

        src.real_units = false;
        src.to_model = nullptr;
        src.before_model = "PCA, fitted on the training rows";
        src.scaled_reason = "PCA cannot be undone exactly";
        const Prepared q = PrepareDecisionBoundary(spec, src, settings);
        Check(q.boundary && q.boundary->scaled_axes && q.boundary->x_label == "x1 (scaled)" &&
                  q.boundary->y_label == "x2 (scaled)" && !q.boundary->points.empty() &&
                  q.boundary->points[0].x == x1(test, q.boundary->points[0].row),
              "not exact: the values the model sees, labelled scaled");
        Check(q.boundary->before_note == "PCA cannot be undone exactly, so the axes show the values the model sees, labelled scaled." &&
                  Has(q.boundary->caption, "The axes are scaled: the values the model sees, after PCA, fitted on the training rows."),
              "not exact: the note and the caption say so");
    }

    // Logistic regression: 7 wrong; KNN (k 15): 3 wrong (scikit-learn: the same).
    {
        LogisticRegressionOperator op;
        const fs::path model = tmp / "logistic.json";
        const auto tested = FitAndTest(op, {{"target_col", "label"}}, model, moons_train, moons_test, "Logistic");
        const Prepared p = run(model, moons_train, tested, "label", "Logistic Regression");
        Check(p.boundary && p.boundary->wrong == 7 && p.boundary->wrong == PredictorWrong(tested, "label"),
              "logistic: 7 wrong (scikit-learn: 7)");
        // A straight line: every boundary piece near one line.
        Check(p.boundary->edges.size() >= 4, "logistic boundary");
    }
    {
        KNNClassifierOperator op;
        const fs::path model = tmp / "knn.json";
        const auto tested = FitAndTest(op, {{"target_col", "label"}, {"n_neighbors", "15"}}, model, moons_train, moons_test, "KNN");
        const Prepared p = run(model, moons_train, tested, "label", "KNN Classifier");
        Check(p.boundary && p.boundary->wrong == 3 && p.boundary->wrong == PredictorWrong(tested, "label"), "KNN 15: 3 wrong (scikit-learn: 3)");
        Check(Has(p.boundary->header, "KNN (k 15, uniform)"), "KNN header: " + p.boundary->header);
    }

    // Five features, five text classes (customer segments): the slice holds
    // three at their training median; the PCA map keeps 50.7% and 23.7%.
    {
        const auto train = ReadCsv(examples / "segments_train.csv", "segment");
        const auto test = ReadCsv(examples / "segments_test.csv", "segment");
        Check(train->num_rows() == 186 && test->num_rows() == 62, "segments: 186 and 62 rows");
        NaiveBayesClassifierOperator op;
        const fs::path model = tmp / "nb.json";
        const auto tested = FitAndTest(op, {{"target_col", "segment"}}, model, train, test, "Naive Bayes");
        settings.x_feature = "visits";
        settings.y_feature = "basket_size";
        const Prepared p = run(model, train, tested, "segment", "Naive Bayes");
        Check(p.boundary && p.problem.empty(), "segments boundary: " + p.problem);
        const BoundaryMap& m = *p.boundary;
        Check(m.classes.size() == 5 && m.classes[0] == "delta" && m.wrong == 0 && m.rows_counted == 62,
              "Naive Bayes: all 62 test rows right (scikit-learn: 0 wrong)");
        Check(m.held.size() == 3 && m.held[0].first == "returns" && std::abs(m.held[0].second - 4.47625) < 1e-9 &&
                  m.held[1].first == "age" && std::abs(m.held[1].second - 47.773) < 1e-9 && std::abs(m.held[2].second - 50.405) < 1e-9,
              "held at the training medians (numpy: returns 4.47625, age 47.773, spend 50.405)");
        Check(Has(m.caption, "A slice: visits and basket_size vary; returns 4.476, age 47.77, and spend 50.41 are held at their training median."),
              "caption: " + m.caption);
        settings.view = BoundaryView::PcaMap;
        const Prepared pca = run(model, train, tested, "segment", "Naive Bayes");
        Check(pca.boundary && pca.problem.empty(), "PCA map: " + pca.problem);
        Check(std::abs(pca.boundary->pc_variance[0] - 50.735) < 0.01 && std::abs(pca.boundary->pc_variance[1] - 23.731) < 0.01,
              "PC1 50.7%, PC2 23.7% (scikit-learn on the scaled training rows)");
        Check(pca.boundary->x_label == "PC1 (50.7% of the variance)" && pca.boundary->points.size() == 62, "PCA labels and rows");
        settings = BoundarySettings{};
    }

    // A tree model: classes only.
    {
        DecisionTreeModel tree;
        std::vector<DecisionTreeNode> nodes(3);
        nodes[0] = {false, 0, 0.5, 1, 2, 0, 0.5, 320};
        nodes[1] = {true, -1, 0, -1, -1, 0, 0, 160};
        nodes[2] = {true, -1, 0, -1, -1, 1, 0, 160};
        tree.SetNodes(nodes);
        tree.SetFeatureNames({"x1", "x2"});
        tree.SetClassLabels({"0", "1"}, true);
        const fs::path model = tmp / "tree.json";
        std::string error;
        Check(SaveDecisionTreeModelArtifact(tree, model.string(), &error), "save tree: " + error);
        const Prepared p = run(model, moons_train, nullptr, "label", "Decision Tree");
        Check(p.boundary && p.boundary->shading == BoundaryShading::Class && Has(p.boundary->header, "Decision tree"), "a tree: classes");
        // Every boundary piece is the split x1 = 0.5 (within a cell).
        const double cell = (p.boundary->x_max - p.boundary->x_min) / p.boundary->grid;
        for (size_t i = 0; i < p.boundary->edges.size(); i += 4)
            Check(std::abs(p.boundary->edges[i] - 0.5) <= cell && p.boundary->edges[i] == p.boundary->edges[i + 2], "the split at x1 = 0.5");
    }

    // What cannot be drawn.
    {
        BoundarySource none;
        PlotSpec spec;
        spec.kind = Kind::DecisionBoundary;
        Check(Has(PrepareDecisionBoundary(spec, none, settings).problem, "needs a fitted classifier"), "no model");
        none.model_path = (tmp / "svm.json").string();
        none.image_data = true;
        Check(Has(PrepareDecisionBoundary(spec, none, settings).problem, "not available for this model"), "an image model");
        SVMRegressorOperator svr;
        const fs::path model = tmp / "svr.json";
        std::string error;
        Check(svr.Configure({{"target_col", "label"}, {"model_path", model.string()}}, error), "SVR configures: " + error);
        Check(svr.Apply(moons_train).ok(), "SVR fits");
        BoundarySource reg;
        reg.model_path = model.string();
        reg.model_node = "SVM Regressor";
        reg.fit_rows = moons_train;
        Check(Has(PrepareDecisionBoundary(spec, reg, settings).problem, "predicts numbers, not classes"), "a regressor");
        // Gradient Boosting with the objective numbers is a regressor too.
        GradientBoostingRegressionTree stump;
        stump.SetNodes({GradientBoostingRegressionNode{true, -1, 0.0, -1, -1, 0.25}});
        GradientBoostingModel boosted;
        boosted.SetObjective(GradientBoostingObjective::Numbers);
        boosted.SetInitialScores({0.5});
        boosted.SetTrees({{stump}});
        boosted.SetFeatureNames({"x1", "x2"});
        const fs::path boosted_path = tmp / "boosted_numbers.json";
        Check(SaveGradientBoostingModelArtifact(boosted, boosted_path.string(), &error), "save boosted numbers: " + error);
        BoundarySource boosted_numbers;
        boosted_numbers.model_path = boosted_path.string();
        boosted_numbers.model_node = "Gradient Boosting";
        boosted_numbers.fit_rows = moons_train;
        Check(Has(PrepareDecisionBoundary(spec, boosted_numbers, settings).problem, "predicts numbers, not classes"),
              "a numbers boosting model");
        // And with time to event: its risk is a number too.
        boosted.SetObjective(GradientBoostingObjective::TimeToEvent);
        const fs::path timed_path = tmp / "boosted_time_to_event.json";
        Check(SaveGradientBoostingModelArtifact(boosted, timed_path.string(), &error), "save boosted time to event: " + error);
        BoundarySource boosted_timed;
        boosted_timed.model_path = timed_path.string();
        boosted_timed.model_node = "Gradient Boosting";
        boosted_timed.fit_rows = moons_train;
        Check(Has(PrepareDecisionBoundary(spec, boosted_timed, settings).problem, "predicts numbers, not classes"),
              "a time-to-event boosting model");
        BoundarySource wrong_rows;
        wrong_rows.model_path = (tmp / "nb.json").string();
        wrong_rows.model_node = "Naive Bayes";
        wrong_rows.fit_rows = moons_train;
        Check(Has(PrepareDecisionBoundary(spec, wrong_rows, settings).problem, "have no column visits"), "rows without the features");
    }

    fs::remove_all(tmp);
    std::cout << "test_decision_boundary_source: all checks passed\n";
    return 0;
}
