#include "decision_boundary_source.h"

#include "plot_arrow_source.h"
#include "../node_executors/classic_model_artifact.h"
#include "../node_executors/tree_model_artifact.h"

#include <cyxwiz/classic_ml.h>
#include <cyxwiz/dimensionality_reduction.h>

#include <arrayfire.h>
#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace cyxwiz::plot {

namespace {

// KNN compares every row with every training row: at most this many pairs a call.
constexpr size_t kKnnPairsPerCall = 20000000;

bool FromPrediction(const ClassicPrediction& p, size_t classes, std::vector<int>& labels, BoundaryMatrix& probabilities,
                    std::string& error) {
    if (!p.success) {
        error = p.error_message.empty() ? std::string("the model could not predict") : p.error_message;
        return false;
    }
    labels.insert(labels.end(), p.labels.begin(), p.labels.end());
    if (p.probabilities.size() == p.labels.size())
        for (const auto& row : p.probabilities) {
            if (row.size() != classes) {
                probabilities.clear();
                return true;
            }
            probabilities.push_back(row);
        }
    return true;
}

std::string Number(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

}  // namespace

bool LoadBoundaryModel(const std::string& path, const std::string& node_name, BoundaryModel& model, bool& numeric_labels,
                       std::string& problem) {
    model = BoundaryModel{};
    model.name = node_name;
    numeric_labels = false;
    // A tree model (Decision Tree, Random Forest, Gradient Boosting): classes only.
    std::string tree_error;
    const std::string tree_type = ReadTreeModelArtifactType(path, &tree_error);
    if (!tree_type.empty()) {
        std::string error;
        const auto unreadable = [&]() {
            problem = "The model file of " + node_name + " could not be read: " + error;
            return false;
        };
        const auto use = [&](auto loaded, const char* kind) {
            auto shared = std::make_shared<decltype(loaded)>(std::move(loaded));
            model.kind = kind;
            model.features = shared->FeatureNames();
            model.classes = shared->ClassLabels();
            numeric_labels = shared->HasNumericLabels();
            model.has_probabilities = false;
            model.no_probabilities = "a tree model here gives classes, not probabilities";
            model.predict = [shared](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix&, std::string&) {
                labels = shared->PredictClasses(rows);
                return true;
            };
        };
        if (tree_type == "DecisionTreeClassifier") {
            DecisionTreeModel m;
            if (!LoadDecisionTreeModelArtifact(path, m, &error)) return unreadable();
            use(std::move(m), "Decision tree");
        } else if (tree_type == "RandomForestClassifier") {
            RandomForestModel m;
            if (!LoadRandomForestModelArtifact(path, m, &error)) return unreadable();
            use(std::move(m), "Random forest");
        } else if (tree_type == "GradientBoostingClassifier") {
            GradientBoostingModel m;
            if (!LoadGradientBoostingModelArtifact(path, m, &error)) return unreadable();
            // Objective numbers or time to event (TOFIX274 274.2b1, 274.2b2): the same words as a
            // regressor's or a Cox Model's below.
            if (m.Objective() != GradientBoostingObjective::Classes) {
                problem = node_name + " predicts numbers, not classes: a decision boundary needs a classifier.";
                return false;
            }
            use(std::move(m), "Gradient boosting");
        } else {
            problem = node_name + " saved a " + tree_type + ", which the decision boundary cannot run.";
            return false;
        }
        return true;
    }

    auto artifact = std::make_shared<ClassicModelArtifact>();
    std::string error;
    if (!LoadClassicModelArtifact(path, *artifact, &error)) {
        problem = node_name + " gave a model the decision boundary cannot run (" + error + ").";
        return false;
    }
    if (artifact->IsRegressor()) {
        problem = node_name + " predicts numbers, not classes: a decision boundary needs a classifier.";
        return false;
    }
    model.features = artifact->feature_names;
    model.classes = artifact->class_labels;
    numeric_labels = artifact->numeric_labels;
    const size_t k = model.classes.size();
    const std::string& type = artifact->model_type;
    model.has_probabilities = true;
    if (type == "NaiveBayesClassifier") {
        model.kind = "Naive Bayes (Gaussian)";
        model.predict = [artifact, k](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& p, std::string& e) {
            return FromPrediction(ClassicML::PredictGaussianNB(artifact->naive_bayes, rows), k, labels, p, e);
        };
    } else if (type == "KNNClassifier") {
        model.kind = "KNN (k " + std::to_string(artifact->knn.n_neighbors) + ", " + artifact->knn.weights + ")";
        model.predict = [artifact, k](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& p, std::string& e) {
            // A few rows at a time against a large training set.
            const size_t train = std::max<size_t>(1, artifact->knn.x.size());
            const size_t step = std::max<size_t>(1, kKnnPairsPerCall / train);
            for (size_t at = 0; at < rows.size(); at += step) {
                const size_t end = std::min(rows.size(), at + step);
                const BoundaryMatrix part(rows.begin() + static_cast<std::ptrdiff_t>(at), rows.begin() + static_cast<std::ptrdiff_t>(end));
                if (!FromPrediction(ClassicML::PredictKNN(artifact->knn, part), k, labels, p, e)) return false;
            }
            if (p.size() != labels.size()) p.clear();
            return true;
        };
    } else if (type == "LogisticRegressionNode") {
        model.kind = "Logistic regression";
        model.predict = [artifact, k](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& p, std::string& e) {
            return FromPrediction(ClassicML::PredictLogistic(artifact->logistic, rows), k, labels, p, e);
        };
    } else if (type == "SVMClassifier") {
        model.kind = "SVM (" + artifact->svm.kernel + " kernel)";
        model.has_probabilities = !artifact->svm.prob_a.empty();
        if (!model.has_probabilities)
            model.no_probabilities = "the SVM was fitted without Probability columns";
        model.predict = [artifact, k](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& p, std::string& e) {
            return FromPrediction(ClassicML::PredictSVC(artifact->svm, rows), k, labels, p, e);
        };
    } else {
        problem = node_name + " gave a " + type + " model, which the decision boundary cannot run.";
        return false;
    }
    return true;
}

BoundaryRows ReadBoundaryRows(const arrow::Table& table, const BoundaryModel& model, const std::string& target,
                              bool numeric_labels, std::string& problem) {
    BoundaryRows out;
    std::vector<std::string> columns = model.features;
    const bool has_target = !target.empty() && table.schema()->GetFieldIndex(target) >= 0;
    std::string missing;
    for (const auto& f : model.features)
        if (table.schema()->GetFieldIndex(f) < 0) missing += (missing.empty() ? "" : ", ") + f;
    if (!missing.empty()) {
        problem = "The rows have no column " + missing + " (the model was fitted on " + std::to_string(model.features.size()) +
                  " columns).";
        return out;
    }
    if (has_target) columns.push_back(target);
    const Source src = SourceFromArrow(table, columns);
    if (src.columns.size() != columns.size()) {
        problem = "The rows could not be read.";
        return out;
    }
    for (size_t f = 0; f < model.features.size(); ++f)
        if (!src.columns[f].numeric) {
            problem = model.features[f] + " is not a column of numbers.";
            return out;
        }
    const size_t d = model.features.size();
    const size_t n = src.columns.front().size();
    out.total = n;
    // The class of each label value.
    std::vector<double> class_numbers;
    if (numeric_labels)
        for (const auto& c : model.classes) {
            char* end = nullptr;
            const double v = std::strtod(c.c_str(), &end);
            class_numbers.push_back(end != c.c_str() ? v : NAN);
        }
    const auto class_of = [&](size_t i) -> int {
        if (!has_target) return -1;
        const SourceColumn& t = src.columns.back();
        if (t.numeric) {
            const double v = t.numbers[i];
            if (!std::isfinite(v)) return -1;
            for (size_t c = 0; c < model.classes.size(); ++c) {
                const double want = numeric_labels ? class_numbers[c] : std::strtod(model.classes[c].c_str(), nullptr);
                if (std::isfinite(want) && std::fabs(v - want) <= 1e-9 * std::max(1.0, std::fabs(want))) return static_cast<int>(c);
            }
            // Text labels written as numbers ("1" in a text column read as 1).
            const std::string text = Number(v);
            for (size_t c = 0; c < model.classes.size(); ++c)
                if (model.classes[c] == text) return static_cast<int>(c);
            return -1;
        }
        for (size_t c = 0; c < model.classes.size(); ++c)
            if (model.classes[c] == t.text[i]) return static_cast<int>(c);
        return -1;
    };
    out.x.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> row(d);
        bool ok = true;
        for (size_t f = 0; f < d && ok; ++f) {
            row[f] = src.columns[f].numbers[i];
            ok = std::isfinite(row[f]);
        }
        if (!ok) continue;
        out.x.push_back(std::move(row));
        out.truth.push_back(class_of(i));
        out.row.push_back(i + 1);
    }
    return out;
}

BoundaryPcaFit BackendPca() {
    return [](const BoundaryMatrix& scaled, BoundaryMatrix& components, std::vector<double>& ratio, std::string& error) {
        // Already scaled: centre only (the means are 0 up to rounding).
        const PCAResult r = DimensionalityReduction::ComputePCA(scaled, 2, true, false);
        if (!r.success) {
            error = r.error_message;
            return false;
        }
        components = r.components;
        ratio = r.explained_variance_ratio;
        return true;
    };
}

std::function<void()> CaptureComputeDevice() {
    try {
        const af::Backend backend = af::getActiveBackend();
        const int device = af::getDevice();
        return [backend, device]() {
            try {
                af::setBackend(backend);
                af::setDevice(device);
            } catch (const af::exception&) {
                // The thread keeps ArrayFire's default device.
            }
        };
    } catch (const af::exception&) {
        return []() {};
    }
}

namespace {

// The drawn map into the prepared plot: its label, ranges and the map.
Prepared Drawn(Prepared p, BoundaryMap map) {
    p.label.state = DataLabel::State::Exact;
    p.label.shown = map.points.size();
    p.label.total = map.points.size();
    if (map.view == BoundaryView::Slice)
        p.label.selection = "exact \xC2\xB7 the model on all " + Thousands(static_cast<long long>(map.grid) * map.grid) + " grid points";
    p.x_min = map.x_min;
    p.x_max = map.x_max;
    p.y_min = map.y_min;
    p.y_max = map.y_max;
    p.boundary = std::make_shared<const BoundaryMap>(std::move(map));
    return p;
}

}  // namespace

Prepared PrepareDecisionBoundary(const PlotSpec& spec, const BoundarySource& source, const BoundarySettings& settings,
                                 const std::function<bool()>& stop) {
    Prepared p;
    p.spec = spec;
    // A network trained in the Engine: its rows are read from the table it was
    // trained on (ActiveModelInfo::effective_dataset_name) before its own
    // Normalize, and every grid point goes through that Normalize. The axes
    // are that table's units: the Data Input's real units when no step ran
    // before training (source.before_model empty), else the units the steps
    // left (a scaler or an encoder changes them), and the plot says so.
    if (source.trained) {
        TrainedBoundary trained = source.trained(stop);
        if (stop && stop()) return p;
        if (!trained.problem.empty()) {
            p.problem = trained.problem;
            p.busy = trained.busy;
            return p;
        }
        std::string problem;
        BoundaryMap map = BuildBoundary(trained.model, trained.fit, trained.test, settings, BackendPca(), problem, stop);
        if (!problem.empty() || (stop && stop())) {
            p.problem = problem;
            return p;
        }
        const bool slice = map.view == BoundaryView::Slice;
        if (source.before_model.empty()) {
            if (slice)
                map.caption += " Real units: the Data Input's columns as they are; each grid point goes through the "
                               "model's own Normalize.";
        } else {
            map.before_model = source.before_model;
            map.before_note = "The rows are the table the model was trained on, made by " + source.before_model +
                              " before training: the axes are in its units, not the Data Input's. Each grid point "
                              "goes through the model's own Normalize.";
            if (slice)
                map.caption += " The axes are the columns the model was trained on, after " + source.before_model +
                               " (their units, not the Data Input's).";
        }
        return Drawn(std::move(p), std::move(map));
    }
    if (source.model_path.empty()) {
        p.problem = "A decision boundary needs a fitted classifier: link this Plot to a classifier's Model output "
                    "(SVM, KNN, Logistic Regression, Naive Bayes, Decision Tree, Random Forest or Gradient Boosting).";
        return p;
    }
    if (source.image_data) {
        p.problem = "Decision boundary not available for this model: it reads images, and an image model has no two "
                    "features to draw a boundary over. A boundary over two pixels says nothing about how it tells the "
                    "images apart.";
        return p;
    }
    BoundaryModel model;
    bool numeric_labels = false;
    if (!LoadBoundaryModel(source.model_path, source.model_node, model, numeric_labels, p.problem)) return p;
    // Real units: the rows before the fitted steps, and every point the
    // model is run on goes through the steps first. Test rows whose real
    // units are unknown: the predictor's own rows, on scaled axes (the two
    // sets must be read in the same units).
    bool real = source.real_units && source.to_model && source.fit_raw_rows;
    std::string scaled_reason = source.scaled_reason;
    if (real && source.test_rows && !source.test_raw_rows) {
        real = false;
        if (scaled_reason.empty()) scaled_reason = "The test rows before " + source.steps_word + " could not be read";
    }
    // The steps set up once for the whole drawing (their saved values read once).
    BoundarySource::ToModel to_model;
    if (real) {
        std::string why;
        to_model = source.to_model(model.features, *source.fit_raw_rows, why);
        if (!to_model) {
            real = false;
            scaled_reason = why.empty() ? "The steps before the model cannot take grid points" : why;
        }
    }
    const auto& fit_table = real ? source.fit_raw_rows : source.fit_rows;
    const auto& test_table = real ? source.test_raw_rows : source.test_rows;
    if (!fit_table) {
        p.problem = "The rows " + source.model_node + " was fitted on are not read yet: Refresh.";
        return p;
    }
    if (real) {
        auto model_predict = model.predict;
        model.predict = [model_predict, to_model](const BoundaryMatrix& rows, std::vector<int>& labels,
                                                  BoundaryMatrix& probabilities, std::string& error) {
            BoundaryMatrix seen;
            if (!to_model(rows, seen, error)) {
                error = "The steps before the model: " + error;
                return false;
            }
            return model_predict(seen, labels, probabilities, error);
        };
    }
    std::string problem;
    // A result read as a sample: the plot says of how many rows.
    const auto sampled_from = [](const arrow::Table& table, int64_t total) {
        return total > table.num_rows() ? static_cast<size_t>(total) : size_t{0};
    };
    BoundaryRows fit = ReadBoundaryRows(*fit_table, model, source.target_column, numeric_labels, problem);
    fit.sampled_from = sampled_from(*fit_table, real ? source.fit_raw_rows_total : source.fit_rows_total);
    if (!problem.empty()) {
        p.problem = "The rows " + source.model_node + " was fitted on: " + problem;
        return p;
    }
    BoundaryRows test;
    if (test_table) {
        test = ReadBoundaryRows(*test_table, model, source.target_column, numeric_labels, problem);
        test.sampled_from = sampled_from(*test_table, real ? source.test_raw_rows_total : source.test_rows_total);
        if (!problem.empty()) {
            p.problem = "The test rows of " + source.test_node + ": " + problem;
            return p;
        }
    }
    BoundaryMap map = BuildBoundary(model, fit, test, settings, BackendPca(), problem, stop);
    if (!problem.empty() || (stop && stop())) {
        p.problem = problem;
        return p;
    }
    if (!source.before_model.empty()) {
        map.before_model = source.before_model;
        const bool slice = map.view == BoundaryView::Slice;
        if (real) {
            map.before_note = slice ? "The grid is in real units: each grid point goes through " + source.steps_word +
                                          ", then the model. The axes read real " + map.x_feature + " and " +
                                          map.y_feature + "."
                                    : "The rows are read in real units, before " + source.steps_word + ".";
            if (slice) map.caption += " Real units: each grid point goes through " + source.steps_word + " before the model.";
        } else {
            map.scaled_axes = true;
            map.before_note = scaled_reason + ", so the axes show the values the model sees, labelled scaled.";
            if (slice) {
                map.x_label += " (scaled)";
                map.y_label += " (scaled)";
            }
            map.caption += " The axes are scaled: the values the model sees, after " + source.before_model + ".";
        }
    }
    return Drawn(std::move(p), std::move(map));
}

}  // namespace cyxwiz::plot
