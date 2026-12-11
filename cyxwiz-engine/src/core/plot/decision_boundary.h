#pragma once

// The decision boundary of a fitted classifier (TOFIX134, decision boundary
// slice S1; owner decisions DB1-DB4, approved mockup 2026-12-09): the model
// is run on a grid over two of its features (the others held at their
// training median or at values the user sets), each cell gets the predicted
// class and how sure the model is, and real rows are drawn on top with the
// wrong ones marked. With three or more features a PCA map of the rows is the
// other view: the rows placed by their two widest directions and coloured by
// the predicted class, labelled as a map of the rows, not a boundary.
//
// Pure: no ImGui, no backend. The model and the PCA fit come in as callbacks
// (core/plot/decision_boundary_source.h gives them for the Engine's classic
// models); everything here is inference on rows already read.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::plot {

using BoundaryMatrix = std::vector<std::vector<double>>;

// What a fitted classifier gives the plot.
struct BoundaryModel {
    std::string name;                    // the node that fitted it ("SVM Classifier")
    std::string kind;                    // what it is ("SVM, rbf kernel")
    std::vector<std::string> features;   // the columns it was fitted on, in order
    std::vector<std::string> classes;    // class labels in class order
    // Runs the model on rows [n][features]: a class index per row and, when
    // the model has them, every class's probability [n][classes] (left empty
    // otherwise). False with `error` set when it fails.
    std::function<bool(const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& probabilities,
                       std::string& error)>
        predict;
    bool has_probabilities = false;
    std::string no_probabilities;        // why not, in words (shown on the Probability choice)
    // How test rows are made for this model, ending the "No test rows yet"
    // notice ("" = a Classic Model Predictor reading other rows).
    std::string how_to_test;
};

// Rows of a table in the model's feature order, with their true class.
struct BoundaryRows {
    BoundaryMatrix x;              // [n][features]; rows with a missing feature are left out
    std::vector<int> truth;        // class index per row; -1 when the label is not one of the classes
    std::vector<size_t> row;       // each row's place in its table, 1-based
    size_t total = 0;              // rows in the table (left-out ones included)
    size_t sampled_from = 0;       // the table is a sample of this many rows (a result on disk); 0: all of them
    // Rows of the table that could not be found (a test row whose row number
    // is missing or past the table): left out of x, counted here.
    size_t left_out = 0;
};

enum class BoundaryView { Slice, PcaMap };
enum class BoundaryShading { Class, Probability };
enum class BoundaryRowsOnTop { Test, Training };
enum class BoundaryHeld { Median, Row };

constexpr int kBoundaryGridMin = 50, kBoundaryGridMax = 300, kBoundaryGridDefault = 200;
// The training sample drawn when there are no test rows (an even sample).
constexpr size_t kBoundaryTrainingSample = 400;
// Test rows drawn at most (all of them count in the accuracy).
constexpr size_t kBoundaryMaxPoints = 5000;
// Probability shading: how many strengths the cells are drawn in.
constexpr int kBoundaryShadeLevels = 16;

struct BoundarySettings {
    BoundaryView view = BoundaryView::Slice;
    BoundaryShading shading = BoundaryShading::Probability;
    std::string x_feature, y_feature;  // empty or unknown: the first two features
    // Median: each held feature at its training median. Row: at the values
    // of the fitted row numbered held_row (its place in the table, 1-based;
    // the first row when there is no such row). held_values then set some
    // features to a typed value instead (BoundaryHeld::Row only).
    BoundaryHeld held = BoundaryHeld::Median;
    size_t held_row = 1;
    std::vector<std::pair<std::string, double>> held_values;
    int grid = kBoundaryGridDefault;   // points a side, kBoundaryGridMin..kBoundaryGridMax
    BoundaryRowsOnTop rows = BoundaryRowsOnTop::Test;
    bool only_wrong = false;
};

// The PCA of the training rows, scaled (each feature to mean 0 and standard
// deviation 1, as StandardScaler): two unit directions [2][features] and the
// share of the variance each keeps (0..1). The Engine fits it with the
// backend's PCA (DimensionalityReduction::ComputePCA).
using BoundaryPcaFit = std::function<bool(const BoundaryMatrix& scaled_rows, BoundaryMatrix& components,
                                          std::vector<double>& variance_ratio, std::string& error)>;

// One row drawn on top.
struct BoundaryPoint {
    double x = 0, y = 0;   // on the plot's axes (two features, or PC1 / PC2)
    int truth = -1;        // -1: unknown
    int predicted = 0;
    size_t row = 0;        // its place in its table, 1-based
    bool Wrong() const { return truth >= 0 && truth != predicted; }
};

// The drawn map.
struct BoundaryMap {
    BoundaryView view = BoundaryView::Slice;
    BoundaryShading shading = BoundaryShading::Class;  // as drawn (Class when the model has no probabilities)
    std::string no_probabilities;        // Probability was asked for and the model has none: why ("" otherwise)
    std::vector<std::string> classes;
    std::string model_name, model_kind;
    size_t features = 0;
    std::string x_label, y_label;        // "x1"; "PC1 (50.7% of the variance)"
    std::string x_feature, y_feature;    // slice: the two features that vary
    std::vector<std::string> feature_names;  // all of the model's features, in order
    // Slice: grid x grid cells over x_min..x_max, y_min..y_max; cell (r, c)
    // at r * grid + c, row 0 at y_min, column 0 at x_min. PCA map: no cells.
    int grid = 0;
    double x_min = 0, x_max = 1, y_min = 0, y_max = 1;
    std::vector<int> cell_class;
    std::vector<float> cell_confidence;  // the predicted class's probability (NaN without probabilities)
    std::vector<uint8_t> cell_shade;     // 0..kBoundaryShadeLevels-1: how strong the class colour is drawn
    // Where the decision changes, as segments x0, y0, x1, y1 (data units)
    // along the cell edges; neighbouring pieces are joined.
    std::vector<double> edges;
    // The rows on top (after Only the wrong rows), and of what.
    std::vector<BoundaryPoint> points;
    bool test_rows = false;              // the points are test rows (else a training sample)
    bool no_test_rows = false;           // test rows were asked for but there are none
    size_t rows_counted = 0;             // the set's rows with a class (accuracy over these)
    size_t rows_in_set = 0;              // rows of the set (test rows, or the training rows)
    size_t rows_drawn = 0;               // before Only the wrong rows
    size_t wrong = 0;                    // wrong among rows_counted
    double accuracy = -1;                // 0..1; -1 when no row has a class
    size_t fit_rows = 0;                 // rows the model was fitted on (as read)
    size_t fit_rows_of = 0, test_rows_of = 0;  // the rows read are a sample of this many; 0: all of them
    size_t test_rows_left_out = 0;       // test rows that could not be found (BoundaryRows::left_out)
    // Slice with more than two features: the others and the value each is held at.
    std::vector<std::pair<std::string, double>> held;
    BoundaryHeld held_at = BoundaryHeld::Median;
    size_t held_row = 0;                 // Row: the row the values are from (1-based)
    bool held_typed = false;             // Row: a value was typed for at least one held feature
    std::vector<double> pc_variance;     // PCA map: PC1, PC2 shares in percent
    // Steps that fit before the model (TOFIX253 1.6): their names, and how
    // the axes read through them (real units, or scaled with the reason).
    std::string before_model, before_note;
    bool scaled_axes = false;
    // The words around the plot: the heading after the title, the line under
    // it, the caption under the plot, and a notice (no test rows) when set.
    std::string header, summary, caption, notice;
};

// Builds the map. `fit` are the rows the model was fitted on (ranges,
// medians, the training sample, the PCA); `test` the rows it was tested on
// (may be empty). `problem` says why nothing can be drawn. `stop` (optional)
// ends early (a closed window).
BoundaryMap BuildBoundary(const BoundaryModel& model, const BoundaryRows& fit, const BoundaryRows& test,
                          const BoundarySettings& settings, const BoundaryPcaFit& pca_fit, std::string& problem,
                          const std::function<bool()>& stop = {});

// How strongly a cell's class colour is laid over the plot background
// (0..1): Class shading draws every cell alike; Probability from faint near a
// tie to strong where the model is sure. Inline: the plot view and the SVG
// export use it without the model code.
inline float BoundaryShadeAlpha(BoundaryShading shading, uint8_t shade) {
    if (shading == BoundaryShading::Class) return 0.42f;
    float t = static_cast<float>(shade) / static_cast<float>(kBoundaryShadeLevels - 1);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return 0.10f + 0.55f * t;
}

// The median of the values (numpy's: the middle two averaged for an even
// count); sorts them. 0 when there are none. Inline: the fitted steps before
// a model (boundary_fitted_steps.cpp) use it without this file's code.
inline double MedianOf(std::vector<double>& values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5;
}

// The median of each feature, missing values left out.
std::vector<double> FeatureMedians(const BoundaryMatrix& rows, size_t features);

// A number as the plot writes it beside a feature ("2", "41.5", "312.5", "0.0035").
std::string BoundaryNumber(double v);

// A matplotlib script that draws the map: the cells by class, the rows on
// top with the wrong ones ringed. `colours` are the class colours ("#rrggbb").
std::string BoundaryPythonScript(const BoundaryMap& map, const std::string& title, const std::vector<std::string>& colours);

}  // namespace cyxwiz::plot
