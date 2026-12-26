// The decision boundary model (TOFIX134, decision boundary slice S1): the
// grid over two features with the others held, the cells' class and
// strength, where the decision changes, the rows on top with the wrong ones,
// the accuracy, the PCA map and the words around the plot. The model is a
// stand-in here (core/plot/decision_boundary.h is pure); the Engine's classic
// models are checked through test_decision_boundary_source.
//
// With CYXWIZ_TEST_PYTHON naming a Python executable, the script it writes is
// also compiled by it.

#include "../src/core/plot/decision_boundary.h"
#include "shell_command_test_util.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz::plot;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void Compiles(const std::string& script, const std::string& what) {
    const char* python = std::getenv("CYXWIZ_TEST_PYTHON");
    if (!python) return;
    const auto file = std::filesystem::temp_directory_path() / "cyxwiz_decision_boundary_script_test.py";
    std::ofstream(file, std::ios::binary) << script;
    const std::string cmd = std::string("\"") + python +
                            "\" -c \"import sys; compile(open(sys.argv[1], encoding='utf-8').read(), 'x', 'exec')\" \"" +
                            file.string() + "\"";
    Check(cyxwiz::test::RunShellCommand(cmd) == 0, what + ": Python could not compile the script");
    std::filesystem::remove(file);
}

// Class 1 above the line x0 + x1 = 0, with a logistic probability; with
// `probabilities` off it gives labels only (a tree, an SVM fitted without them).
BoundaryModel LineModel(bool probabilities, size_t features = 2) {
    BoundaryModel m;
    m.name = "Line model";
    m.kind = "a stand-in";
    for (size_t f = 0; f < features; ++f) m.features.push_back("f" + std::to_string(f));
    m.classes = {"low", "high"};
    m.has_probabilities = probabilities;
    if (!probabilities) m.no_probabilities = "fitted without probabilities";
    m.predict = [probabilities](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& p, std::string&) {
        for (const auto& r : rows) {
            const double s = r[0] + r[1];
            labels.push_back(s > 0 ? 1 : 0);
            if (probabilities) {
                const double one = 1.0 / (1.0 + std::exp(-3.0 * s));
                p.push_back({1.0 - one, one});
            }
        }
        return true;
    };
    return m;
}

BoundaryRows Rows(const BoundaryMatrix& x, const std::vector<int>& truth) {
    BoundaryRows r;
    r.x = x;
    r.truth = truth;
    for (size_t i = 0; i < x.size(); ++i) r.row.push_back(i + 1);
    r.total = x.size();
    return r;
}

// Fit rows on -2..2 both ways (25 rows), labelled by the line.
BoundaryRows FitGrid() {
    BoundaryMatrix x;
    std::vector<int> t;
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j) {
            x.push_back({static_cast<double>(i), static_cast<double>(j)});
            t.push_back(i + j > 0 ? 1 : 0);
        }
    return Rows(x, t);
}

BoundaryPcaFit NoPca() {
    return [](const BoundaryMatrix&, BoundaryMatrix&, std::vector<double>&, std::string& e) {
        e = "not in this test";
        return false;
    };
}

}  // namespace

int main() {
    // Medians as numpy: the middle two averaged for an even count.
    {
        const auto med = FeatureMedians({{1, 10}, {3, 40}, {2, 20}, {100, 30}}, 2);
        Check(med.size() == 2 && med[0] == 2.5 && med[1] == 25.0, "medians of an even count average the middle two");
        Check(FeatureMedians({{5}, {1}, {3}}, 1)[0] == 3.0, "median of an odd count");
        Check(BoundaryNumber(2.0) == "2" && BoundaryNumber(312.5) == "312.5" && BoundaryNumber(47.773) == "47.77",
              "numbers beside a feature: four figures");
    }

    // Two features: the exact boundary.
    {
        const BoundaryRows fit = FitGrid();
        // Test rows: three right, one wrong (labelled high, predicted low).
        const BoundaryRows test = Rows({{1, 1}, {-1, -1}, {2, -1}, {-1, 0.5}}, {1, 0, 1, 1});
        BoundarySettings s;
        std::string problem;
        const BoundaryMap m = BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem);
        Check(problem.empty(), "two features draw: " + problem);
        Check(m.view == BoundaryView::Slice && m.grid == kBoundaryGridDefault, "a slice on the default 200 grid");
        Check(m.cell_class.size() == 200u * 200u, "one class per cell");
        // The range is the rows' -2..2 widened by a tenth of its span each side.
        Check(std::abs(m.x_min + 2.4) < 1e-12 && std::abs(m.x_max - 2.4) < 1e-12 && std::abs(m.y_min + 2.4) < 1e-12,
              "range widened 10% each side");
        Check(m.cell_class.front() == 0 && m.cell_class.back() == 1, "bottom left low, top right high");
        // Every boundary piece lies on the line, within a cell.
        const double cell = (m.x_max - m.x_min) / m.grid;
        Check(!m.edges.empty() && m.edges.size() % 4 == 0, "the decision changes somewhere");
        for (size_t i = 0; i < m.edges.size(); i += 4) {
            const double mx = (m.edges[i] + m.edges[i + 2]) * 0.5, my = (m.edges[i + 1] + m.edges[i + 3]) * 0.5;
            Check(std::abs(mx + my) <= 2.0 * cell, "boundary piece on the line x + y = 0");
        }
        // Strength: faint at the line, strong far from it.
        const size_t far = 199u * 200u + 199u;  // top right
        size_t near = 0;
        for (size_t i = 0; i < m.cell_class.size(); ++i)
            if (std::isfinite(m.cell_confidence[i]) && m.cell_confidence[i] < m.cell_confidence[near]) near = i;
        Check(m.cell_shade[far] == kBoundaryShadeLevels - 1 && m.cell_shade[near] <= 1, "strong when sure, faint near 50 / 50");
        Check(BoundaryShadeAlpha(BoundaryShading::Probability, 0) < BoundaryShadeAlpha(BoundaryShading::Probability, 15) &&
                  std::abs(BoundaryShadeAlpha(BoundaryShading::Class, 0) - 0.42f) < 1e-6f,
              "shade strengths");
        // The rows on top: all four test rows, one wrong.
        Check(m.test_rows && m.points.size() == 4 && m.wrong == 1 && m.rows_counted == 4, "test rows on top, one wrong");
        Check(std::abs(m.accuracy - 0.75) < 1e-12, "accuracy 3 of 4");
        Check(m.points[3].Wrong() && !m.points[0].Wrong() && m.points[3].row == 4, "the wrong row is row 4");
        Check(m.summary == "4 test rows \xC2\xB7 1 wrong \xC2\xB7 accuracy 75.0%", "summary: " + m.summary);
        Check(m.header == "Decision boundary \xC2\xB7 a stand-in \xC2\xB7 2 features \xC2\xB7 grid 200 \xC3\x97 200", "header: " + m.header);
        Check(Has(m.caption, "how sure the model is") && Has(m.caption, "near 50 / 50") && Has(m.caption, "40,000 points") &&
                  Has(m.caption, "nothing is trained"),
              "caption: " + m.caption);
        Check(m.notice.empty() && !m.no_test_rows, "no notice with test rows");

        // Only the wrong rows; the counts stay those of all rows.
        s.only_wrong = true;
        const BoundaryMap w = BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem);
        Check(w.points.size() == 1 && w.points[0].row == 4 && w.rows_drawn == 4 && w.wrong == 1, "only the wrong row drawn");

        // Class shading, and a model without probabilities draws classes.
        s.only_wrong = false;
        s.shading = BoundaryShading::Class;
        const BoundaryMap c = BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem);
        Check(c.shading == BoundaryShading::Class && Has(c.caption, "Shade = the predicted class."), "class shading");
        s.shading = BoundaryShading::Probability;
        const BoundaryMap no_p = BuildBoundary(LineModel(false), fit, test, s, NoPca(), problem);
        Check(no_p.shading == BoundaryShading::Class && Has(no_p.caption, "fitted without probabilities") &&
                  std::isnan(no_p.cell_confidence[0]),
              "no probabilities: classes, and the caption says why");

        // Grid size: clamped to 50..300.
        s.grid = 20;
        Check(BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem).grid == kBoundaryGridMin, "grid at least 50");
        s.grid = 999;
        Check(BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem).grid == kBoundaryGridMax, "grid at most 300");
        s.grid = kBoundaryGridDefault;

        // No test rows: a sample of the training rows, and the plot says so.
        const BoundaryMap t = BuildBoundary(LineModel(true), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(!t.test_rows && t.no_test_rows && t.points.size() == 25 && t.wrong == 0, "training rows on top");
        Check(t.summary == "25 training rows \xC2\xB7 0 wrong \xC2\xB7 no test rows yet", "summary: " + t.summary);
        Check(Has(t.notice, "No test rows yet") && Has(t.notice, "Classic Model Predictor"), "notice without test rows");
        // Training sample asked for while test rows exist.
        s.rows = BoundaryRowsOnTop::Training;
        const BoundaryMap ts = BuildBoundary(LineModel(true), fit, test, s, NoPca(), problem);
        Check(!ts.test_rows && !ts.no_test_rows && ts.notice.empty(), "training sample by choice: no notice");
        s.rows = BoundaryRowsOnTop::Test;

        // Python: the cells, the rows and the classes.
        const std::string py = BoundaryPythonScript(m, "Moons 'SVM'", {"#8f83e8", "#e8a33d"});
        Check(Has(py, "imshow") && Has(py, "classes = ['low', 'high']") && Has(py, "ax.set_title('Moons \\'SVM\\'')"),
              "python script");
        // The shading as drawn: how sure the model is per cell, or the class only.
        Check(m.shading == BoundaryShading::Probability ? Has(py, "levels = np.array") && Has(py, "alpha = 0.1 + 0.55")
                                                        : Has(py, "alpha = np.full(cells.shape, 0.42"),
              "the script's shading follows the plot's");
        Compiles(py, "decision boundary script");
    }

    // A large training set: an even sample of 400.
    {
        BoundaryMatrix x;
        std::vector<int> t;
        for (int i = 0; i < 1000; ++i) {
            const double a = std::sin(i * 0.37) * 3, b = std::cos(i * 0.11) * 3;
            x.push_back({a, b});
            t.push_back(a + b > 0 ? 1 : 0);
        }
        std::string problem;
        const BoundaryMap m = BuildBoundary(LineModel(true), Rows(x, t), BoundaryRows{}, BoundarySettings{}, NoPca(), problem);
        Check(m.points.size() == kBoundaryTrainingSample && m.points[1].row == 3, "even sample of 400 (rows 1, 3, ...)");
        Check(Has(m.summary, "400 training rows (sample of 1,000)"), "summary: " + m.summary);
    }

    // Five features: a slice with the others at the median, or at set values.
    {
        BoundaryMatrix x = {{1, 1, 10, 100, 7}, {2, -1, 20, 200, 8}, {-1, 2, 30, 300, 9}, {-2, -2, 40, 400, 10}};
        const BoundaryRows fit = Rows(x, {1, 1, 1, 0});
        BoundarySettings s;
        s.x_feature = "f0";
        s.y_feature = "f1";
        std::string problem;
        const BoundaryMap m = BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(problem.empty() && m.held.size() == 3, "three features held");
        Check(m.held[0].first == "f2" && m.held[0].second == 25.0 && m.held[1].second == 250.0 && m.held[2].second == 8.5,
              "held at the training medians");
        Check(Has(m.caption, "A slice: f0 and f1 vary; f2 25, f3 250, and f4 8.5 are held at their training median.") &&
                  Has(m.caption, "\"wrong\" side"),
              "slice caption: " + m.caption);
        Check(m.header == "Decision boundary \xC2\xB7 a stand-in \xC2\xB7 5 features \xC2\xB7 grid 200 \xC3\x97 200", "header: " + m.header);
        s.held = BoundaryHeld::Row;
        s.held_row = 3;  // f2 30, f3 300, f4 9
        const BoundaryMap r = BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(r.held[0].second == 30.0 && r.held[1].second == 300.0 && r.held[2].second == 9.0 && r.held_row == 3,
              "held at row 3's values");
        Check(Has(r.caption, "held at the values of training row 3.") && !r.held_typed, "caption names the row: " + r.caption);
        s.held_values = {{"f3", 1.5}, {"f0", 99.0}};  // a varying feature is not held
        const BoundaryMap v = BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(v.held[1].first == "f3" && v.held[1].second == 1.5 && v.held[0].second == 30.0, "a typed value, the rest from the row");
        Check(Has(v.caption, "with the values typed here"), "caption says a value was typed");
        s.held_row = 99;  // no such row: the first
        Check(BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem).held_row == 1, "an unknown row: the first");
        // X and Y swapped, and the same feature twice.
        s.x_feature = "f3";
        s.y_feature = "f3";
        const BoundaryMap same = BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(same.x_feature == "f3" && same.y_feature == "f0", "the same feature twice: Y moves to another");

        // The PCA map: the stand-in directions are the first two scaled features.
        s = BoundarySettings{};
        s.view = BoundaryView::PcaMap;
        const BoundaryPcaFit pca = [](const BoundaryMatrix& z, BoundaryMatrix& comp, std::vector<double>& ratio, std::string&) {
            const size_t d = z.front().size();
            comp.assign(2, std::vector<double>(d, 0.0));
            comp[0][0] = 1.0;
            comp[1][1] = 1.0;
            ratio = {0.507, 0.237};
            return true;
        };
        const BoundaryMap p = BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, pca, problem);
        Check(problem.empty() && p.view == BoundaryView::PcaMap && p.cell_class.empty() && p.points.size() == 4, "PCA map of the rows");
        Check(p.x_label == "PC1 (50.7% of the variance)" && p.y_label == "PC2 (23.7%)", "PC labels with their variance");
        // f0 is 1, 2, -1, -2: mean 0, standard deviation sqrt(2.5).
        Check(std::abs(p.points[1].x - 2.0 / std::sqrt(2.5)) < 1e-12, "rows scaled as StandardScaler");
        Check(Has(p.caption, "This is a map of the rows, not a boundary") && p.header == "PCA map of the training rows \xC2\xB7 a stand-in \xC2\xB7 5 features" &&
                  p.feature_names.size() == 5,
              "PCA words: " + p.header);
        // Two features: no PCA map (the slice is the exact boundary).
        const BoundaryMap two = BuildBoundary(LineModel(true), FitGrid(), BoundaryRows{}, s, pca, problem);
        Check(two.view == BoundaryView::Slice, "two features: always the slice");
        // A failed PCA says so.
        BuildBoundary(LineModel(true, 5), fit, BoundaryRows{}, s, NoPca(), problem);
        Check(Has(problem, "PCA of the training rows could not be made: not in this test"), "PCA problem: " + problem);
    }

    // What cannot be drawn.
    {
        std::string problem;
        BuildBoundary(LineModel(true, 1), FitGrid(), BoundaryRows{}, BoundarySettings{}, NoPca(), problem);
        Check(Has(problem, "reads one feature"), "one feature: " + problem);
        BuildBoundary(LineModel(true), BoundaryRows{}, BoundaryRows{}, BoundarySettings{}, NoPca(), problem);
        Check(Has(problem, "could not be read"), "no fit rows: " + problem);
        BoundaryModel broken = LineModel(true);
        broken.predict = [](const BoundaryMatrix&, std::vector<int>&, BoundaryMatrix&, std::string& e) {
            e = "device lost";
            return false;
        };
        BuildBoundary(broken, FitGrid(), BoundaryRows{}, BoundarySettings{}, NoPca(), problem);
        Check(Has(problem, "could not predict the rows: device lost"), "a failing model: " + problem);
        BoundaryModel bad = LineModel(true);
        bad.predict = [](const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix&, std::string&) {
            labels.assign(rows.size(), 7);
            return true;
        };
        BuildBoundary(bad, FitGrid(), BoundaryRows{}, BoundarySettings{}, NoPca(), problem);
        Check(Has(problem, "class 7 of 2"), "a class out of range: " + problem);
        int calls = 0;
        BuildBoundary(LineModel(true), FitGrid(), BoundaryRows{}, BoundarySettings{}, NoPca(), problem, [&calls]() { return ++calls > 2; });
        Check(problem.empty(), "stopping is not a problem to show");
    }

    std::cout << "test_decision_boundary: all checks passed\n";
    return 0;
}
