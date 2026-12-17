#include "decision_boundary.h"

#include "../count_text.h"
#include "../python_literal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace cyxwiz::plot {

namespace {

constexpr size_t kPredictChunk = 8192;

std::string Percent(double share) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f%%", share * 100.0);
    return buf;
}

// Runs the model on `rows` a chunk at a time; probabilities stay empty when
// the model gives none (or not one per row).
bool PredictRows(const BoundaryModel& model, const BoundaryMatrix& rows, std::vector<int>& labels, BoundaryMatrix& probabilities,
                 std::string& error, const std::function<bool()>& stop) {
    labels.clear();
    probabilities.clear();
    bool with_probabilities = model.has_probabilities;
    for (size_t at = 0; at < rows.size(); at += kPredictChunk) {
        if (stop && stop()) {
            error = "stopped";
            return false;
        }
        const size_t end = std::min(rows.size(), at + kPredictChunk);
        const BoundaryMatrix chunk(rows.begin() + static_cast<std::ptrdiff_t>(at), rows.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<int> l;
        BoundaryMatrix p;
        if (!model.predict(chunk, l, p, error)) return false;
        if (l.size() != chunk.size()) {
            error = "the model gave " + std::to_string(l.size()) + " predictions for " + std::to_string(chunk.size()) + " rows";
            return false;
        }
        for (int label : l)
            if (label < 0 || static_cast<size_t>(label) >= model.classes.size()) {
                error = "the model gave class " + std::to_string(label) + " of " + std::to_string(model.classes.size());
                return false;
            }
        labels.insert(labels.end(), l.begin(), l.end());
        if (with_probabilities && p.size() == chunk.size()) {
            probabilities.insert(probabilities.end(), p.begin(), p.end());
        } else {
            with_probabilities = false;
            probabilities.clear();
        }
    }
    if (!with_probabilities) probabilities.clear();
    return true;
}

// An even sample of `n` indices, at most `most`, in order.
std::vector<size_t> EvenSample(size_t n, size_t most) {
    std::vector<size_t> out;
    if (n <= most) {
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = i;
        return out;
    }
    out.reserve(most);
    for (size_t i = 0; i < most; ++i) out.push_back(i * n / most);
    return out;
}

size_t FeatureIndex(const std::vector<std::string>& features, const std::string& name, size_t fallback) {
    for (size_t i = 0; i < features.size(); ++i)
        if (features[i] == name) return i;
    return fallback;
}

void Range(const BoundaryMatrix& rows, size_t column, double& lo, double& hi) {
    for (const auto& r : rows) {
        const double v = r[column];
        if (!std::isfinite(v)) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
}

// lo..hi widened by `share` of its span each side (0.5 when it has none).
void Widen(double& lo, double& hi, double share) {
    if (!(lo <= hi)) {
        lo = 0;
        hi = 1;
    }
    const double span = hi - lo;
    const double margin = span > 0 ? span * share : 0.5;
    lo -= margin;
    hi += margin;
}

// Joins the cell edges where the class changes into segments.
std::vector<double> Edges(const std::vector<int>& cls, int g, double x0, double y0, double dx, double dy) {
    std::vector<double> out;
    const auto at = [&](int r, int c) { return cls[static_cast<size_t>(r) * static_cast<size_t>(g) + static_cast<size_t>(c)]; };
    // Between columns c and c + 1: vertical pieces, joined along the rows.
    for (int c = 0; c + 1 < g; ++c) {
        int start = -1;
        for (int r = 0; r <= g; ++r) {
            const bool differs = r < g && at(r, c) != at(r, c + 1);
            if (differs && start < 0) start = r;
            if (!differs && start >= 0) {
                const double x = x0 + (c + 1) * dx;
                out.insert(out.end(), {x, y0 + start * dy, x, y0 + r * dy});
                start = -1;
            }
        }
    }
    // Between rows r and r + 1: horizontal pieces, joined along the columns.
    for (int r = 0; r + 1 < g; ++r) {
        int start = -1;
        for (int c = 0; c <= g; ++c) {
            const bool differs = c < g && at(r, c) != at(r + 1, c);
            if (differs && start < 0) start = c;
            if (!differs && start >= 0) {
                const double y = y0 + (r + 1) * dy;
                out.insert(out.end(), {x0 + start * dx, y, x0 + c * dx, y});
                start = -1;
            }
        }
    }
    return out;
}

std::string ListAnd(const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += i + 1 == parts.size() ? (parts.size() > 2 ? ", and " : " and ") : ", ";
        out += parts[i];
    }
    return out;
}

}  // namespace

std::string BoundaryNumber(double v) {
    if (!std::isfinite(v)) return "n/a";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.4g", v);
    return buf;
}

std::vector<double> FeatureMedians(const BoundaryMatrix& rows, size_t features) {
    std::vector<double> out(features, 0.0);
    std::vector<double> values;
    for (size_t f = 0; f < features; ++f) {
        values.clear();
        for (const auto& r : rows)
            if (f < r.size() && std::isfinite(r[f])) values.push_back(r[f]);
        out[f] = MedianOf(values);
    }
    return out;
}

BoundaryMap BuildBoundary(const BoundaryModel& model, const BoundaryRows& fit, const BoundaryRows& test,
                          const BoundarySettings& settings, const BoundaryPcaFit& pca_fit, std::string& problem,
                          const std::function<bool()>& stop) {
    BoundaryMap m;
    problem.clear();
    const size_t d = model.features.size();
    const size_t k = model.classes.size();
    m.classes = model.classes;
    m.model_name = model.name;
    m.model_kind = model.kind;
    m.features = d;
    m.feature_names = model.features;
    m.fit_rows = fit.x.size();
    m.fit_rows_of = fit.sampled_from;
    m.test_rows_of = test.sampled_from;
    m.test_rows_left_out = test.left_out;
    if (!model.predict) {
        problem = "No model to run.";
        return m;
    }
    if (k < 2) {
        problem = model.name + " knows " + std::to_string(k) + " class; a boundary needs two or more.";
        return m;
    }
    if (d < 2) {
        problem = model.name + " reads one feature (" + (d ? model.features.front() : std::string("none")) +
                  "): a boundary needs two features to draw over.";
        return m;
    }
    if (fit.x.empty()) {
        problem = "The rows " + model.name + " was fitted on could not be read, so the grid has no range.";
        return m;
    }
    const auto check_width = [&](const BoundaryRows& rows) {
        for (const auto& r : rows.x)
            if (r.size() != d) return false;
        return true;
    };
    if (!check_width(fit) || !check_width(test)) {
        problem = "The rows do not have the model's " + std::to_string(d) + " features.";
        return m;
    }
    m.view = d >= 3 ? settings.view : BoundaryView::Slice;
    m.shading = settings.shading == BoundaryShading::Probability && model.has_probabilities ? BoundaryShading::Probability
                                                                                         : BoundaryShading::Class;
    if (settings.shading == BoundaryShading::Probability && m.shading == BoundaryShading::Class)
        m.no_probabilities = model.no_probabilities.empty() ? "this model gives classes only" : model.no_probabilities;

    // The rows on top: the test rows (all of them for the accuracy), else an
    // even sample of the rows the model was fitted on.
    const bool use_test = settings.rows == BoundaryRowsOnTop::Test && !test.x.empty();
    m.test_rows = use_test;
    m.no_test_rows = settings.rows == BoundaryRowsOnTop::Test && test.x.empty();
    const BoundaryRows& set = use_test ? test : fit;
    const std::vector<size_t> drawn = EvenSample(set.x.size(), use_test ? kBoundaryMaxPoints : kBoundaryTrainingSample);
    std::vector<size_t> run;  // the rows the model runs on: all test rows, or the sample
    if (use_test) {
        run.resize(set.x.size());
        for (size_t i = 0; i < run.size(); ++i) run[i] = i;
    } else {
        run = drawn;
    }
    BoundaryMatrix run_rows;
    run_rows.reserve(run.size());
    for (size_t i : run) run_rows.push_back(set.x[i]);
    std::vector<int> run_labels;
    BoundaryMatrix unused;
    std::string error;
    if (!PredictRows(model, run_rows, run_labels, unused, error, stop)) {
        problem = error == "stopped" ? std::string() : model.name + " could not predict the rows: " + error;
        return m;
    }
    m.rows_in_set = use_test ? set.x.size() : run.size();
    for (size_t j = 0; j < run.size(); ++j) {
        const int truth = set.truth[run[j]];
        if (truth < 0) continue;
        ++m.rows_counted;
        if (truth != run_labels[j]) ++m.wrong;
    }
    if (m.rows_counted > 0) m.accuracy = 1.0 - static_cast<double>(m.wrong) / static_cast<double>(m.rows_counted);

    // The predicted class of each drawn row (index into `run`).
    std::vector<int> drawn_label(drawn.size());
    for (size_t j = 0, r = 0; j < drawn.size(); ++j) {
        while (run[r] != drawn[j]) ++r;
        drawn_label[j] = run_labels[r];
    }

    if (m.view == BoundaryView::PcaMap) {
        // The rows placed by the training rows' two widest directions, scaled.
        std::vector<double> mean(d, 0.0), scale(d, 1.0);
        for (size_t f = 0; f < d; ++f) {
            double sum = 0;
            for (const auto& r : fit.x) sum += r[f];
            mean[f] = sum / static_cast<double>(fit.x.size());
            double ss = 0;
            for (const auto& r : fit.x) ss += (r[f] - mean[f]) * (r[f] - mean[f]);
            const double sd = std::sqrt(ss / static_cast<double>(fit.x.size()));
            scale[f] = sd > 1e-12 ? sd : 1.0;
        }
        BoundaryMatrix scaled(fit.x.size(), std::vector<double>(d));
        for (size_t i = 0; i < fit.x.size(); ++i)
            for (size_t f = 0; f < d; ++f) scaled[i][f] = (fit.x[i][f] - mean[f]) / scale[f];
        BoundaryMatrix components;
        std::vector<double> ratio;
        if (!pca_fit || !pca_fit(scaled, components, ratio, error) || components.size() < 2 || components[0].size() != d ||
            components[1].size() != d) {
            problem = "The PCA of the training rows could not be made" + (error.empty() ? std::string(".") : ": " + error);
            return m;
        }
        m.pc_variance = {ratio.size() > 0 ? ratio[0] * 100.0 : NAN, ratio.size() > 1 ? ratio[1] * 100.0 : NAN};
        char lx[64], ly[64];
        std::snprintf(lx, sizeof(lx), "PC1 (%.1f%% of the variance)", m.pc_variance[0]);
        std::snprintf(ly, sizeof(ly), "PC2 (%.1f%%)", m.pc_variance[1]);
        m.x_label = lx;
        m.y_label = ly;
        double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
        for (size_t j = 0; j < drawn.size(); ++j) {
            const auto& r = set.x[drawn[j]];
            double a = 0, b = 0;
            for (size_t f = 0; f < d; ++f) {
                const double z = (r[f] - mean[f]) / scale[f];
                a += z * components[0][f];
                b += z * components[1][f];
            }
            BoundaryPoint p{a, b, set.truth[drawn[j]], drawn_label[j], set.row[drawn[j]]};
            x0 = std::min(x0, a);
            x1 = std::max(x1, a);
            y0 = std::min(y0, b);
            y1 = std::max(y1, b);
            m.points.push_back(p);
        }
        Widen(x0, x1, 0.08);
        Widen(y0, y1, 0.08);
        m.x_min = x0;
        m.x_max = x1;
        m.y_min = y0;
        m.y_max = y1;
    } else {
        // The slice: two features vary over the rows' range, the others held.
        size_t xi = FeatureIndex(model.features, settings.x_feature, 0);
        size_t yi = FeatureIndex(model.features, settings.y_feature, xi == 1 ? 0 : 1);
        if (yi == xi) yi = xi == 0 ? 1 : 0;
        m.x_feature = model.features[xi];
        m.y_feature = model.features[yi];
        m.x_label = m.x_feature;
        m.y_label = m.y_feature;
        double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
        Range(fit.x, xi, x0, x1);
        Range(fit.x, yi, y0, y1);
        Range(test.x, xi, x0, x1);
        Range(test.x, yi, y0, y1);
        Widen(x0, x1, 0.10);
        Widen(y0, y1, 0.10);
        m.x_min = x0;
        m.x_max = x1;
        m.y_min = y0;
        m.y_max = y1;
        std::vector<double> base = FeatureMedians(fit.x, d);
        m.held_at = settings.held;
        if (settings.held == BoundaryHeld::Row) {
            size_t at = 0;
            for (size_t i = 0; i < fit.row.size(); ++i)
                if (fit.row[i] == settings.held_row) {
                    at = i;
                    break;
                }
            for (size_t f = 0; f < d; ++f)
                if (std::isfinite(fit.x[at][f])) base[f] = fit.x[at][f];
            m.held_row = at < fit.row.size() ? fit.row[at] : at + 1;
            for (const auto& [name, value] : settings.held_values) {
                const size_t f = FeatureIndex(model.features, name, d);
                if (f < d && f != xi && f != yi && std::isfinite(value)) {
                    base[f] = value;
                    m.held_typed = true;
                }
            }
        }
        for (size_t f = 0; f < d; ++f)
            if (f != xi && f != yi) m.held.push_back({model.features[f], base[f]});

        const int g = std::clamp(settings.grid, kBoundaryGridMin, kBoundaryGridMax);
        m.grid = g;
        const size_t cells = static_cast<size_t>(g) * static_cast<size_t>(g);
        const double dx = (x1 - x0) / g, dy = (y1 - y0) / g;
        m.cell_class.assign(cells, 0);
        m.cell_confidence.assign(cells, NAN);
        m.cell_shade.assign(cells, static_cast<uint8_t>(kBoundaryShadeLevels - 1));
        const double tie = 1.0 / static_cast<double>(k);
        BoundaryMatrix chunk;
        for (size_t at = 0; at < cells; at += kPredictChunk) {
            const size_t end = std::min(cells, at + kPredictChunk);
            chunk.assign(end - at, base);
            for (size_t i = at; i < end; ++i) {
                const size_t r = i / static_cast<size_t>(g), c = i % static_cast<size_t>(g);
                chunk[i - at][xi] = x0 + (static_cast<double>(c) + 0.5) * dx;
                chunk[i - at][yi] = y0 + (static_cast<double>(r) + 0.5) * dy;
            }
            std::vector<int> labels;
            BoundaryMatrix probabilities;
            if (!PredictRows(model, chunk, labels, probabilities, error, stop)) {
                problem = error == "stopped" ? std::string() : model.name + " could not predict the grid: " + error;
                return m;
            }
            for (size_t i = at; i < end; ++i) {
                const int label = labels[i - at];
                m.cell_class[i] = label;
                if (probabilities.empty()) continue;
                const auto& p = probabilities[i - at];
                const double conf = static_cast<size_t>(label) < p.size() ? p[static_cast<size_t>(label)] : NAN;
                m.cell_confidence[i] = static_cast<float>(conf);
                const double t = std::isfinite(conf) ? std::clamp((conf - tie) / (1.0 - tie), 0.0, 1.0) : 0.0;
                m.cell_shade[i] = static_cast<uint8_t>(std::lround(t * (kBoundaryShadeLevels - 1)));
            }
        }
        m.edges = Edges(m.cell_class, g, x0, y0, dx, dy);
        for (size_t j = 0; j < drawn.size(); ++j) {
            const auto& r = set.x[drawn[j]];
            m.points.push_back({r[xi], r[yi], set.truth[drawn[j]], drawn_label[j], set.row[drawn[j]]});
        }
    }
    m.rows_drawn = m.points.size();
    if (settings.only_wrong) std::erase_if(m.points, [](const BoundaryPoint& p) { return !p.Wrong(); });

    // The words.
    const std::string feature_count = std::to_string(d) + " features";
    const std::string model_words = model.kind.empty() ? model.name : model.kind;
    if (m.view == BoundaryView::PcaMap) {
        m.header = std::string("PCA map of the ") + (use_test ? "test rows" : "training rows") + " \xC2\xB7 " + model_words +
                   " \xC2\xB7 " + feature_count;
        m.caption = "PCA of the " + feature_count + ", scaled. Colour = the predicted class, a ring = wrong. This is a map of "
                    "the rows, not a boundary: the space between rows is not predicted, and two rows close here can be far "
                    "apart in the " + feature_count + ".";
    } else {
        m.header = "Decision boundary \xC2\xB7 " + model_words + " \xC2\xB7 " + feature_count + " \xC2\xB7 grid " +
                   std::to_string(m.grid) + " \xC3\x97 " + std::to_string(m.grid);
        if (d > 2) {
            std::vector<std::string> held;
            for (const auto& [name, value] : m.held) held.push_back(name + " " + BoundaryNumber(value));
            std::string where;
            if (m.held_at == BoundaryHeld::Median)
                where = " held at their training median.";
            else
                where = " held at the values of training row " + CountText(m.held_row) +
                        (m.held_typed ? ", with the values typed here." : ".");
            m.caption = "A slice: " + m.x_feature + " and " + m.y_feature + " vary; " + ListAnd(held) +
                        (m.held.size() == 1 ? " is" : " are") + where +
                        " Rows whose other features differ from these values can sit on the \"wrong\" side in this "
                        "picture and still be predicted right.";
            if (!m.no_probabilities.empty()) m.caption += " Shade = the predicted class (" + m.no_probabilities + ").";
        } else {
            std::string shade;
            if (m.shading == BoundaryShading::Probability)
                shade = std::string("Shade = how sure the model is: strong colour = sure, close to the background = near ") +
                        (k == 2 ? "50 / 50. " : "a tie. ");
            else if (!m.no_probabilities.empty())
                shade = "Shade = the predicted class (" + m.no_probabilities + "). ";
            else
                shade = "Shade = the predicted class. ";
            m.caption = shade + "The model is run on every grid point (" + CountText(static_cast<size_t>(m.grid) * static_cast<size_t>(m.grid)) +
                        " points); nothing is trained.";
        }
    }
    if (use_test) {
        m.summary = CountText(m.rows_in_set) + " test rows" +
                    (m.test_rows_of ? " (sample of " + CountText(m.test_rows_of) + ")" : std::string());
        if (m.rows_counted > 0) m.summary += " \xC2\xB7 " + CountText(m.wrong) + " wrong \xC2\xB7 accuracy " + Percent(m.accuracy);
        if (m.rows_counted < m.rows_in_set) m.summary += " \xC2\xB7 " + CountText(m.rows_in_set - m.rows_counted) + " without a known class";
        if (m.rows_drawn < m.rows_in_set) m.summary += " \xC2\xB7 " + CountText(m.rows_drawn) + " drawn";
        if (m.test_rows_left_out > 0)
            m.summary += " \xC2\xB7 " + CountText(m.test_rows_left_out) + " left out (row not found)";
    } else {
        const size_t of = m.fit_rows_of ? m.fit_rows_of : fit.x.size();
        m.summary = CountText(m.rows_in_set) + " training rows" +
                    (m.rows_in_set < of ? " (sample of " + CountText(of) + ")" : std::string());
        if (m.rows_counted > 0) m.summary += " \xC2\xB7 " + CountText(m.wrong) + " wrong";
        if (m.no_test_rows)
            m.summary += m.test_rows_left_out > 0 ? " \xC2\xB7 test rows not found" : " \xC2\xB7 no test rows yet";
    }
    if (m.no_test_rows && m.test_rows_left_out > 0)
        m.notice = "No test rows drawn: none of the last test's " + CountText(m.test_rows_left_out) +
                   " rows could be found (each row number is missing or past the table it was tested on). The dots "
                   "are a sample of the rows the model was fitted on; run the test again to draw its rows.";
    else if (m.no_test_rows)
        m.notice = "No test rows yet: the dots are a sample of the rows the model was fitted on. To draw test rows and mark "
                   "the wrong ones, " +
                   (model.how_to_test.empty()
                        ? std::string("link the model's output into a Classic Model Predictor that reads other rows.")
                        : model.how_to_test);
    return m;
}

std::string BoundaryPythonScript(const BoundaryMap& m, const std::string& title, const std::vector<std::string>& colours) {
    std::ostringstream o;
    o.precision(10);
    const auto quoted = [](const std::string& s) { return PythonStringLiteral(s); };
    o << "# " << (m.view == BoundaryView::PcaMap ? "PCA map of the rows" : "Decision boundary") << " from the CyxWiz Plot node.\n";
    o << "import numpy as np\nimport matplotlib.pyplot as plt\nfrom matplotlib.colors import to_rgba_array\n\n";
    o << "classes = [";
    for (size_t i = 0; i < m.classes.size(); ++i) o << (i ? ", " : "") << quoted(m.classes[i]);
    o << "]\ncolours = [";
    for (size_t i = 0; i < m.classes.size(); ++i) o << (i ? ", " : "") << quoted(colours.empty() ? "#808080" : colours[i % colours.size()]);
    o << "]\n";
    o << "fig, ax = plt.subplots(figsize=(7, 6))\n";
    if (m.view == BoundaryView::Slice && m.grid > 0) {
        o << "# The predicted class of each grid cell, row 0 at the bottom.\n";
        o << "cells = np.array([\n";
        const size_t g = static_cast<size_t>(m.grid);
        for (size_t r = 0; r < g; ++r) {
            o << "    [";
            for (size_t c = 0; c < g; ++c) o << (c ? "," : "") << m.cell_class[r * g + c];
            o << "],\n";
        }
        o << "])\n";
        // The cells' strength as the plot draws it (BoundaryShadeAlpha).
        const float faint = BoundaryShadeAlpha(m.shading, 0);
        const float strong = BoundaryShadeAlpha(m.shading, static_cast<uint8_t>(kBoundaryShadeLevels - 1));
        const auto alpha_text = [](float a) {
            char text[16];
            std::snprintf(text, sizeof(text), "%.3g", a);
            return std::string(text);
        };
        if (m.shading == BoundaryShading::Probability && m.cell_shade.size() == g * g) {
            o << "# How sure the model is in each cell: 0 (a tie) to " << kBoundaryShadeLevels - 1 << " (sure).\n";
            o << "levels = np.array([\n";
            for (size_t r = 0; r < g; ++r) {
                o << "    [";
                for (size_t c = 0; c < g; ++c) o << (c ? "," : "") << static_cast<int>(m.cell_shade[r * g + c]);
                o << "],\n";
            }
            o << "])\n";
            o << "alpha = " << alpha_text(faint) << " + " << alpha_text(strong - faint) << " * levels / "
              << kBoundaryShadeLevels - 1 << "\n";
        } else {
            o << "alpha = np.full(cells.shape, " << alpha_text(strong) << ")  # every cell alike: the class only\n";
        }
        o << "rgba = to_rgba_array(colours)[cells]\nrgba[..., 3] = alpha\n";
        o << "ax.imshow(rgba, origin='lower', extent=(" << m.x_min << ", " << m.x_max << ", " << m.y_min << ", " << m.y_max
          << "), aspect='auto', interpolation='nearest')\n";
    }
    o << "# The rows on top: x, y, true class (-1: unknown), predicted class.\n";
    o << "rows = np.array([\n";
    for (const auto& p : m.points) o << "    [" << p.x << ", " << p.y << ", " << p.truth << ", " << p.predicted << "],\n";
    o << "]).reshape(-1, 4)\n";
    const bool pca = m.view == BoundaryView::PcaMap;
    o << "colour_of = " << (pca ? "rows[:, 3]" : "np.where(rows[:, 2] >= 0, rows[:, 2], rows[:, 3])") << ".astype(int)\n";
    o << "ax.scatter(rows[:, 0], rows[:, 1], c=[colours[i] for i in colour_of], s=22, edgecolors='black', linewidths=0.6)\n";
    o << "wrong = (rows[:, 2] >= 0) & (rows[:, 2] != rows[:, 3])\n";
    o << "ax.scatter(rows[wrong, 0], rows[wrong, 1], s=110, facecolors='none', edgecolors='red', linewidths=1.6, "
         "label='wrong prediction')\n";
    o << "for i, name in enumerate(classes):\n    ax.scatter([], [], c=colours[i], label=name)\n";
    o << "ax.set_xlim(" << m.x_min << ", " << m.x_max << ")\nax.set_ylim(" << m.y_min << ", " << m.y_max << ")\n";
    o << "ax.set_xlabel(" << quoted(m.x_label) << ")\nax.set_ylabel(" << quoted(m.y_label) << ")\n";
    o << "ax.set_title(" << quoted(title) << ")\nax.legend(loc='best', fontsize=8)\nplt.tight_layout()\nplt.show()\n";
    return o.str();
}

}  // namespace cyxwiz::plot
