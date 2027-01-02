#include "preference_presentation.h"
#include "test_results_presentation.h"

#include "compiled_node_presentation.h"
#include "roc_threshold_points.h"
#include "test_regression_rows.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>

namespace cyxwiz::test_report {

namespace {

std::string Fixed(double value, int decimals) {
    char text[64];
    const int written = std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    // A finite R-squared can have more integer digits than the whole buffer.
    if (written < 0 || static_cast<size_t>(written) >= sizeof(text))
        std::snprintf(text, sizeof(text), "%.*e", decimals, value);
    return text;
}

std::string Percent(double fraction) {
    return Fixed(fraction * 100.0, 2) + "%";
}

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

Tone AccuracyTone(double accuracy) {
    if (accuracy >= 0.85) return Tone::Ok;
    if (accuracy >= 0.5) return Tone::Warning;
    return Tone::Error;
}

std::string Count(long long n) {
    return FormatCompiledCount(n);
}

// The measure's value where its tiles say the rest beside it ("9.8 %"); a
// value without them in all its words ("0.718 (A 0.733, B 0.703)").
std::string ShortMeasure(const TestingMetrics& m) {
    return m.test_measure.value && !m.test_measure.detail.empty() ? MeasureText(*m.measure, *m.test_measure.value)
                                                                  : MeasureTestWords(*m.measure, m.test_measure);
}

}  // namespace

Comparison CompareRuns(const TestingMetrics& a, const TestingMetrics& b) {
    if (IsFailedRun(a) || IsFailedRun(b)) return {};
    Comparison v;
    if (a.regression_mode != b.regression_mode || a.causal_lm_mode != b.causal_lm_mode ||
        a.preference_mode != b.preference_mode || a.metric_learning_mode != b.metric_learning_mode ||
        a.time_to_event_mode != b.time_to_event_mode ||
        MeasuredInsteadOfAccuracy(a.measure) != MeasuredInsteadOfAccuracy(b.measure) ||
        (a.measure && b.measure && a.measure->key != b.measure->key)) {
        v.note = "The two tests use different tasks or measures. Run the same kind of test again to compare results.";
        return v;
    }
    struct Row {
        const char* name;
        double previous, latest;
        bool percent, lower_is_better, show;
        bool sample_count = false;
    };
    const bool classification = b.Classifies();
    const Row rows[] = {
        // No loss for Test classes that are not in Train.
        {"Loss", a.test_loss, b.test_loss, false, true, std::isfinite(a.test_loss) && std::isfinite(b.test_loss)},
        {"Accuracy", a.test_accuracy, b.test_accuracy, true, false, classification || b.causal_lm_mode},
        {"Macro precision", a.macro_precision, b.macro_precision, true, false, classification},
        {"Macro recall", a.macro_recall, b.macro_recall, true, false, classification},
        {"Macro F1", a.macro_f1, b.macro_f1, true, false, classification},
        {"Weighted F1", a.weighted_f1, b.weighted_f1, true, false, classification},
        {"MAE", a.test_mae, b.test_mae, false, true, b.regression_mode},
        {"RMSE", a.test_rmse, b.test_rmse, false, true, b.regression_mode},
        {"Samples", 0, 0, false, false, true, true},
        {"Time (s)", a.total_time_seconds, b.total_time_seconds, false, true, true},
    };
    // The model's own measure, when both tests have it: after the loss.
    const auto add_measure = [&] {
        if (!a.measure || !b.measure || a.measure->key != b.measure->key) return;
        const RunMeasure& measure = *b.measure;
        const std::optional<double> before = a.test_measure.value, now = b.test_measure.value;
        ComparisonRow row;
        row.metric = measure.name;
        row.previous = before ? FineMeasureText(measure, *before) : measure.none_test;
        row.latest = now ? FineMeasureText(measure, *now) : measure.none_test;
        if (before && now) {
            const double change = *now - *before;
            row.change = (change < 0.0 ? "-" : "+") + MeasureChangeText(measure, change);
            if (change != 0.0) row.change_tone = BetterMeasure(measure, *now, *before) ? Tone::Ok : Tone::Warning;
        }
        v.rows.push_back(std::move(row));
    };
    for (const Row& r : rows) {
        if (!r.show) {
            if (&r == &rows[0]) add_measure();
            continue;
        }
        ComparisonRow out;
        out.metric = r.name;
        if (r.sample_count) {
            // Counts above 2^53 lose units in double. Even INT64_MAX would
            // round up to an unrepresentable signed integer on conversion back.
            out.previous = Count(a.total_samples);
            out.latest = Count(b.total_samples);
            const bool down = b.total_samples < a.total_samples;
            const auto previous = static_cast<uint64_t>(a.total_samples);
            const auto latest = static_cast<uint64_t>(b.total_samples);
            out.change = (down ? "-" : "+") + std::to_string(down ? previous - latest : latest - previous);
            if (a.total_samples != b.total_samples) out.change_tone = down ? Tone::Warning : Tone::Ok;
            v.rows.push_back(std::move(out));
            continue;
        }
        const double scale = r.percent ? 100.0 : 1.0;
        const auto format = [&](double x) {
            return r.percent ? Fixed(x * scale, 2) + "%" : Fixed(x, 4);
        };
        out.previous = format(r.previous);
        out.latest = format(r.latest);
        const double delta = (r.latest - r.previous) * scale;
        char text[64];
        std::snprintf(text, sizeof(text), r.percent ? "%+.2f points" : "%+.4f", delta);
        out.change = text;
        if (delta != 0.0) out.change_tone = (r.lower_is_better ? delta < 0.0 : delta > 0.0) ? Tone::Ok : Tone::Warning;
        v.rows.push_back(std::move(out));
        if (&r == &rows[0]) add_measure();
    }
    if (a.partial || b.partial)
        v.note = a.partial && b.partial ? "Both runs were quick tests (first batches only)."
               : b.partial              ? "The latest run was a quick test (first batches only)."
                                        : "The previous run was a quick test (first batches only).";
    return v;
}

bool IsFailedRun(const TestingMetrics& m) {
    return !m.is_complete && !m.status_message.empty();
}

// Scatter row indices into descending score ranges before comparing them.
// This keeps the exact double scores, bounds the auxiliary storage and lets
// a background request stop between small sorts, even for very large runs.
static bool OrderRegressionErrors(std::vector<double>& errors, std::vector<int>& order,
                                  const std::function<bool()>& cancelled) {
    const size_t n = errors.size();
    const bool sorted = std::is_sorted(errors.begin(), errors.end(), std::greater<double>{});
    if (sorted) std::vector<double>().swap(errors);
    const auto before = [&](int a, int b) {
        const double x = errors[static_cast<size_t>(a)], y = errors[static_cast<size_t>(b)];
        return x != y ? x > y : a < b;
    };
    constexpr size_t block = 16384;
    const auto sort_range = [&](size_t first, size_t end) {
        if (cancelled && cancelled()) return false;
        if (end - first < 2) return true;
        auto begin = order.begin() + first, finish = order.begin() + end;
        if (!cancelled || end - first < block) {
            std::sort(begin, finish, before);
            return true;
        }
        // Skewed data can still leave one large range. Interrupt the serial
        // sort without changing its ordering predicate or adding a merge buffer.
        struct SortCancelled {};
        size_t comparisons = 0;
        try {
            std::sort(begin, finish, [&](int a, int b) {
                if (++comparisons % block == 0 && cancelled()) throw SortCancelled{};
                return before(a, b);
            });
        } catch (const SortCancelled&) {
            return false;
        }
        return true;
    };
    if (sorted || n < block) {
        order.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (i % block == 0 && cancelled && cancelled()) return false;
            order.push_back(static_cast<int>(i));
        }
        return sorted || sort_range(0, n);
    }
    // Scores are finite nonnegative means or -1 for missing. The last
    // range is reserved for missing rows, which retain their original order.
    constexpr size_t ranges = 256;
    std::array<size_t, ranges + 1> offsets{};
    const double high = *std::max_element(errors.begin(), errors.end());
    const auto bucket = [high](double value) -> size_t {
        if (value < 0) return ranges;
        if (high <= 0) return 0;
        return ranges - 1 - static_cast<size_t>((value / high) * (ranges - 1));
    };
    for (size_t i = 0; i < n; ++i) {
        if (i % block == 0 && cancelled && cancelled()) return false;
        ++offsets[bucket(errors[i])];
    }
    size_t start = 0;
    for (auto& count : offsets) {
        const size_t length = count;
        count = start;
        start += length;
    }
    order.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (i % block == 0 && cancelled && cancelled()) return false;
        order[offsets[bucket(errors[i])]++] = static_cast<int>(i);
    }
    start = 0;
    for (size_t i = 0; i < ranges; ++i) {
        if (offsets[i] != start && !sort_range(start, offsets[i])) return false;
        start = offsets[i];
    }
    return true;
}

// Select once per request. The synchronous evaluation table scans every
// target for its top-k rows and bias, but has no cancellation work to poll.
template <bool Cancellable>
static double RankRegressionRowsImpl(const TestingMetrics& m, RegressionRows rows, size_t limit,
                                     std::vector<int>& order, const std::function<bool()>& cancelled) {
    order.clear();
    const auto kept = KeptRegressionRows(m);
    // Rows that have an error of their own are in its order.
    const bool own = !m.row_errors.empty();
    const RegressionRows ranked{0, own ? m.row_errors.size() : rows.count};
    if (!ranked.count || rows.problem || !ranked.FitsView() || rows.count != kept.count || rows.width != kept.width ||
        (Cancellable && cancelled())) return NAN;
    limit = std::min(limit, ranked.count);
    double bias = 0.0;
    size_t measured = 0;
    if (!limit) {
        // The overview needs only the signed bias. Avoid both the ranking
        // storage and the per-row absolute error reduction.
        for (size_t i = 0; i < m.regression_truth.size(); ++i) {
            if (Cancellable && i && i % 4096 == 0 && cancelled()) return NAN;
            const double e = static_cast<double>(m.regression_predictions[i]) - m.regression_truth[i];
            if (!std::isfinite(e)) continue;
            bias += e;
            ++measured;
        }
        if (Cancellable && cancelled()) return NAN;
        return measured ? bias / static_cast<double>(measured) : NAN;
    }
    // The panel needs every row. The evaluation node usually needs only
    // twenty, so keep its worst k rows in a heap instead of sorting the run.
    struct Entry { double error; int index; };
    const auto worse = [](Entry a, Entry b) {
        return a.error != b.error ? a.error > b.error : a.index < b.index;
    };
    std::vector<Entry> heap;
    std::vector<double> errors;
    if (limit == ranked.count) errors.reserve(ranked.count);
    else heap.reserve(limit);
    for (size_t row = 0; row < std::max(rows.count, ranked.count); ++row) {
        if (Cancellable && own && row && row % 4096 == 0 && cancelled()) return NAN;
        double absolute = 0.0;
        size_t count = 0;
        for (size_t target = 0; row < rows.count && target < rows.width; ++target) {
            const size_t i = row * rows.width + target;
            if (Cancellable && i && i % 4096 == 0 && cancelled()) return NAN;
            const double e = static_cast<double>(m.regression_predictions[i]) - m.regression_truth[i];
            if (!std::isfinite(e)) continue;
            bias += e;
            absolute += std::abs(e);
            ++count;
        }
        measured += count;
        if (row >= ranked.count) continue;
        // A model that diverged has infinite errors: first, and finite for the order's ranges.
        const double error = own ? (std::isnan(m.row_errors[row]) ? -1.0 : std::min<double>(m.row_errors[row], (std::numeric_limits<float>::max)()))
                                 : count ? absolute / static_cast<double>(count) : -1.0;
        const Entry item{error, static_cast<int>(row)};
        if (limit == ranked.count) {
            errors.push_back(item.error);
        } else if (heap.size() < limit || worse(item, heap.front())) {
            if (heap.size() == limit) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.pop_back();
            }
            heap.push_back(item);
            std::push_heap(heap.begin(), heap.end(), worse);
        }
    }
    if (Cancellable && cancelled()) return NAN;
    if (limit == ranked.count) {
        if (!OrderRegressionErrors(errors, order, cancelled)) {
            order.clear();
            return NAN;
        }
    } else {
        std::sort_heap(heap.begin(), heap.end(), worse);
        order.reserve(limit);
        for (const auto& item : heap) order.push_back(item.index);
    }
    if (Cancellable && cancelled()) {
        order.clear();
        return NAN;
    }
    return measured ? bias / static_cast<double>(measured) : NAN;
}

double RankRegressionRows(const TestingMetrics& m, RegressionRows rows, size_t limit, std::vector<int>& order) {
    return RankRegressionRowsImpl<false>(m, rows, limit, order, {});
}

double RankRegressionRows(const TestingMetrics& m, RegressionRows rows, size_t limit, std::vector<int>& order,
                          const std::function<bool()>& cancelled) {
    if (!cancelled) return RankRegressionRows(m, rows, limit, order);
    return RankRegressionRowsImpl<true>(m, rows, limit, order, cancelled);
}

std::string ClassName(const TestingMetrics& m, int index) {
    if (index >= 0 && static_cast<size_t>(index) < m.per_class_metrics.size() &&
        !m.per_class_metrics[static_cast<size_t>(index)].class_name.empty())
        return m.per_class_metrics[static_cast<size_t>(index)].class_name;
    if (index >= 0 && static_cast<size_t>(index) < m.confusion_matrix.class_names.size() &&
        !m.confusion_matrix.class_names[static_cast<size_t>(index)].empty())
        return m.confusion_matrix.class_names[static_cast<size_t>(index)];
    return "Class " + std::to_string(index);
}

static View BuildTestView(const TestingMetrics& m, const TestingMetrics* previous, bool rank_regression) {
    View v;
    v.kind = m.causal_lm_mode ? "causal_lm" : m.regression_mode ? "regression"
           : MeasuredInsteadOfAccuracy(m.measure) ? m.measure->task
           : m.metric_learning_mode ? "metric_learning" : "classification";
    v.classification = m.Classifies();
    v.subtitle = Count(m.total_samples) + (m.causal_lm_mode ? " windows" : " test samples");
    if (!m.tested_dataset.empty()) v.subtitle += " of " + m.tested_dataset;
    if (m.total_time_seconds > 0.0f) v.subtitle += ", " + Fixed(m.total_time_seconds, 2) + " s";
    if (!m.tested_model.empty()) {
        v.subtitle = m.tested_model + ", on " + v.subtitle;
        v.subtitle[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(v.subtitle[0])));
    }
    if (m.partial && m.pair_scores)
        v.note = "Quick test: " + Count(static_cast<long long>(m.pair_scores->rows)) +
                 " rows, spread evenly over the Test part. Train > Test > Run Test covers the whole test split.";
    else if (m.partial)
        v.note = "Quick test: the first " + std::to_string(m.batch_limit) + " of " + std::to_string(m.total_batches) +
                 " batches. Train > Test > Run Test covers the whole test split.";

    if (m.partial || !m.test_measure.note.empty()) v.note_tone = Tone::Warning;

    if (m.causal_lm_mode) {
        v.headline = "Token accuracy " + Percent(m.test_accuracy);
        v.headline_tone = AccuracyTone(m.test_accuracy);
        v.chips = {{"loss " + Fixed(m.test_loss, 4), Tone::Neutral},
                   {Count(static_cast<long long>(m.total_target_values)) + " target tokens", Tone::Neutral}};
        // Preference Loss (DPO): the loss is the pair loss; token accuracy reads the chosen answers.
        if (m.preference_mode) {
            v.chips.front().text = "pair loss " + Fixed(m.test_loss, 4);
            v.chips.push_back({Count(static_cast<long long>(m.preference_pairs)) + " pairs", Tone::Neutral});
            v.tiles = {{Fixed(m.test_margin, 4), "Margin",
                        preference::kMarginHelp},
                       {Percent(m.test_reward_accuracy), "Reward accuracy",
                        preference::kGainHelp}};
        }
    } else if (MeasuredInsteadOfAccuracy(m.measure)) {
        // The model's own measure is what it is judged by (a time-to-event
        // model's C-index, TOFIX269 269.1).
        v.headline = "Test " + MeasureMidName(*m.measure) + " " + ShortMeasure(m);
        v.headline_tone = Tone::Neutral;
        if (std::isfinite(m.test_loss))
            v.chips.push_back({(m.time_to_event_mode ? "Cox loss " : "loss ") + Fixed(m.test_loss, 4), Tone::Neutral});
        if (m.batches_without_event > 0)
            v.chips.push_back({Count(static_cast<long long>(m.batches_without_event)) + " batches with no event",
                               Tone::Warning});
    } else if (m.regression_mode) {
        v.headline = "MAE " + Fixed(m.test_mae, 4);
        v.headline_tone = Tone::Neutral;
        v.chips = {{"RMSE " + Fixed(m.test_rmse, 4), Tone::Neutral}};
        if (const double r2 = RegressionRSquared(m); std::isfinite(r2)) v.chips.push_back({"R\xC2\xB2 " + Fixed(r2, 4), Tone::Neutral});
        // A table read as a test has no loss (NaN).
        if (std::isfinite(m.test_loss)) v.chips.push_back({"loss " + Fixed(m.test_loss, 4), Tone::Neutral});
        v.chips.push_back({Count(static_cast<long long>(m.total_target_values)) + " target values", Tone::Neutral});
    } else {
        v.headline = std::string(m.metric_learning_mode ? "1-NN accuracy " : "Accuracy ") + Percent(m.test_accuracy);
        v.headline_tone = AccuracyTone(m.test_accuracy);
        if (m.metric_learning_mode) {
            const std::string nn = "Each test row takes the class of its nearest other test row in the embedding space.";
            v.note = v.note.empty() ? nn : nn + " " + v.note;
        }
        if (std::isfinite(m.test_loss)) v.chips.push_back({"loss " + Fixed(m.test_loss, 4), Tone::Neutral});
        // The F1s, AUC and the per-class tiles come from the kept rows.
        if (m.rows_note.empty()) {
            v.chips.push_back({"macro F1 " + Fixed(m.macro_f1, 4), Tone::Neutral});
            v.chips.push_back({"weighted F1 " + Fixed(m.weighted_f1, 4), Tone::Neutral});
            if (m.roc && m.roc->success) v.chips.push_back({"AUC " + Fixed(m.roc->auc, 4), Tone::Neutral});
            v.tiles = {{Fixed(m.macro_precision, 4), "macro precision"},
                       {Fixed(m.macro_recall, 4), "macro recall"},
                       {Fixed(m.macro_f1, 4), "macro F1"},
                       {Fixed(m.weighted_f1, 4), "weighted F1"}};
        }
    }
    // The model's own measure: its table, its tiles (the value with its detail,
    // then the figures that have a name), and what it means or why it is not what
    // was asked for. With a table the headline alone has the value.
    if (m.measure) {
        v.measure_table = m.test_measure.table;
        if (!m.test_measure.detail.empty() && !v.measure_table)
            v.measure_tiles.push_back(
                {m.measure->name, ShortMeasure(m), m.test_measure.detail});
        for (const RunMeasureFigure& figure : m.test_measure.figures)
            if (!figure.name.empty() && !(figure.in_table && v.measure_table))
                v.measure_tiles.push_back({figure.name, figure.text, figure.detail});
        const std::string& about = m.test_measure.note.empty() ? m.measure->test_about : m.test_measure.note;
        if (!about.empty()) v.note = v.note.empty() ? about : about + " " + v.note;
    }
    if (m.pair_scores) {
        v.pair_scores = PairScoresChartOf(*m.pair_scores);
        if (m.measure && m.measure->judges_run && m.measure->key == kEqualErrorRateKey)
            v.pair_scores.note = "Early stopping and the best checkpoint follow the equal error rate.";
    }
    // A graph that reads several inputs keeps no rows (TOFIX251 251.13).
    if (!m.rows_note.empty()) v.note = v.note.empty() ? m.rows_note : m.rows_note + " " + v.note;
    // A graph with several losses (TOFIX251 251.15): the loss chip is their
    // total; each loss with its weight, and what the single figures are.
    for (const TestLossPart& part : m.loss_parts) {
        char weight[32] = "";
        if (part.weight != 1.0f) std::snprintf(weight, sizeof(weight), " x %g", static_cast<double>(part.weight));
        v.facts.emplace_back("Loss '" + part.label + "'" + weight, Fixed(part.loss, 4));
    }
    if (!m.loss_parts_note.empty()) v.note = v.note.empty() ? m.loss_parts_note : m.loss_parts_note + " " + v.note;
    if (m.samples_per_second > 0.0f)
        v.chips.push_back({Count(static_cast<long long>(m.samples_per_second + 0.5f)) + " samples/s", Tone::Neutral});

    if (m.retrieval_metrics) {
        v.facts.emplace_back("Recall@" + std::to_string(m.retrieval_metrics->k), Fixed(m.retrieval_metrics->recall_at_k, 4));
        v.facts.emplace_back("Mean reciprocal rank", Fixed(m.retrieval_metrics->mean_reciprocal_rank, 4));
    }
    if (m.pair_metrics) {
        const auto& p = *m.pair_metrics;
        char threshold[32];
        std::snprintf(threshold, sizeof(threshold), "%g", p.threshold);
        v.facts.emplace_back("Pair accuracy", Fixed(p.accuracy, 4) + " (threshold " + threshold + ", " +
                                                  Count(static_cast<long long>(p.pair_count)) + " pairs)");
        v.facts.emplace_back(p.cosine ? "Mean cosine" : "Mean distance", "same class " + Fixed(p.positive_distance_mean, 4) + ", other class " +
                                                  Fixed(p.negative_distance_mean, 4));
    }

    if (v.classification) {
        for (size_t i = 0; i < m.per_class_metrics.size(); ++i) {
            const auto& c = m.per_class_metrics[i];
            ClassRow row;
            row.index = static_cast<int>(i);
            row.name = ClassName(m, static_cast<int>(i));
            row.precision = c.precision;
            row.recall = c.recall;
            row.f1 = c.f1_score;
            row.found = c.true_positives;
            row.false_alarms = c.false_positives;
            row.support = c.support;
            row.never_predicted = c.true_positives == 0 && c.false_positives == 0;
            v.classes.push_back(std::move(row));
        }
        if (!v.classes.empty()) {
            const auto best = std::max_element(v.classes.begin(), v.classes.end(),
                                               [](const ClassRow& a, const ClassRow& b) { return a.f1 < b.f1; });
            v.facts.emplace_back("Best class", best->name + ", F1 " + Fixed(best->f1, 4) + " (" + Count(best->found) +
                                                   " of " + Count(best->support) + " found)");
            const float worst_f1 = std::min_element(v.classes.begin(), v.classes.end(), [](const ClassRow& a, const ClassRow& b) {
                                       return a.f1 < b.f1;
                                   })->f1;
            std::string worst;
            bool all_never = true;
            size_t worst_count = 0;
            for (const auto& c : v.classes) {
                if (c.f1 != worst_f1) continue;
                worst += (worst.empty() ? "" : ", ") + c.name;
                all_never = all_never && c.never_predicted;
                ++worst_count;
            }
            v.facts.emplace_back(worst_count == 1 ? "Worst class" : "Worst classes",
                                 worst + ", F1 " + Fixed(worst_f1, 4) + (all_never ? ": never predicted" : ""));
            v.facts.emplace_back("Classes", std::to_string(v.classes.size()));
        }

        const auto& conf = m.confusion_matrix;
        const int n = conf.num_classes;
        if (n > 0 && conf.matrix.size() == static_cast<size_t>(n)) {
            int64_t largest = 0;
            int li = -1, lj = -1;
            for (int i = 0; i < n; ++i) {
                v.matrix.names.push_back(ClassName(m, i));
                v.matrix.counts.push_back(conf.matrix[static_cast<size_t>(i)]);
                int64_t total = 0;
                for (int j = 0; j < n && static_cast<size_t>(j) < conf.matrix[static_cast<size_t>(i)].size(); ++j) {
                    const int64_t value = conf.matrix[static_cast<size_t>(i)][static_cast<size_t>(j)];
                    total += value;
                    v.matrix.max_count = std::max(v.matrix.max_count, value);
                    if (i != j && value > largest) {
                        largest = value;
                        li = i;
                        lj = j;
                    }
                }
                v.matrix.row_totals.push_back(total);
            }
            if (li >= 0)
                v.matrix.largest_confusion = "The largest confusion: true " + ClassName(m, li) + " predicted as " +
                                             ClassName(m, lj) + " (" + Count(largest) + ").";
        }

        const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
        const bool indexable = samples <= static_cast<size_t>((std::numeric_limits<int>::max)());
        for (size_t i = 0; i < samples; ++i) {
            if (m.predictions[i] == m.ground_truth[i]) ++v.correct;
            else if (indexable) v.mistakes.push_back(static_cast<int>(i));
        }
        // The most confident mistakes first: the rows worth a look.
        if (m.confidences.size() >= samples)
            std::stable_sort(v.mistakes.begin(), v.mistakes.end(), [&m](int a, int b) {
                const float left = m.confidences[static_cast<size_t>(a)];
                const float right = m.confidences[static_cast<size_t>(b)];
                // Keep missing or invalid confidence last, in input order.
                return left >= 0 && left <= 1 && (!(right >= 0 && right <= 1) || left > right);
            });
    }

    // A regression's kept rows: the bias (mean of predicted - true over every
    // target value) and the rows by their mean |error|, largest first.
    if (m.regression_mode) {
        const double bias = RankRegressionRows(m, KeptRegressionRows(m), rank_regression ? (std::numeric_limits<size_t>::max)() : 0, v.largest_errors);
        if (std::isfinite(bias)) {
            v.facts.emplace_back("Bias", (bias >= 0.0 ? "+" : "") + Fixed(bias, 4) +
                                             (bias > 0.0 ? " (predicts high)" : bias < 0.0 ? " (predicts low)" : ""));
        }
    }

    if (previous) {
        auto comparison = CompareRuns(*previous, m);
        v.comparison = std::move(comparison.rows);
        v.comparison_note = std::move(comparison.note);
    }
    return v;
}

View BuildView(const TestingMetrics& m, const TestingMetrics* previous) {
    return BuildTestView(m, previous, true);
}

View BuildUnrankedView(const TestingMetrics& m, const TestingMetrics* previous) {
    return BuildTestView(m, previous, false);
}

ThresholdFigures threshold_detail::AtPoint(const ROCCurveData& roc, int positives, int negatives, size_t at) {
    ThresholdFigures f;
    f.threshold = roc.thresholds[at];
    f.tp = threshold_detail::Count(roc.tpr[at], positives);
    f.fp = threshold_detail::Count(roc.fpr[at], negatives);
    f.fn = positives - f.tp;
    f.tn = negatives - f.fp;
    const double tp = f.tp, fp = f.fp, tn = f.tn, fn = f.fn;
    f.precision = tp + fp > 0 ? tp / (tp + fp) : 0.0;
    f.recall = tp / positives;
    f.specificity = tn / negatives;
    f.f1 = (2.0 * tp) / (2.0 * tp + fp + fn);
    f.balanced_accuracy = (f.recall + f.specificity) / 2.0;
    const double d = std::sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    f.mcc = d > 0.0 ? (tp * tn - fp * fn) / d : 0.0;
    f.accuracy = (tp + tn) / (static_cast<double>(positives) + negatives);
    f.ok = true;
    return f;
}

ThresholdFigures AtThreshold(const ROCCurveData& roc, int positives, int negatives, double threshold) {
    ThresholdFigures f;
    if (!std::isnan(threshold) && threshold_detail::PointCount(roc, positives, negatives)) {
        // The last point >= threshold includes every tied score. Point 0
        // represents no positive predictions above the highest score.
        const auto first = roc.thresholds.begin() + 1;
        const auto below = std::upper_bound(first, roc.thresholds.end(), threshold, std::greater<double>());
        f = threshold_detail::AtPoint(roc, positives, negatives, static_cast<size_t>(below - first));
    }
    f.threshold = threshold;
    return f;
}

double BestF1Threshold(const ROCCurveData& roc, int positives, int negatives) {
    const size_t points = threshold_detail::PointCount(roc, positives, negatives);
    double best = NAN, best_f1 = -1.0;
    // From the lowest score up, so a tie keeps the lowest.
    threshold_detail::ForEachScore(roc, points, [&](size_t i) {
        const ThresholdFigures f = threshold_detail::AtPoint(roc, positives, negatives, i);
        if (f.f1 > best_f1) {
            best_f1 = f.f1;
            best = roc.thresholds[i];
        }
    });
    return best;
}

std::vector<ClassRow> SortClasses(std::vector<ClassRow> rows, ClassSort by, bool ascending, const std::string& filter) {
    if (!filter.empty()) {
        const std::string needle = Lower(filter);
        rows.erase(std::remove_if(rows.begin(), rows.end(),
                                  [&](const ClassRow& r) { return Lower(r.name).find(needle) == std::string::npos; }),
                   rows.end());
    }
    const auto key = [by](const ClassRow& r) -> double {
        switch (by) {
            case ClassSort::Name: return r.index;
            case ClassSort::Precision: return r.precision;
            case ClassSort::Recall: return r.recall;
            case ClassSort::F1: return r.f1;
            case ClassSort::Found: return static_cast<double>(r.found);
            case ClassSort::FalseAlarms: return static_cast<double>(r.false_alarms);
            case ClassSort::Support: return static_cast<double>(r.support);
        }
        return r.index;
    };
    std::stable_sort(rows.begin(), rows.end(), [&](const ClassRow& a, const ClassRow& b) {
        if (by == ClassSort::Name) return ascending ? a.name < b.name : b.name < a.name;
        return ascending ? key(a) < key(b) : key(b) < key(a);
    });
    return rows;
}

std::vector<MistakePair> MistakePairs(const TestingMetrics& m) {
    std::map<std::pair<int, int>, int> counts;
    const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
    for (size_t i = 0; i < samples; ++i)
        if (m.predictions[i] != m.ground_truth[i]) ++counts[{m.ground_truth[i], m.predictions[i]}];
    std::vector<MistakePair> pairs;
    for (const auto& [key, count] : counts) pairs.push_back({key.first, key.second, count});
    std::stable_sort(pairs.begin(), pairs.end(), [](const MistakePair& a, const MistakePair& b) { return a.count > b.count; });
    return pairs;
}

std::string ErrorsHeadline(const TestingMetrics& m, const View& v) {
    const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
    if (samples == 0) return "No predictions were kept for this run.";
    if (samples > static_cast<size_t>((std::numeric_limits<int>::max)()))
        return "Too many test rows for the interactive error list.";
    const size_t wrong = v.mistakes.size();
    if (wrong == 0) return "None of the " + Count(static_cast<long long>(samples)) + " test rows is wrong.";
    char right[32];
    std::snprintf(right, sizeof(right), "%.2f %%", 100.0 * static_cast<double>(samples - wrong) / static_cast<double>(samples));
    std::string text = Count(static_cast<long long>(wrong)) + " of the " + Count(static_cast<long long>(samples)) +
                       " test rows " + (wrong == 1 ? "is" : "are") + " wrong (" + right + " right).";
    const auto pairs = MistakePairs(m);
    if (!pairs.empty() && pairs.front().count > 1)
        text += " The commonest mistake is " + WithArticle(ClassName(m, pairs.front().truth)) + " read as " +
                ClassName(m, pairs.front().predicted) + " (" + std::to_string(pairs.front().count) + " rows).";
    text += " Most confident first: these are the ones the model is sure of and wrong about.";
    return text;
}

}  // namespace cyxwiz::test_report
