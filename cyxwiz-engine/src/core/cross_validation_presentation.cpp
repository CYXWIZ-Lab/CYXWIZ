#include "cross_validation_presentation.h"

#include "compiled_node_presentation.h"
#include "csv_records.h"
#include "test_executor.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <sstream>

namespace cyxwiz::folds_view {

namespace {

std::string Fixed(double v, int decimals) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.*f", decimals, v);
    return text;
}

std::string Percent(double fraction, int decimals = 1) { return Fixed(fraction * 100.0, decimals) + "%"; }

// A number to about four significant figures ("318.2", "0.1609", "12,345").
std::string Num(double v) {
    if (!std::isfinite(v)) return "-";
    const double a = std::abs(v);
    if (a >= 10000.0) return FormatCompiledCount(static_cast<long long>(std::llround(v)));
    char text[48];
    std::snprintf(text, sizeof(text), a >= 100.0 ? "%.1f" : a >= 1.0 ? "%.3f" : "%.4f", v);
    return text;
}

std::string Duration(double seconds) {
    if (seconds < 60.0) return Fixed(seconds, seconds < 10.0 ? 1 : 0) + " s";
    const long long s = std::llround(seconds);
    if (s < 3600) return std::to_string(s / 60) + " min " + std::to_string(s % 60) + " s";
    return std::to_string(s / 3600) + " h " + std::to_string((s % 3600) / 60) + " min";
}

double Pick(const CrossValidationScores& s, CurveScore score) {
    switch (score) {
        case CurveScore::Accuracy: return s.accuracy;
        case CurveScore::MacroF1: return s.macro_f1;
        case CurveScore::Loss: return s.loss;
        case CurveScore::Mae: return s.mae;
        case CurveScore::Rmse: return s.rmse;
        case CurveScore::R2: return s.r2;
    }
    return 0.0;
}

bool IsFraction(CurveScore score) { return score == CurveScore::Accuracy || score == CurveScore::MacroF1; }
bool HigherIsBetter(CurveScore score) {
    return score == CurveScore::Accuracy || score == CurveScore::MacroF1 || score == CurveScore::R2;
}

struct Stats {
    double mean = 0.0, sd = 0.0, low = 0.0, high = 0.0;
};
Stats Of(const std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    for (const double x : v) s.mean += x;
    s.mean /= static_cast<double>(v.size());
    double squares = 0.0;
    for (const double x : v) squares += (x - s.mean) * (x - s.mean);
    s.sd = v.size() > 1 ? std::sqrt(squares / static_cast<double>(v.size() - 1)) : 0.0;
    s.low = *std::min_element(v.begin(), v.end());
    s.high = *std::max_element(v.begin(), v.end());
    return s;
}

// The repeat and fold of a training, as the notes name it.
std::string RunName(const CrossValidationRun& r, bool repeats) {
    return repeats ? "Repeat " + std::to_string(r.repeat) + ", fold " + std::to_string(r.fold) : "Fold " + std::to_string(r.fold);
}

std::string Count(double v) { return FormatCompiledCount(std::llround(v)); }

// The upper middle of the values (a whole epoch).
int Median(std::vector<int> values) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::string Capitalised(std::string text) {
    if (!text.empty()) text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    return text;
}

std::optional<double> StratumIndex(const CrossValidationScores& s, const std::string& name) {
    for (const auto& stratum : s.strata)
        if (stratum.stratum == name) return stratum.index;
    return std::nullopt;
}

}  // namespace

std::optional<SingleTest> SingleTestOf(const TestingMetrics& m) {
    if (m.causal_lm_mode) return std::nullopt;
    if (m.time_to_event_mode) {
        if (!m.test_measure.value) return std::nullopt;
        return SingleTest{CrossValidationTarget::TimeToEvent, *m.test_measure.value};
    }
    // Another measure is not in the table.
    if (MeasuredInsteadOfAccuracy(m.measure)) return std::nullopt;
    if (m.regression_mode) return SingleTest{CrossValidationTarget::Numbers, static_cast<double>(m.test_mae)};
    return SingleTest{CrossValidationTarget::Classes, static_cast<double>(m.test_accuracy)};
}

CrossValidationView BuildCrossValidationView(const CrossValidationOutcome& o, std::optional<SingleTest> single_test,
                                             int repeat_filter) {
    CrossValidationView v;
    v.kind = o.kind;
    const bool numbers = o.kind == CrossValidationTarget::Numbers;
    const bool time_to_event = o.kind == CrossValidationTarget::TimeToEvent;
    // Classes have a loss when the folds trained; a fitted model step gives a
    // label, and no loss.
    const bool with_loss = o.kind == CrossValidationTarget::Classes && !o.fitted;
    const bool repeats = o.repeats > 1;
    std::vector<const CrossValidationRun*> runs;
    for (const auto& run : o.runs)
        if (std::abs(run.share - 1.0) < 1e-9) runs.push_back(&run);
    const int k = static_cast<int>(runs.size());
    v.filter = repeats ? std::clamp(repeat_filter, 0, o.repeats) : 0;
    if (repeats) {
        v.filters.push_back("All repeats");
        for (int r = 1; r <= o.repeats; ++r) v.filters.push_back("Repeat " + std::to_string(r));
    }
    // The main score of each training, and the others.
    std::vector<double> main, second, third;
    for (const auto* r : runs) {
        main.push_back(time_to_event ? r->val.c_index.value_or(NAN) : numbers ? r->val.mae : r->val.accuracy);
        second.push_back(numbers ? r->val.rmse : r->val.macro_f1);
        third.push_back(numbers ? r->val.r2 : r->val.loss);
    }
    // A fold whose numbers do not vary has no R-squared (NaN): it is left out
    // of the mean, as in the mean row, and its cell is a dash. A loss that is
    // not finite is a fold that went wrong, and is said.
    std::vector<double> third_scored;
    std::copy_if(third.begin(), third.end(), std::back_inserter(third_scored), [](double v) { return std::isfinite(v); });
    const Stats a = Of(main), b = Of(second), c = Of(third_scored);
    const auto third_text = [&third, numbers](size_t at) {
        return std::isfinite(third[at]) ? Fixed(third[at], 3) : std::string(numbers ? "-" : "not finite");
    };
    const std::string over = " over " + std::to_string(o.folds) + " fold" + (o.folds == 1 ? "" : "s") +
                             (repeats ? " \xC3\x97 " + std::to_string(o.repeats) + " repeats" : std::string());
    v.percent = o.kind == CrossValidationTarget::Classes;
    v.bars = main;
    v.bars_mean = a.mean;
    v.bars_label = time_to_event ? "C-index" : numbers ? "MAE" : "accuracy";
    // Strata (time to event): each one's name, in order.
    std::vector<std::string> strata;
    if (time_to_event)
        for (const auto* r : runs)
            for (const auto& s : r->val.strata)
                if (std::find(strata.begin(), strata.end(), s.stratum) == strata.end()) strata.push_back(s.stratum);
    std::sort(strata.begin(), strata.end());
    std::vector<int> best_epochs;
    for (const auto* r : runs)
        if (r->best_epoch > 0) best_epochs.push_back(r->best_epoch);
    if (time_to_event) {
        v.headline = "C-index " + Fixed(a.mean, 3) + " \xC2\xB1 " + Fixed(a.sd, 3) + over;
        if (!strata.empty()) {
            std::string chip = o.strata_column;
            for (size_t i = 0; i < strata.size(); ++i) {
                std::vector<double> values;
                for (const auto* r : runs)
                    if (const auto index = StratumIndex(r->val, strata[i])) values.push_back(*index);
                chip += (i == 0 ? " " : " \xC2\xB7 ") + strata[i] + " " + (values.empty() ? std::string("-") : Fixed(Of(values).mean, 3));
            }
            v.pills.push_back(chip);
        }
        v.pills.push_back("range " + Fixed(a.low, 3) + " .. " + Fixed(a.high, 3));
        if (!best_epochs.empty())
            v.pills.push_back("best epoch " + std::to_string(Median(best_epochs)) + " (" +
                              std::to_string(*std::min_element(best_epochs.begin(), best_epochs.end())) + " .. " +
                              std::to_string(*std::max_element(best_epochs.begin(), best_epochs.end())) + ")");
        if (k > 0) {
            int64_t few = runs.front()->val.events, many = few;
            for (const auto* r : runs) {
                few = std::min(few, r->val.events);
                many = std::max(many, r->val.events);
            }
            v.pills.push_back((few == many ? Count(static_cast<double>(few)) : Count(static_cast<double>(few)) + "-" + Count(static_cast<double>(many))) +
                              " events per fold");
        }
        v.sentence = "Each fold puts " + Fixed(a.low, 3) + " to " + Fixed(a.high, 3) +
                     " of its comparable pairs in the right order, so expect a C-index of about " + Fixed(a.mean, 2) +
                     " on new rows.";
    } else if (numbers) {
        v.headline = "MAE " + Num(a.mean) + " \xC2\xB1 " + Num(a.sd) + over;
        v.pills = {"RMSE " + Num(b.mean) + " \xC2\xB1 " + Num(b.sd),
                   third_scored.empty() ? std::string("R\xC2\xB2 not defined")
                                        : "R\xC2\xB2 " + Fixed(c.mean, 3) + " \xC2\xB1 " + Fixed(c.sd, 3),
                   "range " + Num(a.low) + " .. " + Num(a.high)};
        v.sentence = "Each fold's MAE is " + Num(a.low) + " to " + Num(a.high) + ", so expect an error of about " + Num(a.mean) +
                     " on new rows.";
    } else {
        v.headline = "Accuracy " + Percent(a.mean) + " \xC2\xB1 " + Fixed(a.sd * 100.0, 1) + over;
        v.pills = {"macro F1 " + Fixed(b.mean, 3) + " \xC2\xB1 " + Fixed(b.sd, 3)};
        if (with_loss)
            v.pills.push_back(third_scored.size() == third.size()
                                  ? "val loss " + Fixed(c.mean, 3) + " \xC2\xB1 " + Fixed(c.sd, 3)
                                  : "val loss not finite in " + std::to_string(third.size() - third_scored.size()) + " of " +
                                        std::to_string(third.size()) + " trainings");
        v.pills.push_back("range " + Percent(a.low) + " .. " + Percent(a.high));
        v.sentence = "Each fold scores " + Percent(a.low) + " to " + Percent(a.high) + ", so expect about " +
                     Percent(std::round(a.mean * 100.0) / 100.0, 0) + " on new rows.";
    }
    if (!time_to_event && !best_epochs.empty())
        v.pills.push_back("best epoch " + std::to_string(Median(best_epochs)) + " (" +
                          std::to_string(*std::min_element(best_epochs.begin(), best_epochs.end())) + " .. " +
                          std::to_string(*std::max_element(best_epochs.begin(), best_epochs.end())) + ")");
    if (o.seconds > 0.0) v.pills.push_back(Duration(o.seconds));
    // The single test, beside the folds when it scored the same way.
    if (single_test && single_test->kind == o.kind && std::isfinite(single_test->value) && k > 1) {
        const double t = single_test->value;
        const std::string shown = time_to_event ? Fixed(t, 3) : numbers ? Num(t) : Percent(t);
        const bool better = numbers ? t < a.low : t > a.high;
        const bool worse = numbers ? t > a.high : t < a.low;
        if (better)
            v.sentence += " The single test said " + shown + ", better than every fold: that split was a lucky one, not a better model.";
        else if (worse)
            v.sentence += " The single test said " + shown + ", worse than every fold: that split was an unlucky one.";
        else
            v.sentence += " The single test's " + shown + " is inside that range.";
    }
    if (time_to_event)
        v.rows_line = FormatCompiledCount(o.rows) + " rows used (" + FormatCompiledCount(o.events) + " events)" +
                      (o.test_rows_left_out > 0 ? "; the graph's " + FormatCompiledCount(o.test_rows_left_out) + " test rows were left out."
                                                : std::string("."));
    else if (o.test_rows_left_out > 0)
        v.rows_line = FormatCompiledCount(o.rows) + " rows used; the graph's " + FormatCompiledCount(o.test_rows_left_out) +
                      " test rows were left out.";
    if (o.validation_part && o.validation_share > 0.0)
        v.rows_line += std::string(v.rows_line.empty() ? "" : " ") + "Each fold's validation part: " +
                       Fixed(o.validation_share * 100.0, 0) + "% of its training rows.";

    // The table's columns.
    if (repeats) v.headers.push_back("Repeat");
    v.headers.push_back("Fold");
    v.frozen_columns = static_cast<int>(v.headers.size());
    v.headers.push_back("training rows");
    v.headers.push_back("validation rows");
    if (o.validation_part) v.headers.push_back("held-out rows");
    if (time_to_event) {
        v.headers.push_back("events");
        if (o.validation_part) {
            v.headers.push_back("best epoch");
            v.headers.push_back("val C-index");
        }
        v.headers.push_back("C-index");
        v.watch_column = static_cast<int>(v.headers.size()) - 1;
        for (const auto& s : strata) v.headers.push_back(o.strata_column + " " + s);
    } else {
        if (o.validation_part) {
            v.headers.push_back("best epoch");
            v.headers.push_back("best val loss");
        }
        const size_t first = v.headers.size();
        static const char* const kNumbers[] = {"MAE", "RMSE", "R\xC2\xB2"};
        static const char* const kClasses[] = {"accuracy", "macro F1", "val loss"};
        for (const char* name : numbers ? kNumbers : kClasses) v.headers.push_back(name);
        if (!numbers && !with_loss) v.headers.pop_back();
        v.watch_column = static_cast<int>(first) + (with_loss ? 2 : 0);
    }

    // A fold that stands well apart: a high loss (classes) or MAE (numbers),
    // a low C-index (time to event), a low accuracy (classes without a loss).
    const std::vector<double>& watch = with_loss ? third : main;
    const Stats w = with_loss ? c : a;
    const bool low_stands_out = !numbers && !with_loss;
    std::vector<double> mean_counts(4, 0.0);
    std::vector<int> shown_epochs;
    int shown = 0;
    for (int i = 0; i < k; ++i) {
        const auto* r = runs[static_cast<size_t>(i)];
        const double score = watch[static_cast<size_t>(i)];
        const bool flagged = k >= 3 && w.sd > 0.0 &&
                             (low_stands_out ? score < w.mean - 1.5 * w.sd : score > w.mean + 1.5 * w.sd);
        const bool in_filter = v.filter == 0 || r->repeat == v.filter;
        v.bar_shown.push_back(in_filter);
        v.bar_flagged.push_back(flagged);
        if (flagged && v.note.empty()) {
            if (time_to_event) {
                v.note = RunName(*r, repeats) + " scores " + Fixed(score, 3) + ", below the mean less 1.5 standard deviations (" +
                         Fixed(w.mean - 1.5 * w.sd, 3) + "): its rows are harder to rank.";
            } else if (low_stands_out) {
                v.note = RunName(*r, repeats) + "'s accuracy (" + Percent(score) + ") stands apart: its rows are harder to classify.";
            } else {
                // High loss with an accuracy that is not low: a few mistakes made with
                // great confidence.
                const bool accuracy_ok = main[static_cast<size_t>(i)] >= a.mean - std::max(a.sd, 0.005);
                const std::string name = RunName(*r, repeats) + "'s";
                v.note = numbers ? name + " MAE (" + Num(score) + ") stands apart: its rows are harder to predict."
                         : accuracy_ok ? name + " loss is high (" + Fixed(score, 3) +
                                             ") though its accuracy is not low: a few mistakes made with great confidence."
                                       : name + " loss is high (" + Fixed(score, 3) + ") and its accuracy low.";
            }
        }
        if (!in_filter) continue;
        FoldRow row;
        row.flagged = flagged;
        if (repeats) row.cells.push_back(std::to_string(r->repeat));
        row.cells.push_back(std::to_string(r->fold));
        row.cells.push_back(FormatCompiledCount(r->train_rows));
        if (o.validation_part) row.cells.push_back(FormatCompiledCount(r->fit_val_rows));
        row.cells.push_back(FormatCompiledCount(r->val_rows));
        mean_counts[0] += static_cast<double>(r->train_rows);
        mean_counts[1] += static_cast<double>(r->fit_val_rows);
        mean_counts[2] += static_cast<double>(r->val_rows);
        mean_counts[3] += static_cast<double>(r->val.events);
        if (r->best_epoch > 0) shown_epochs.push_back(r->best_epoch);
        if (time_to_event) {
            row.cells.push_back(FormatCompiledCount(r->val.events));
            if (o.validation_part) {
                row.cells.push_back(std::to_string(r->best_epoch));
                row.cells.push_back(r->best_val_c_index ? Fixed(*r->best_val_c_index, 3) : std::string("-"));
            }
            row.cells.push_back(Fixed(score, 3));
            for (const auto& s : strata) {
                const auto index = StratumIndex(r->val, s);
                row.cells.push_back(index ? Fixed(*index, 3) : std::string("-"));
            }
        } else {
            if (o.validation_part) {
                row.cells.push_back(std::to_string(r->best_epoch));
                row.cells.push_back(r->best_val_loss ? Fixed(*r->best_val_loss, 3) : std::string("-"));
            }
            const size_t at = static_cast<size_t>(i);
            if (numbers) {
                row.cells.insert(row.cells.end(), {Num(main[at]), Num(second[at]), third_text(at)});
            } else {
                row.cells.insert(row.cells.end(), {Percent(main[at]), Fixed(second[at], 3)});
                if (with_loss) row.cells.push_back(third_text(at));
            }
        }
        ++shown;
        v.rows.push_back(std::move(row));
    }
    // The mean row of the rows shown: the strata's means over the trainings
    // that scored them.
    const std::string label = v.filter == 0 ? "mean" : "mean " + std::to_string(v.filter);
    if (repeats) v.mean.cells = {label, ""};
    else v.mean.cells = {label};
    const double count = std::max(shown, 1);
    v.mean.cells.push_back(Count(mean_counts[0] / count));
    if (o.validation_part) v.mean.cells.push_back(Count(mean_counts[1] / count));
    v.mean.cells.push_back(Count(mean_counts[2] / count));
    const auto mean_over_shown = [&](auto pick) {
        std::vector<double> values;
        for (const auto* r : runs)
            if (v.filter == 0 || r->repeat == v.filter)
                if (const std::optional<double> value = pick(*r); value && std::isfinite(*value)) values.push_back(*value);
        return values.empty() ? std::optional<double>() : std::optional<double>(Of(values).mean);
    };
    const auto shown_text = [](const std::optional<double>& value, int decimals) {
        return value ? Fixed(*value, decimals) : std::string("-");
    };
    if (time_to_event) {
        v.mean.cells.push_back(Count(mean_counts[3] / count));
        if (o.validation_part) {
            v.mean.cells.push_back("median " + std::to_string(Median(shown_epochs)));
            v.mean.cells.push_back(shown_text(mean_over_shown([](const CrossValidationRun& r) { return r.best_val_c_index; }), 3));
        }
        v.mean.cells.push_back(shown_text(mean_over_shown([](const CrossValidationRun& r) { return r.val.c_index; }), 3));
        for (const auto& s : strata)
            v.mean.cells.push_back(
                shown_text(mean_over_shown([&s](const CrossValidationRun& r) { return StratumIndex(r.val, s); }), 3));
    } else {
        if (o.validation_part) {
            v.mean.cells.push_back("median " + std::to_string(Median(shown_epochs)));
            v.mean.cells.push_back(shown_text(mean_over_shown([](const CrossValidationRun& r) { return r.best_val_loss; }), 3));
        }
        const auto m1 = mean_over_shown([&](const CrossValidationRun& r) { return std::optional<double>(numbers ? r.val.mae : r.val.accuracy); });
        const auto m2 = mean_over_shown([&](const CrossValidationRun& r) { return std::optional<double>(numbers ? r.val.rmse : r.val.macro_f1); });
        const auto m3 = mean_over_shown([&](const CrossValidationRun& r) { return std::optional<double>(numbers ? r.val.r2 : r.val.loss); });
        if (numbers) {
            v.mean.cells.insert(v.mean.cells.end(), {m1 ? Num(*m1) : "-", m2 ? Num(*m2) : "-", shown_text(m3, 3)});
        } else {
            v.mean.cells.insert(v.mean.cells.end(), {m1 ? Percent(*m1) : "-", shown_text(m2, 3)});
            if (with_loss) v.mean.cells.push_back(shown_text(m3, 3));
        }
    }

    // A stratum lower than another in most folds (time to event): the gap is
    // steady, not noise.
    if (time_to_event && strata.size() >= 2) {
        std::vector<double> means;
        for (const auto& s : strata) {
            std::vector<double> values;
            for (const auto* r : runs)
                if (const auto index = StratumIndex(r->val, s)) values.push_back(*index);
            means.push_back(values.empty() ? NAN : Of(values).mean);
        }
        size_t low = 0, high = 0;
        for (size_t i = 0; i < means.size(); ++i) {
            if (std::isfinite(means[i]) && (!std::isfinite(means[low]) || means[i] < means[low])) low = i;
            if (std::isfinite(means[i]) && (!std::isfinite(means[high]) || means[i] > means[high])) high = i;
        }
        int lower = 0, both = 0;
        for (const auto* r : runs) {
            const auto l = StratumIndex(r->val, strata[low]), h = StratumIndex(r->val, strata[high]);
            if (!l || !h) continue;
            ++both;
            if (*l < *h) ++lower;
        }
        if (low != high && both > 0 && lower * 2 > both) {
            if (!v.note.empty()) v.note += " ";
            v.note += Capitalised(o.strata_column) + " " + strata[low] + " scores lower than " + strata[high] + " in " +
                      std::to_string(lower) + " of " + std::to_string(both) + " folds.";
        }
    }
    // What the folds' fits left out (a fitted-model graph): each note once,
    // with the folds that gave it ("Fold 2 and fold 4: left out of the fit,
    // one value in every row: 'flag' (coefficient 0).").
    std::vector<std::pair<std::string, std::vector<std::string>>> notes;
    for (const auto* r : runs) {
        if (r->note.empty()) continue;
        const std::string name =
            "fold " + std::to_string(r->fold) + (repeats ? " of repeat " + std::to_string(r->repeat) : std::string());
        const auto it = std::find_if(notes.begin(), notes.end(), [&](const auto& n) { return n.first == r->note; });
        if (it == notes.end()) notes.push_back({r->note, {name}});
        else it->second.push_back(name);
    }
    for (const auto& [text, names] : notes) {
        std::string who;
        for (size_t i = 0; i < names.size(); ++i) who += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
        if (!v.note.empty()) v.note += " ";
        v.note += Capitalised(who) + ": " + text + ".";
    }
    if (!o.try_note.empty()) v.note += (v.note.empty() ? "" : " ") + o.try_note;
    return v;
}

std::vector<CurveScore> CurveScores(CrossValidationTarget kind) {
    return kind == CrossValidationTarget::Numbers ? std::vector<CurveScore>{CurveScore::Mae, CurveScore::Rmse, CurveScore::R2}
                                                  : std::vector<CurveScore>{CurveScore::Accuracy, CurveScore::MacroF1, CurveScore::Loss};
}

const char* CurveScoreName(CurveScore score) {
    switch (score) {
        case CurveScore::Accuracy: return "accuracy";
        case CurveScore::MacroF1: return "macro F1";
        case CurveScore::Loss: return "loss";
        case CurveScore::Mae: return "MAE";
        case CurveScore::Rmse: return "RMSE";
        case CurveScore::R2: return "R\xC2\xB2";
    }
    return "";
}

LearningCurveView BuildLearningCurveView(const CrossValidationOutcome& o, CurveScore score) {
    LearningCurveView v;
    v.score_name = CurveScoreName(score);
    v.percent = IsFraction(score);
    v.higher_is_better = HigherIsBetter(score);
    std::vector<double> shares;
    for (const auto& run : o.runs)
        if (std::find_if(shares.begin(), shares.end(), [&](double s) { return std::abs(s - run.share) < 1e-9; }) == shares.end())
            shares.push_back(run.share);
    std::sort(shares.begin(), shares.end());
    const auto show = [&](double x) { return v.percent ? Percent(x) : Num(x); };
    const auto gap_text = [&](double g) { return v.percent ? Fixed(g * 100.0, 1) : Num(g); };
    for (const double share : shares) {
        std::vector<double> train, val, rows;
        for (const auto& run : o.runs) {
            if (std::abs(run.share - share) > 1e-9) continue;
            train.push_back(Pick(run.train, score));
            val.push_back(Pick(run.val, score));
            rows.push_back(static_cast<double>(run.train_rows));
        }
        const Stats t = Of(train), va = Of(val), r = Of(rows);
        v.points.push_back({share, r.mean, t.mean, t.sd, va.mean, va.sd});
        const double gap = v.higher_is_better ? t.mean - va.mean : va.mean - t.mean;
        v.table.push_back({FormatCompiledCount(std::llround(r.mean)), show(t.mean), show(va.mean), gap_text(gap)});
    }
    if (v.points.size() < 2) return v;
    const auto& last = v.points.back();
    const auto& before = v.points[v.points.size() - 2];
    // "Levels off": validation within a point (or 1% of its value) of the last.
    const double close = v.percent ? 0.01 : std::max(std::abs(last.val_mean) * 0.01, 1e-12);
    const double rise = v.higher_is_better ? last.val_mean - before.val_mean : before.val_mean - last.val_mean;
    const std::string rows = FormatCompiledCount(std::llround(last.rows));
    if (rise > close) {
        v.sentence = "Validation " + v.score_name + " is still improving at " + rows + " rows (" + show(before.val_mean) + " to " +
                     show(last.val_mean) + "): more rows would likely help.";
    } else {
        // Back along the points that are the same within a point or the folds'
        // spread at full size (a dip inside the spread is not a fall).
        const double same = std::max(close, last.val_sd);
        size_t from = v.points.size() - 1;
        while (from > 0 && std::abs(v.points[from - 1].val_mean - last.val_mean) <= same) --from;
        v.sentence = "Validation " + v.score_name + " levels off at about " + show(last.val_mean) + " from " +
                     FormatCompiledCount(std::llround(v.points[from].rows)) + " rows; more of the same rows will not help much.";
    }
    const double gap = v.higher_is_better ? last.train_mean - last.val_mean : last.val_mean - last.train_mean;
    const double scale = v.percent ? 1.0 : std::max(std::abs(last.val_mean), 1e-12);
    const double relative = gap / scale;
    const std::string unit = v.percent ? " points" : "";
    if (relative < 0.03)
        v.advice = "The gap is " + gap_text(std::max(gap, 0.0)) + unit + " at full size, so the model is not memorising. To do better, give it "
                   "more information (more columns) or a larger model, not more rows.";
    else if (relative > 0.10)
        v.advice = "Training scores " + gap_text(gap) + unit + " better than validation at full size: the model memorises its rows. "
                   "More rows, dropout or a smaller model would help.";
    else
        v.advice = "A gap of " + gap_text(gap) + unit + " at full size: some memorising. More rows or a little dropout may help.";
    return v;
}

std::string GraphIdentity(const std::string& project_root, uint64_t graph_generation) {
    return project_root + "\n" + std::to_string(graph_generation);
}

bool OutcomeBelongs(const std::string& run_graph, const std::string& open_graph) {
    return run_graph.empty() || run_graph == open_graph;
}

FinishedRunLine FinishedRun(const CrossValidationOutcome& o, bool learning_curve) {
    FinishedRunLine out;
    const std::string what = learning_curve ? "Learning curve" : "Cross-validation";
    if (o.cancelled) {
        out.cancelled = true;
        out.line = what + " cancelled";
        return out;
    }
    if (!o.ok) {
        out.failed = true;
        out.line = what + " failed: " + o.error;
        return out;
    }
    if (learning_curve) {
        std::vector<double> shares;
        for (const auto& r : o.runs)
            if (std::find(shares.begin(), shares.end(), r.share) == shares.end()) shares.push_back(r.share);
        const std::string count = std::to_string(shares.size()) + (shares.size() == 1 ? " share" : " shares") + " \xC3\x97 " +
                                  std::to_string(o.folds) + " folds";
        out.stage = "learning curve: " + count;
        out.line = what + " \xC2\xB7 " + count + " \xC2\xB7 " + Duration(o.seconds);
        return out;
    }
    out.stage = "cross-validation: " + std::to_string(o.folds) + " folds" +
                (o.repeats > 1 ? " \xC3\x97 " + std::to_string(o.repeats) + " repeats" : std::string());
    out.line = what + " \xC2\xB7 " + BuildCrossValidationView(o).headline + " \xC2\xB7 " + Duration(o.seconds);
    return out;
}

std::string ProgressLine(const CrossValidationProgress& p, double elapsed, const std::vector<CrossValidationRun>& finished) {
    std::string line = p.repeats > 1 ? "Repeat " + std::to_string(p.repeat) + " of " + std::to_string(p.repeats) + " \xC2\xB7 fold "
                                     : std::string("Fold ");
    line += std::to_string(p.fold) + " of " + std::to_string(p.folds);
    if (p.share < 1.0 - 1e-9) line += " (training rows " + Fixed(p.share * 100.0, 0) + "%)";
    if (!p.waiting.empty()) return line + " \xC2\xB7 " + p.waiting;  // no epoch or time left until it starts
    if (p.epochs > 0) line += " \xC2\xB7 epoch " + std::to_string(std::max(p.epoch, 0)) + " of " + std::to_string(p.epochs);
    if (p.val_c_index) line += " \xC2\xB7 val C-index " + Fixed(*p.val_c_index, 3);
    const auto words = [](double left) {
        return left < 60.0 ? std::to_string(static_cast<int>(std::ceil(std::max(left, 1.0) / 5.0) * 5.0)) + " s"
                           : std::to_string(static_cast<int>(std::ceil(left / 60.0))) + " min";
    };
    if (!finished.empty()) {
        // The trainings that finished took this long each (early stopping
        // included); the running one has been going since the last ended.
        double spent = 0.0;
        for (const auto& r : finished) spent += r.seconds;
        const double each = spent / static_cast<double>(finished.size());
        const double into = std::max(0.0, elapsed - spent);
        const int remaining = std::max(0, p.runs - static_cast<int>(finished.size()));
        line += " \xC2\xB7 about " + words(std::max(0.0, each * remaining - std::min(into, each))) + " left";
        return line;
    }
    // The first training: from the share of its epochs done, an upper bound
    // when early stopping may end it before its epochs.
    const double done = (p.epochs > 0 ? static_cast<double>(p.epoch) / p.epochs : 0.0) / std::max(1, p.runs);
    if (done > 0.0 && elapsed > 1.0)
        line += std::string(" \xC2\xB7 ") + (p.may_stop_early ? "up to " : "about ") + words(elapsed * (1.0 - done) / done) +
                " left";
    return line;
}

LiveTable BuildLiveTable(const std::vector<CrossValidationRun>& runs, const CrossValidationProgress& p, bool curve) {
    LiveTable t;
    const bool repeats = p.repeats > 1;
    const bool time_to_event = p.kind == CrossValidationTarget::TimeToEvent;
    const bool numbers = p.kind == CrossValidationTarget::Numbers;
    if (repeats) t.headers.push_back("Repeat");
    t.headers.push_back("Fold");
    t.frozen_columns = static_cast<int>(t.headers.size());
    if (curve) t.headers.push_back("training share");
    t.headers.push_back("training rows");
    t.headers.push_back("validation rows");
    if (p.validation_part) t.headers.push_back("held-out rows");
    if (time_to_event) t.headers.push_back("events");
    if (p.validation_part) t.headers.push_back("best epoch");
    if (time_to_event && p.validation_part) t.headers.push_back("val C-index");
    t.headers.push_back(time_to_event ? "C-index" : numbers ? "MAE" : "accuracy");
    for (const auto& r : runs) {
        std::vector<std::string> row;
        if (repeats) row.push_back(std::to_string(r.repeat));
        row.push_back(std::to_string(r.fold));
        if (curve) row.push_back(Fixed(r.share * 100.0, 0) + "%");
        row.push_back(FormatCompiledCount(r.train_rows));
        if (p.validation_part) row.push_back(FormatCompiledCount(r.fit_val_rows));
        row.push_back(FormatCompiledCount(r.val_rows));
        if (time_to_event) row.push_back(FormatCompiledCount(r.val.events));
        if (p.validation_part) row.push_back(std::to_string(r.best_epoch));
        if (time_to_event && p.validation_part) row.push_back(r.best_val_c_index ? Fixed(*r.best_val_c_index, 3) : "-");
        row.push_back(time_to_event ? (r.val.c_index ? Fixed(*r.val.c_index, 3) : "-") : numbers ? Num(r.val.mae) : Percent(r.val.accuracy));
        t.rows.push_back(std::move(row));
    }
    return t;
}

bool ParseShares(const std::string& text, std::vector<double>& shares, std::string& error) {
    shares.clear();
    std::string cleaned = text;
    for (char& ch : cleaned)
        if (ch == ',' || ch == ';') ch = ' ';
    std::istringstream in(cleaned);
    std::string word;
    while (in >> word) {
        const bool percent = !word.empty() && word.back() == '%';
        if (percent) word.pop_back();
        char* end = nullptr;
        double v = std::strtod(word.c_str(), &end);
        if (word.empty() || end == word.c_str() || *end != '\0') {
            error = "'" + word + (percent ? "%" : "") + "' is not a number";
            return false;
        }
        if (percent || v > 1.0) v /= 100.0;
        if (!(v > 0.0 && v <= 1.0)) {
            error = "each share must be above 0 and at most 100%";
            return false;
        }
        shares.push_back(v);
    }
    std::sort(shares.begin(), shares.end());
    shares.erase(std::unique(shares.begin(), shares.end(), [](double x, double y) { return std::abs(x - y) < 1e-9; }), shares.end());
    if (shares.size() < 2) {
        error = "give two shares or more (for example 10%, 25%, 50%, 100%)";
        return false;
    }
    return true;
}

std::string SharesText(const std::vector<double>& shares) {
    std::string out;
    for (const double s : shares) {
        if (!out.empty()) out += ", ";
        char text[24];
        std::snprintf(text, sizeof(text), "%g%%", s * 100.0);
        out += text;
    }
    return out;
}

std::string OutcomeCsv(const CrossValidationOutcome& o) {
    std::ostringstream out;
    out.precision(10);
    const std::vector<OutcomeColumn> columns = OutcomeColumns(o);
    for (size_t c = 0; c < columns.size(); ++c) out << (c ? "," : "") << csv::Field(columns[c].name);
    out << "\n";
    for (size_t row = 0; row < o.runs.size(); ++row) {
        for (size_t c = 0; c < columns.size(); ++c) {
            if (c) out << ",";
            const double value = columns[c].values[row];
            if (!std::isfinite(value)) continue;  // none: an empty cell
            if (columns[c].whole) out << std::llround(value);
            else out << value;
        }
        out << "\n";
    }
    const char* kind = o.kind == CrossValidationTarget::TimeToEvent ? "time_to_event"
                       : o.kind == CrossValidationTarget::Numbers    ? "numbers"
                                                                     : "classes";
    out << "\n# target," << csv::Field(o.target) << "\n# kind," << kind;
    if (o.kind == CrossValidationTarget::TimeToEvent) out << "\n# strata column," << csv::Field(o.strata_column);
    if (o.validation_part) out << "\n# validation share," << o.validation_share;
    out << "\n# rows used," << o.rows << "\n# graph test rows left out," << o.test_rows_left_out << "\n";
    return out.str();
}

GraphTarget GraphTargetOf(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    GraphTarget target;
    // A graph that trains nothing, its Data Split fed through a model step.
    target.fitted = FittedModelStepOf(nodes, links);
    if (target.fitted) target.kind = target.fitted->kind;
    bool split = false;
    for (const auto& node : nodes) {
        switch (node.type) {
            case gui::NodeType::CoxLoss: {
                target.kind = CrossValidationTarget::TimeToEvent;
                const auto strata = node.parameters.find("strata_column");
                target.loss_strata_column = strata == node.parameters.end() ? std::string() : strata->second;
                break;
            }
            case gui::NodeType::MSELoss:
            case gui::NodeType::L1Loss:
            case gui::NodeType::SmoothL1Loss:
            case gui::NodeType::HuberLoss:
                if (target.kind == CrossValidationTarget::Classes) target.kind = CrossValidationTarget::Numbers;
                break;
            case gui::NodeType::DataSplit: {
                // The shares as the split weighs them (they need not add up to 1).
                const auto read = [&node](const char* key, double fallback) {
                    const auto it = node.parameters.find(key);
                    if (it == node.parameters.end() || it->second.empty()) return fallback;
                    char* end = nullptr;
                    const double v = std::strtod(it->second.c_str(), &end);
                    return end && *end == '\0' && std::isfinite(v) && v >= 0.0 ? v : fallback;
                };
                const double train = read("train_ratio", 0.8), val = read("val_ratio", 0.1), test = read("test_ratio", 0.1);
                const double total = train + val + test;
                target.validation_share = train + val > 0.0 ? val / (train + val) : 0.0;
                target.split_test = total > 0.0 ? test / total : 0.0;
                split = true;
                break;
            }
            default:
                break;
        }
    }
    // Without a Data Split, the default shares (80 / 10 / 10).
    if (!split) {
        target.validation_share = 0.1 / 0.9;
        target.split_test = 0.1;
    }
    return target;
}

std::vector<std::string> StrataChoices(const std::vector<std::string>& source, const std::vector<std::string>& prepared,
                                       const std::vector<std::string>& not_strata) {
    std::vector<std::string> choices;
    for (const auto& column : prepared.empty() ? source : prepared)
        if (std::find(not_strata.begin(), not_strata.end(), column) == not_strata.end()) choices.push_back(column);
    return choices;
}

std::string FoldSettingsBlocker(const GraphTarget& target, const CrossValidationSettings& settings) {
    if (target.kind != CrossValidationTarget::TimeToEvent || !target.events || settings.folds < 1 || !settings.train_shares.empty())
        return "";
    return TooFewEventsReason(settings.folds, *target.events / settings.folds);
}

namespace {

// The settings line's words on the shares the folds keep, a time-to-event
// graph's events or the classes: kept; kept by the Data Input's own column
// (the data steps make the model's); or not kept (the steps make it and the
// Data Input names none).
std::string SharesWords(const GraphTarget& target) {
    const bool time_to_event = target.kind == CrossValidationTarget::TimeToEvent;
    const std::string shares = time_to_event ? ", event shares " : ", class shares ";
    if (!target.fitted) return shares + "kept";
    const std::string& column = time_to_event ? target.fitted->event_column : target.fitted->target_column;
    const char* own = time_to_event ? "event column" : "label column";
    // A fitted graph whose rows are not loaded yet: the folds' column is
    // read from them (FittedFoldSharesColumn).
    if (!target.fold_events_column)
        return shares + "kept if the rows hold " + (time_to_event ? "an " : "a ") + own;
    if (*target.fold_events_column == column) return shares + "kept";
    if (target.fold_events_column->empty())
        return shares + "not kept (the data steps make '" + column + "', and the Data Input's rows hold no " + own +
               " of their own)";
    return shares + "kept by the Data Input's '" + *target.fold_events_column + "' (the data steps make '" + column + "')";
}

// What a fitted model's fold is scored by.
const char* FittedScores(CrossValidationTarget kind) {
    return kind == CrossValidationTarget::TimeToEvent ? "C-index"
           : kind == CrossValidationTarget::Numbers   ? "MAE, RMSE and R\xC2\xB2"
                                                      : "accuracy and macro F1";
}

}  // namespace

std::string FittedFoldsSentence(const FittedModelStep& step) {
    if (!step.refusal.empty()) return Capitalised(step.refusal) + ".";
    const FittedModelWords words = step.Words();
    const char* answer = step.kind == CrossValidationTarget::TimeToEvent ? "its risk"
                         : step.kind == CrossValidationTarget::Numbers   ? "its numbers"
                                                                         : "its classes";
    return "Fits the open graph's " + words.fitted + " once per fold on the other folds' rows, and scores the fold " +
           (words.several ? "they" : "it") + " did not see by the " + FittedScores(step.kind) + " of " +
           (step.IsBlend() ? "'" + words.blend + "'" : std::string(answer)) +
           ". Nothing trains; the graph's own test rows stay out.";
}

std::string NodeSettingsLine(const std::string& node_name, const CrossValidationSettings& s, const GraphTarget& target,
                             bool learning_curve) {
    std::string line = "From the graph's node \"" + node_name + "\": " + std::to_string(s.folds) + " folds";
    if (learning_curve) {
        line += ", training rows " + SharesText(s.train_shares);
    } else {
        const bool time_to_event = target.kind == CrossValidationTarget::TimeToEvent;
        if (s.repeats > 1) line += " \xC3\x97 " + std::to_string(s.repeats) + " repeats";
        if (s.stratified && target.kind != CrossValidationTarget::Numbers) line += SharesWords(target);
        // A fitted model has no epochs to pick: no validation part.
        if (!target.fitted && UsesValidationPart(s.validation_part, target.kind))
            line += ", validation part " + Fixed(target.validation_share * 100.0, 0) + "% of the training rows";
        if (time_to_event) {
            const std::string strata = s.strata_column.value_or(target.loss_strata_column);
            line += strata.empty() ? ", no strata" : ", strata " + strata;
        }
    }
    return line + ", seed " + std::to_string(s.seed) + ". Edit them in the node.";
}

namespace {

// "1,275 rows", with its events " (781 events)" for time to event.
std::string RowsAndEvents(int64_t rows, int64_t events, CrossValidationTarget kind) {
    const std::string text = Count(static_cast<double>(rows)) + (rows == 1 ? " row" : " rows");
    if (kind != CrossValidationTarget::TimeToEvent) return text;
    return text + " (" + Count(static_cast<double>(events)) + (events == 1 ? " event)" : " events)");
}

// The scores a fit on all rows gives its test rows: "C-index on the 225 test
// rows (117 events): 0.643", "Accuracy on the 225 test rows: 91.6%, macro F1
// 0.914"; a blend's under its name, "C-index of 'Blend' on the ...".
std::string TestScores(const AllRowsFit& fit) {
    const bool time_to_event = fit.kind == CrossValidationTarget::TimeToEvent;
    const std::string rows = (fit.words.blend.empty() ? std::string() : " of '" + fit.words.blend + "'") + " on the " +
                             Count(static_cast<double>(fit.test_rows)) + (fit.test_rows == 1 ? " test row" : " test rows");
    if (time_to_event)
        return "C-index" + rows + " (" + Count(static_cast<double>(fit.test_events)) +
               (fit.test_events == 1 ? " event): " : " events): ") +
               (fit.test_c_index ? fit.test_c_index_text : std::string("no comparable pairs"));
    if (fit.kind == CrossValidationTarget::Numbers)
        return "MAE" + rows + ": " + Num(fit.test.mae) + ", RMSE " + Num(fit.test.rmse) + ", R\xC2\xB2 " +
               (std::isfinite(fit.test.r2) ? Fixed(fit.test.r2, 3) : std::string("not defined (the test rows hold one value)"));
    return "Accuracy" + rows + ": " + Percent(fit.test.accuracy) + ", macro F1 " + Fixed(fit.test.macro_f1, 3);
}

std::string Epochs(int n) { return std::to_string(n) + (n == 1 ? " epoch" : " epochs"); }

// " (299 rows)" when the separate Test input's rows are known, else "".
std::string TestInputRows(const CrossValidationOutcome& o) {
    if (o.test_input_rows <= 0) return "";
    return " (" + Count(static_cast<double>(o.test_input_rows)) + (o.test_input_rows == 1 ? " row)" : " rows)");
}

// The graph's test rows, as the card's paragraph names them before "stay
// out": its own share left out of the folds, a separate Test input the folds
// never read, or both; "" when it has none.
std::string TestRowsSubject(const CrossValidationOutcome& o) {
    const std::string share = Count(static_cast<double>(o.test_rows_left_out));
    if (o.test_rows_left_out > 0 && o.test_input)
        return "The graph's " + share + " test rows and its separate Test input" + TestInputRows(o);
    if (o.test_rows_left_out > 0) return "The graph's " + share + " test rows";
    if (o.test_input) return "The graph's test rows, its separate Test input" + TestInputRows(o) + ",";
    return "";
}

}  // namespace

AllRowsEpochs AllRowsEpochsOf(const CrossValidationOutcome& outcome) {
    AllRowsEpochs e;
    std::vector<int> best;
    for (const auto& run : outcome.runs)
        if (run.best_epoch > 0) best.push_back(run.best_epoch);
    if (outcome.validation_part && !best.empty()) {
        e.measured = true;
        e.epochs = Median(best);
        e.low = *std::min_element(best.begin(), best.end());
        e.high = *std::max_element(best.begin(), best.end());
        e.runs = static_cast<int>(best.size());
    } else {
        e.epochs = std::max(1, outcome.graph_epochs);
    }
    return e;
}

AllRowsCard BuildAllRowsCard(const CrossValidationOutcome& o) {
    AllRowsCard card;
    card.fitted = o.fitted;
    const bool time_to_event = o.kind == CrossValidationTarget::TimeToEvent;
    // "1,275 rows these folds used (781 events)", as the mockup says it.
    const std::string pool = Count(static_cast<double>(o.rows)) + (o.rows == 1 ? " row" : " rows") +
                             " these folds used" +
                             (time_to_event ? " (" + Count(static_cast<double>(o.events)) +
                                                  (o.events == 1 ? " event)" : " events)")
                                            : std::string());
    const std::string share = Count(static_cast<double>(o.test_rows_left_out));
    const std::string input = "the Test input" + (o.test_input_rows > 0
                                                      ? " (" + Count(static_cast<double>(o.test_input_rows)) + ")"
                                                      : std::string());
    std::string kept_out = "no test rows";
    if (o.test_rows_left_out > 0 && o.test_input) kept_out = "test rows " + share + " and " + input + " kept out";
    else if (o.test_rows_left_out > 0) kept_out = "test rows " + share + " kept out";
    else if (o.test_input) kept_out = "test rows from " + input + " kept out";
    card.rows = Count(static_cast<double>(o.rows)) + " \xC2\xB7 no validation part \xC2\xB7 " + kept_out;
    const std::string subject = TestRowsSubject(o);
    card.rows_key = "Rows";
    card.cancel = "Cancel";
    card.close = "Close";
    card.unavailable = "Not available.";
    if (o.fitted) {
        // Nothing trains: the model is fitted once, through the data steps.
        const FittedModelWords& words = o.words;
        const std::string scores = FittedScores(o.kind);
        const std::string by = words.blend.empty() ? "its " + scores : "the " + scores + " of '" + words.blend + "'";
        card.button = "Fit on all rows...";
        card.button_hint = "Fit the graph's " + words.fitted + " once on the rows these folds used, and score the graph's test "
                           "rows by " + by + ". Nothing is kept.";
        card.title = "Fit on all rows";
        card.paragraph = "Fits the graph's " + words.fitted + " once on the " + pool + ", through the graph's data steps. " +
                         (subject.empty() ? "The graph has no test rows, so there is no " +
                                                std::string(time_to_event                              ? "C-index"
                                                            : o.kind == CrossValidationTarget::Numbers ? "error"
                                                                                                       : "accuracy") +
                                                " to score."
                                          : subject + " stay out of the fit and are scored by " + by + ".");
        card.warning = "Nothing is kept: the trained model in use, the project's prepared data and the " + words.fitted +
                       (words.several ? "' model files" : "'s model file") + " stay as they are.";
        card.action = "Fit";
        card.action_hint = "Run the graph's data steps once with these rows as the training rows";
        card.busy = "Fitting on all rows...";
        return card;
    }
    card.button = "Train on all rows...";
    card.button_hint = "Train the graph once on the rows these folds used, with no validation part, keeping the graph's "
                       "test rows for Test.";
    card.title = "Train on all rows";
    card.paragraph = "Trains the graph once on the " + pool + ", with fresh weights and no validation part. " +
                     (subject.empty() ? std::string("The graph has no test rows among them, so Test can score the "
                                                    "result only on a separate Test input.")
                                      : subject + " stay out, so Test can still score the result.");
    const AllRowsEpochs e = AllRowsEpochsOf(o);
    card.epochs = e.epochs;
    const std::string graph_says = "the graph says " + std::to_string(std::max(1, o.graph_epochs));
    if (e.measured) {
        card.epochs_note = (e.runs == 1 ? std::string("best epoch of the one run (") + std::to_string(e.low) + ")"
                                        : "median best epoch of the " + std::to_string(e.runs) + " runs (" +
                                              std::to_string(e.low) + " .. " + std::to_string(e.high) + ")") +
                           "; " + graph_says;
    } else {
        card.epochs_note = o.validation_part ? "no best epoch was measured; " + graph_says
                                             : std::string("no best epoch was measured (validation part off)");
    }
    card.settings = "from the graph (batch " + std::to_string(o.batch_size) + ", " + o.optimizer + ", selected device)";
    card.warning = "It runs as Train does: the model it makes replaces the trained model in use, and the Training "
                   "Dashboard shows the run.";
    card.action = "Train";
    card.action_hint = "Train the graph with these epochs through Train";
    card.epochs_key = "Epochs";
    card.settings_key = "Batch, optimiser, device";
    card.epochs_hint = "Epochs of the one training on all rows; it starts at the median best epoch of the folds, or the "
                       "graph's epochs without a validation part";
    card.busy = "Starting the training...";
    card.open_dashboard = "Open Training Dashboard";
    return card;
}

std::string AllRowsStartedLine(const CrossValidationOutcome& o, int64_t train_rows, int64_t test_rows, int epochs) {
    std::string line = "Training on all rows started: " + Count(static_cast<double>(train_rows)) +
                       (train_rows == 1 ? " row, " : " rows, ") + Epochs(epochs) + ". Watch it in the Training Dashboard";
    if (test_rows > 0)
        line += "; Test scores it on the " + Count(static_cast<double>(test_rows)) +
                (test_rows == 1 ? " test row when it ends" : " test rows when it ends");
    else if (o.test_input)
        line += "; Test scores it on the separate Test input when it ends";
    return line + ".";
}

AllRowsFitLine AllRowsFittedLine(const AllRowsFit& fit) {
    AllRowsFitLine out;
    if (fit.cancelled) {
        out.text = "Fit on all rows cancelled.";
        return out;
    }
    if (!fit.ok) {
        out.failed = true;
        out.text = "Could not fit on all rows: " + fit.error;
        return out;
    }
    out.text = "Fitted on all rows: " + RowsAndEvents(fit.rows, fit.events, fit.kind) + ". ";
    out.text += fit.test_rows == 0 ? std::string("The graph has no test rows to score.") : TestScores(fit) + ".";
    if (!fit.note.empty()) out.text += " " + Capitalised(fit.note) + ".";
    return out;
}

bool GraphChangedSinceRun(const std::string& now, const std::string& run, const std::string& run_with_node) {
    if (run.empty() || now == run) return false;
    return run_with_node.empty() || now != run_with_node;
}

std::string AllRowsBlocker(const CrossValidationOutcome& outcome, bool graph_changed, const std::string& launch_blocker,
                           bool fitting) {
    if (outcome.time_series) return Capitalised(kAllRowsTimeSeriesRefusal);
    if (graph_changed) return "The graph changed since this run: run again first";
    if (!launch_blocker.empty()) return launch_blocker;
    if (fitting) return "It is fitting";
    return "";
}

}  // namespace cyxwiz::folds_view
