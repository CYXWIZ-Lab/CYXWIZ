#include "training_dashboard_presentation.h"

#include "execution_policy.h"

#include <cctype>

#include "rl_device_presentation.h"
#include "run_limit.h"
#include "training_progress_estimate.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

namespace cyxwiz::training_dashboard {

namespace {

constexpr double kLargeGap = 0.25;  // validation loss this far above training: overfitting shows

std::string Format(const char* format, double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), format, value);
    return buffer;
}

std::string EpochText(double epoch) {
    if (std::abs(epoch - std::round(epoch)) < 1e-6) return std::to_string(static_cast<int>(std::lround(epoch)));
    return Format("%.2f", epoch);
}

// The value of `s` at epoch `x`, if it has one there.
std::optional<double> At(const Series& s, double x) {
    for (size_t i = s.Size(); i-- > 0;)
        if (std::abs(s.x[i] - x) < 1e-6) return s.y[i];
    return std::nullopt;
}

size_t BestIndex(const Series& s, bool lower_is_better) {
    size_t best = 0;
    for (size_t i = 1; i < s.Size(); ++i)
        if (lower_is_better ? s.y[i] < s.y[best] : s.y[i] > s.y[best]) best = i;
    return best;
}

// The change of an epoch series since the epoch before; `amount` writes it.
template <typename Amount>
void Change(const Series& s, bool lower_is_better, Amount&& amount, Card& card) {
    const size_t n = s.Size();
    if (n < 2) {
        card.change = "the first epoch";
        card.change_tone = Tone::Faint;
        return;
    }
    const double delta = s.y[n - 1] - s.y[n - 2];
    const std::string since = " since epoch " + EpochText(s.x[n - 2]);
    if (amount(std::abs(delta)) == amount(0.0)) {
        card.change = "no change" + since;
        card.change_tone = Tone::Plain;
        return;
    }
    card.change = amount(std::abs(delta)) + since;
    card.direction = delta < 0.0 ? -1 : 1;
    card.change_tone = (lower_is_better ? delta < 0.0 : delta > 0.0) ? Tone::Good : Tone::Bad;
}

std::string LossAmount(double delta) { return Format("%.4f", delta); }
std::string AccuracyAmount(double delta) { return Format("%.2f points", delta); }

// The epochs that had something to measure.
Series Measured(const Series& s) {
    Series out;
    for (size_t i = 0; i < s.Size(); ++i) {
        if (!std::isfinite(s.y[i])) continue;
        out.x.push_back(s.x[i]);
        out.y.push_back(s.y[i]);
    }
    return out;
}

std::string Best(const Series& s, bool lower_is_better, const char* format) {
    const size_t best = BestIndex(s, lower_is_better);
    return "best " + Format(format, s.y[best]) + " at epoch " + EpochText(s.x[best]);
}

// The scale's or bias's card: the last epoch's value, or the best epoch's once
// the run ended with that model.
void LearnedCard(std::vector<Card>& cards, const LearnedNumber& number, const RunFacts& facts, int colour) {
    const std::vector<float>& values = number.history;  // [0]: before the first epoch
    size_t last = values.size();
    while (last > 0 && !std::isfinite(values[last - 1])) --last;
    if (last < 2) return;  // no epoch yet
    --last;
    const auto text = [&number](double value) { return LearnedText(number, value); };
    const size_t best = facts.restored_epoch > 0 ? static_cast<size_t>(facts.restored_epoch) : values.size();
    const bool at_best = !facts.training && best < values.size() && std::isfinite(values[best]);
    Card card;
    card.id = "##kpi_learned_" + number.key;
    card.label = number.name;
    card.colour = colour;
    card.tooltip = number.about + "\nAfter epoch " + std::to_string(last) + ": " + text(values[last]);
    if (at_best) {
        card.value = text(values[best]);
        card.change = "at the best epoch";
        card.tooltip += "\nAt the best epoch, " + std::to_string(best) + ": " + text(values[best]);
    } else {
        card.value = text(values[last]);
        card.change = "after epoch " + std::to_string(last);
    }
    if (std::isfinite(values.front())) card.line2 = "started at " + LearnedStartText(values.front());
    cards.push_back(std::move(card));
}

// A training card (loss or accuracy): the finished epoch's value; while the
// next epoch runs, the latest batches as a second figure.
void TrainingCard(std::vector<Card>& cards, const RunFacts& facts, const Series& epochs,
                  const std::optional<Point>& latest, const char* id, const char* name, int series,
                  bool lower_is_better, bool percent) {
    const char* format = percent ? "%.2f%%" : "%.4f";
    Card card;
    card.id = id;
    card.series = series;
    if (!epochs.Empty()) {
        const double epoch = epochs.x[epochs.Size() - 1];
        const double value = epochs.y[epochs.Size() - 1];
        card.label = std::string(name) + " \xC2\xB7 epoch " + EpochText(epoch);
        card.value = Format(format, value);
        card.tooltip = std::string("Training ") + (percent ? "accuracy" : "loss") + " over epoch " + EpochText(epoch) +
                       ": " + Format(percent ? "%.4f%%" : "%.6f", value);
        Change(epochs, lower_is_better, percent ? AccuracyAmount : LossAmount, card);
        card.line2 = Best(epochs, lower_is_better, format);
        if (facts.training && latest && latest->x > epoch + 1e-9)
            card.line3 = "latest batches " + Format(format, latest->y);
    } else if (latest) {
        const std::string epoch = std::to_string(static_cast<int>(std::ceil(latest->x - 1e-9)));
        card.label = std::string(name) + " \xC2\xB7 " + (facts.training ? "epoch " + epoch + ", latest batches"
                                                                        : "stopped in epoch " + epoch);
        card.value = Format(format, latest->y);
        card.tooltip = "The mean of the latest batches; the card shows the whole epoch's value once an epoch ends.";
        card.change = facts.training ? "the first epoch is running" : "no epoch finished";
        card.change_tone = Tone::Faint;
    } else {
        return;
    }
    cards.push_back(std::move(card));
}

std::string Plural(int n, const char* one, const char* many) { return std::to_string(n) + " " + (n == 1 ? one : many); }

// Words for the gap between validation and training loss at one epoch.
std::string GapWords(double gap, Tone& tone) {
    if (gap >= 0.0) {
        tone = gap > kLargeGap ? Tone::Bad : Tone::Good;
        return Format("%.4f", gap) + " above the training loss" + (gap > kLargeGap ? ": a large gap" : ": a small gap");
    }
    tone = Tone::Good;
    return Format("%.4f", -gap) + " below the training loss";
}

double Slope(const Series& s, size_t window) {
    const size_t n = s.Size();
    if (n < 2) return 0.0;
    const size_t start = n > window ? n - window : 0;
    const double dx = s.x[n - 1] - s.x[start];
    return dx > 0.0 ? (s.y[n - 1] - s.y[start]) / dx : 0.0;
}

double Roughness(const Series& s, size_t window) {
    const size_t n = s.Size();
    if (n < 3) return 0.0;
    const size_t start = n > window ? n - window : 1;
    double total = 0.0;
    for (size_t i = start; i < n; ++i) total += std::abs(s.y[i] - s.y[i - 1]);
    return total / static_cast<double>(n - start);
}

// A loss with three significant digits (2.21, 0.222, 0.00123).
std::string Loss3(double value) { return Format(std::abs(value) >= 1.0 ? "%.2f" : "%.3g", value); }

// "fell every epoch (2.21 to 0.222)", "falling (...)", "flat", "rising".
std::string Trend(const Series& epochs, bool training, bool lower_is_better) {
    const size_t n = epochs.Size();
    if (n == 0) return {};
    const auto value = [&](double v) { return lower_is_better ? Loss3(v) : Format("%.2f%%", v); };
    if (n == 1) return "epoch " + EpochText(epochs.x[0]) + ": " + value(epochs.y[0]);
    bool every = true;
    for (size_t i = 1; i < n; ++i)
        every = every && (lower_is_better ? epochs.y[i] < epochs.y[i - 1] : epochs.y[i] > epochs.y[i - 1]);
    const std::string range = " (" + value(epochs.y[0]) + " to " + value(epochs.y[n - 1]) + ")";
    if (every) return std::string(lower_is_better ? (training ? "falling every epoch" : "fell every epoch")
                                                  : (training ? "rising every epoch" : "rose every epoch")) + range;
    const double slope = Slope(epochs, 5);
    const double threshold = lower_is_better ? 0.002 : 0.05;
    // "Lately" is the last epochs; the two values are the whole run's.
    const std::string run_range = " (" + value(epochs.y[0]) + " to " + value(epochs.y[n - 1]) + " over the run)";
    if (std::abs(slope) < threshold) return "flat lately" + run_range;
    const bool improving = lower_is_better ? slope < 0.0 : slope > 0.0;
    return std::string(improving ? "improving lately" : "getting worse lately") + run_range;
}

}  // namespace

std::string Thousands(double value) {
    const long long n = std::llround(std::max(0.0, value));
    std::string digits = std::to_string(n);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return digits;
}

std::string PerEpoch(double seconds) {
    if (seconds < 1.0) return Format("%.2fs", seconds);
    if (seconds < 10.0) return Format("%.1fs", seconds);
    return FormatTrainingDuration(seconds);
}

std::string MeasureCurveName(const RunMeasure& measure, bool validation) {
    if (validation && !measure.val_curve.empty()) return measure.val_curve;
    if (!measure.chart_title.empty()) return validation ? "Validation" : "Train";
    return (validation ? "Val " : "Train ") + measure.name;
}

int LossColour(size_t index) {
    static constexpr int kColours[] = {1, 3, 2, 5, 0};
    return kColours[index % 5];
}

std::string LossScopeWords(LossScope scope) {
    switch (scope) {
        case LossScope::RealFrames: return "over real frames only";
        case LossScope::RealTokens: return "over real tokens only";
        case LossScope::OwnSamples: return "over each clip's own samples";
        case LossScope::EveryRow: break;
    }
    return "over every row";
}

std::string LossFormula(const std::vector<LossFacts>& losses) {
    std::string formula;
    for (const LossFacts& loss : losses)
        formula += (formula.empty() ? "" : " + ") + Format("%g", loss.weight) + " \xC3\x97 " + loss.label;
    return formula;
}

std::vector<LossLine> LossLines(const std::vector<std::string>& labels) {
    if (labels.size() < 2)
        return {{-1, false, "Training Loss", "Train loss", "TrainLoss", kTotalLossColour, false, false},
                {-1, true, "Validation Loss", "Val loss", "ValLoss", 1, false, true}};
    std::vector<LossLine> lines = {{-1, false, "Total, training", "Total train", "TrainLoss", kTotalLossColour, false, false},
                                   {-1, true, "Total, validation", "Total val", "ValLoss", kTotalLossColour, true, true}};
    std::set<std::string> words;
    for (size_t i = 0; i < labels.size(); ++i) {
        const int loss = static_cast<int>(i);
        // Two labels may give one word ("Head 1", "head-1"): the CSV's
        // columns stay apart.
        std::string word = FileSafe(labels[i]);
        for (int n = 2; !words.insert(word).second; ++n) word = FileSafe(labels[i]) + "_" + std::to_string(n);
        lines.push_back({loss, false, labels[i] + ", training", labels[i] + " train", word + "_train_loss",
                         LossColour(i), false, false});
        lines.push_back({loss, true, labels[i] + ", validation", labels[i] + " val", word + "_val_loss",
                         LossColour(i), true, true});
    }
    return lines;
}

std::vector<std::string> LossChips(const std::vector<std::string>& labels) {
    if (labels.size() < 2) return {};
    std::vector<std::string> chips = {"Total"};
    chips.insert(chips.end(), labels.begin(), labels.end());
    return chips;
}

std::string LossChartSubtitle(bool several, bool log_axis) {
    const std::string subtitle = several ? "training and validation, each loss and the total" : "training and validation";
    return log_axis ? subtitle + ", log axis" : subtitle;
}

std::string FileSafe(const std::string& label) {
    std::string out;
    for (const char ch : label) {
        const bool word = std::isalnum(static_cast<unsigned char>(ch)) != 0;
        if (word) out += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        else if (!out.empty() && out.back() != '_') out += '_';
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "loss" : out;
}

Series LearnedCurve(const LearnedNumber& number) {
    Series all;
    for (size_t i = 0; i < number.history.size(); ++i) {
        all.x.push_back(static_cast<double>(i));
        all.y.push_back(number.history[i]);
    }
    return Measured(all);
}

MeasureTableView BuildMeasureTable(const RunFacts& facts, bool last_epoch) {
    MeasureTableView view;
    if (!facts.measure || !facts.measure->what) return view;
    const RunFacts::Measure& m = *facts.measure;
    std::vector<std::shared_ptr<const RunMeasureTable>> tables;
    if (m.best_table && m.best_epoch > 0) {
        tables.push_back(m.best_table);
        view.epochs.push_back("Best epoch, " + std::to_string(m.best_epoch));
    }
    if (m.latest_val.table && !m.val.Empty()) {
        tables.push_back(m.latest_val.table);
        view.epochs.push_back("Last epoch, " + EpochText(m.val.x[m.val.Size() - 1]));
    }
    if (tables.empty()) return view;
    view.epoch = last_epoch ? static_cast<int>(tables.size()) - 1 : 0;
    view.table = tables[static_cast<size_t>(view.epoch)];
    view.title = view.table->title + " of the Validation rows";
    view.about = view.table->about + (m.what->judges_run ? ": it picks the best epoch." : ".");
    return view;
}

MeasureMarks BuildMeasureMarks(const RunFacts::Measure& m) {
    MeasureMarks marks;
    if (!m.what) return marks;
    // Until a resumed run validates again, only the best epoch's table is known.
    std::optional<double> chance;
    if (const RunMeasureFigure* latest = m.latest_val.Figure("chance")) chance = latest->value;
    else if (m.best_table) chance = m.best_table->chance_value;
    if (chance) {
        marks.chance = *chance * m.what->scale;
        marks.chance_text = "chance " + MeasureText(*m.what, *chance);
    }
    if (m.best_epoch > 0 && m.best && std::isfinite(*m.best)) {
        marks.best = Point{static_cast<double>(m.best_epoch), *m.best * m.what->scale};
        marks.best_text = "best, epoch " + std::to_string(m.best_epoch) + ": " + MeasureText(*m.what, *m.best);
    }
    return marks;
}

Series ScaleCurve(const RunFacts::Measure& measure) {
    for (const LearnedNumber& number : measure.learned)
        if (number.key == "scale") return LearnedCurve(number);
    return {};
}

EmptyWords EmptyWordsOf(bool run_under_way) {
    if (run_under_way)
        return {"No figures yet", "They appear with the first batches",
                "Recordings and images are prepared before that, the first time only. The Console's log counts them."};
    return {"No training data yet", "Press Train on the canvas to see real-time metrics",
            "Loss and accuracy charts will appear here"};
}

std::vector<Card> BuildCards(const RunFacts& facts) {
    std::vector<Card> cards;
    const bool several = facts.losses.size() > 1;
    TrainingCard(cards, facts, facts.train_loss_epochs, facts.latest_loss_point, "##kpi_loss",
                 several ? "Total loss" : "Loss", 0, true, false);
    // Several losses (TOFIX251 251.15): the total names its sum, its best
    // goes to the hover; then a card per loss, its own value.
    if (several && !cards.empty() && cards.back().id == "##kpi_loss") {
        Card& total = cards.back();
        if (!total.line2.empty()) total.tooltip += "\n" + total.line2;
        total.line2 = LossFormula(facts.losses);
        total.line2_tone = Tone::Faint;
    }
    for (size_t i = 0; several && i < facts.losses.size(); ++i) {
        const LossFacts& loss = facts.losses[i];
        const size_t before = cards.size();
        TrainingCard(cards, facts, loss.train_epochs, loss.latest_point, "##kpi_loss_part", loss.label.c_str(), -1,
                     true, false);
        if (cards.size() == before) continue;
        Card& card = cards.back();
        card.id = "##kpi_loss_part_" + std::to_string(i);
        card.colour = LossColour(i);
        card.tooltip = loss.label + ": its own loss, " + LossScopeWords(loss.scope) + "; it counts " +
                       Format("%g", loss.weight) + " \xC3\x97 in the total.\n" + card.tooltip;
        if (!loss.val.Empty())
            card.tooltip += "\nValidation after epoch " + EpochText(loss.val.x[loss.val.Size() - 1]) + ": " +
                            Format("%.6f", loss.val.y[loss.val.Size() - 1]);
        card.line2 = LossScopeWords(loss.scope);
        card.line2_tone = Tone::Faint;
    }
    // A run that shows its own measure has no accuracy (its cards are below).
    if (!facts.MeasuredOnly())
        TrainingCard(cards, facts, facts.train_accuracy_epochs, facts.latest_accuracy_point, "##kpi_acc", "Accuracy", 2,
                     false, true);

    if (!facts.val_loss.Empty()) {
        const Series& v = facts.val_loss;
        Card card;
        card.id = "##kpi_val_loss";
        card.label = several ? "Total validation loss" : "Validation loss";
        card.series = 1;
        const double epoch = v.x[v.Size() - 1];
        card.value = Format("%.4f", v.y[v.Size() - 1]);
        card.tooltip = "Validation loss after epoch " + EpochText(epoch) + ": " + Format("%.6f", v.y[v.Size() - 1]) +
                       "\n" + Best(v, true, "%.4f");
        Change(v, true, LossAmount, card);
        // The gap at the same epoch (the card compared with the last batch window).
        if (facts.measure && facts.measure->what && facts.measure->what->judges_run) {
            // The best epoch is chosen by the measure: the loss's lowest is a fact beside it.
            const size_t best = BestIndex(v, true);
            card.line2 = "lowest " + Format("%.4f", v.y[best]) + " at epoch " + EpochText(v.x[best]);
        } else if (const auto train = At(facts.train_loss_epochs, epoch)) {
            card.line2 = GapWords(v.y[v.Size() - 1] - *train, card.line2_tone);
        } else {
            card.line2 = Best(v, true, "%.4f");
        }
        cards.push_back(std::move(card));
    }
    // The run's own measure (run_measure.h): its validation and training
    // cards, with the best epoch when it judges the run.
    if (facts.measure && facts.measure->what) {
        const RunFacts::Measure& m = *facts.measure;
        const RunMeasure& what = *m.what;
        const auto amount = [&what](double delta) { return MeasureChangeText(what, delta); };
        const auto value_text = [&what](double latest) {
            return std::isfinite(latest) ? MeasureText(what, latest) : what.none_card;
        };
        if (!m.val.Empty()) {
            const Series& v = m.val;
            Card card;
            card.id = "##kpi_val_" + what.key;
            card.label = "Validation " + MeasureMidName(what) +
                         (m.latest_val.qualifier.empty() ? std::string() : " (" + m.latest_val.qualifier + ")");
            card.series = 3;
            const double latest = v.y[v.Size() - 1];
            card.value = value_text(latest);
            card.tooltip = what.val_what + " after epoch " + EpochText(v.x[v.Size() - 1]) + ": " + what.val_about +
                           (m.latest_val.text.empty() ? std::string() : "\n" + m.latest_val.text);
            if (what.judges_run)
                card.tooltip += std::string("\nThe best checkpoint is the epoch with the ") +
                                (what.higher_is_better ? "highest" : "lowest") + " validation " + MeasureMidName(what) + ".";
            if (std::isfinite(latest)) Change(Measured(v), !what.higher_is_better, amount, card);
            if (m.best_epoch > 0) {
                card.line2 = "best, epoch " + std::to_string(m.best_epoch);
                if (m.best) card.line2 = MeasureText(what, *m.best) + " " + card.line2;
                card.line2_tone = Tone::Good;
            }
            cards.push_back(std::move(card));
        }
        // A measure of the validation part alone has no training values.
        if (!Measured(m.train).Empty()) {
            const Series& t = m.train;
            Card card;
            card.id = "##kpi_train_" + what.key;
            card.label = "Train " + MeasureMidName(what);
            card.series = 2;
            const double latest = t.y[t.Size() - 1];
            card.value = value_text(latest);
            card.tooltip = what.train_what + " in epoch " + EpochText(t.x[t.Size() - 1]) + ", " + what.train_about;
            if (std::isfinite(latest)) Change(Measured(t), !what.higher_is_better, amount, card);
            cards.push_back(std::move(card));
        }
        for (const LearnedNumber& number : m.learned)
            LearnedCard(cards, number, facts, number.key == "scale" ? kScaleColour : kBiasColour);
        // A Cox Loss batch without an event teaches nothing (TOFIX269 269.1).
        const size_t batches = m.latest_train.Count("batches");
        if (what.key == kCIndexKey && batches > 0) {
            const size_t without_event = m.latest_train.Count("batches_without_event");
            Card card;
            card.id = "##kpi_no_event";
            card.label = "Batches with no event";
            card.value = std::to_string(without_event) + " of " + std::to_string(batches);
            card.tooltip = "Risk sets are the batch: each row is compared only with rows in its own batch. A batch "
                           "with no event adds nothing to the loss. Use large batches (the whole training set for a "
                           "few thousand rows).";
            card.line2 = "per epoch";
            card.line2_tone = without_event > 0 ? Tone::Bad : Tone::Faint;
            cards.push_back(std::move(card));
        }
    }
    if (!facts.val_accuracy.Empty()) {
        const Series& v = facts.val_accuracy;
        Card card;
        card.id = "##kpi_val_acc";
        card.label = "Validation accuracy";
        card.series = 3;
        card.value = Format("%.2f%%", v.y[v.Size() - 1]);
        card.tooltip = "Validation accuracy after epoch " + EpochText(v.x[v.Size() - 1]) + ": " +
                       Format("%.4f%%", v.y[v.Size() - 1]);
        Change(v, false, AccuracyAmount, card);
        card.line2 = Best(v, false, "%.2f%%");
        cards.push_back(std::move(card));
    }

    if (facts.training && (facts.total_batches > 0 || facts.avg_epoch_seconds > 0.0)) {
        Card card;
        card.id = "##kpi_time";
        card.label = "Time left";
        card.value = facts.remaining_seconds ? FormatTrainingDuration(*facts.remaining_seconds) : "Estimating...";
        card.tooltip = "The batches left in every epoch at the recent speed (the last 2 minutes), plus " +
                       (facts.epoch_end_seconds ? "about " + FormatTrainingDuration(*facts.epoch_end_seconds)
                                                : std::string("the time")) +
                       " at each epoch's end (validation, previews, checkpoint" +
                       (facts.epoch_end_seconds ? "" : "; measured after the first epoch") +
                       "). It follows the speed as it changes.";
        if (facts.batches_per_second > 0.0) card.tooltip += "\n" + Format("%.2f batches per second", facts.batches_per_second);
        const int epochs_left = std::max(0, facts.total_epochs - facts.current_epoch);
        const int batches_left = facts.total_batches > 0 ? std::max(0, facts.total_batches - facts.current_batch) : 0;
        if (facts.total_epochs > 0) {
            if (epochs_left > 0 && batches_left > 0)
                card.line2 = Plural(epochs_left, "epoch", "epochs") + " and " + Plural(batches_left, "batch", "batches") + " to go";
            else if (epochs_left > 0)
                card.line2 = Plural(epochs_left, "epoch", "epochs") + " to go";
            else
                card.line2 = Plural(batches_left, "batch", "batches") + " to go";
        }
        if (facts.samples_per_second > 0.0) {
            card.line3 = Thousands(facts.samples_per_second) + " samples/s";
        } else if (facts.batches_per_second > 0.0) {
            card.line3 = Format("%.2f batches/s", facts.batches_per_second);
        } else {
            card.line3 = "measuring the speed";
            card.line3_tone = Tone::Faint;
        }
        cards.push_back(std::move(card));
    } else if (!facts.training && facts.total_seconds > 0.0) {
        Card card;
        card.id = "##kpi_time";
        card.label = "Total time";
        card.value = FormatTrainingDuration(facts.total_seconds);
        if (facts.total_epochs > 0) {
            card.line2 = std::to_string(facts.last_executed_epoch) + " of " + Plural(facts.total_epochs, "epoch", "epochs");
            if (facts.avg_epoch_seconds > 0.0) card.line2 += ", " + PerEpoch(facts.avg_epoch_seconds) + " each";
        } else {
            card.line2 = "the run has finished";
        }
        card.line2_tone = Tone::Faint;
        cards.push_back(std::move(card));
    }
    return cards;
}

Insights BuildInsights(const RunFacts& facts) {
    Insights out;
    const Series& train = facts.train_loss_epochs;
    const Series& val = facts.val_loss;
    if (!train.Empty()) out.rows.push_back({"Training loss", Trend(train, facts.training, true), Tone::Plain});

    // What picks the run's best epoch: the measure that judges it, else the
    // validation loss. `watched` is that series, turned so that lower is better.
    const RunMeasure* judge = facts.measure && facts.measure->what && facts.measure->what->judges_run
                                  ? facts.measure->what.get() : nullptr;
    const Series judged = judge ? Measured(facts.measure->val) : Series{};
    if (judged.Empty()) judge = nullptr;  // nothing measured yet
    Series watched = judge ? judged : val;
    if (judge && judge->higher_is_better)
        for (double& y : watched.y) y = -y;

    double gap = 0.0;
    bool has_gap = false;
    if (!val.Empty()) {
        std::string text = Trend(val, facts.training, true);
        if (const auto t = At(train, val.x[val.Size() - 1])) {
            gap = val.y[val.Size() - 1] - *t;
            has_gap = !judge;
            Tone tone = Tone::Plain;
            text += "; " + GapWords(gap, tone);
        }
        out.rows.push_back({"Validation loss", text, has_gap && gap > kLargeGap ? Tone::Bad : Tone::Plain});
    }
    if (judge) {
        const size_t best = BestIndex(watched, true);
        out.rows.push_back({"Validation " + MeasureMidName(*judge),
                            "epoch " + EpochText(judged.x.back()) + ": " + MeasureText(*judge, judged.y.back()),
                            Tone::Plain});
        out.rows.push_back({"Best validation",
                            "epoch " + EpochText(judged.x[best]) + ": " + MeasureText(*judge, judged.y[best]),
                            Tone::Plain});
    } else if (!val.Empty()) {
        const size_t best = BestIndex(val, true);
        std::string best_text = "epoch " + EpochText(val.x[best]) + ": loss " + Format("%.4f", val.y[best]);
        if (const auto acc = At(facts.val_accuracy, val.x[best])) best_text += ", accuracy " + Format("%.2f%%", *acc);
        out.rows.push_back({"Best validation", best_text, Tone::Plain});
    }

    // It got worse twice in a row after its best epoch.
    const std::string watched_name = "validation " + (judge ? MeasureMidName(*judge) : std::string("loss"));
    const bool falls = judge && judge->higher_is_better;  // worse is lower
    double worse_since = -1.0;
    if (watched.Size() >= 3) {
        int streak = 0;
        for (size_t i = BestIndex(watched, true) + 1; i < watched.Size(); ++i) {
            streak = watched.y[i] > watched.y[i - 1] ? streak + 1 : 0;
            if (streak >= 2) {
                worse_since = watched.x[i - 1];
                break;
            }
        }
    }
    if (worse_since >= 0.0)
        out.rows.push_back({falls ? "Falling" : "Rising",
                            watched_name + (falls ? " has fallen since epoch " : " has risen since epoch ") +
                                EpochText(worse_since),
                            Tone::Bad});

    const bool has_validation = !watched.Empty() || !facts.val_accuracy.Empty();
    const bool val_worse = Slope(watched, 5) > 0.0 || (!judge && Slope(facts.val_accuracy, 5) < 0.0);
    const bool val_improving_last =
        watched.Size() >= 2 && watched.y[watched.Size() - 1] < watched.y[watched.Size() - 2];
    const bool train_improving_last =
        train.Size() >= 2 && train.y[train.Size() - 1] < train.y[train.Size() - 2];
    std::string short_word, sentence;
    if (has_validation && worse_since >= 0.0 && Roughness(watched, 5) > 0.02) {
        short_word = "consider stopping early";
        sentence = "consider stopping early: " + watched_name + (falls ? " keeps falling" : " keeps rising");
        out.suggestion_tone = Tone::Bad;
    } else if (has_validation && ((has_gap && gap > kLargeGap) || val_worse || worse_since >= 0.0)) {
        short_word = "look at validation";
        sentence = "look at the validation curve: it is not following training";
        out.suggestion_tone = Tone::Bad;
    } else if (facts.training) {
        short_word = "keep going";
        sentence = val_improving_last && train_improving_last ? "keep going: both are still improving" : "keep going";
    } else if (val_improving_last) {
        short_word = "train longer";
        sentence = "train longer: validation was still improving at the last epoch";
    } else {
        short_word = "keep this model";
        sentence = has_validation ? "keep this model: validation stopped improving" : "keep this model";
    }
    out.suggestion = "Suggested: " + short_word;
    if (!out.rows.empty()) out.rows.push_back({"Suggested", sentence, out.suggestion_tone});
    return out;
}

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

RunState StateOf(const RunFacts& run, const HeaderFacts& h) {
    if (run.training && !h.waiting_for_gpu.empty()) return RunState::WaitingForGpu;
    if (run.training) return h.paused ? RunState::Paused : RunState::Training;
    if (h.preparation_failed) return RunState::PreparationFailed;
    if (h.preparing) return RunState::Preparing;
    // A checkpoint loaded for testing after a run replaces that run's model.
    if (h.checkpoint_loaded) return RunState::ModelLoaded;
    if (run.total_seconds > 0.0) {
        if (h.terminal_status == "early_stopped") return RunState::EarlyStopped;
        if (h.terminal_status == "cancelled" || h.terminal_status == "stopped") return RunState::Stopped;
        if (h.terminal_status == "failed") return RunState::Failed;
        return RunState::Completed;
    }
    return RunState::Idle;
}

const char* PillWord(RunState state) {
    switch (state) {
    case RunState::WaitingForGpu: return "Waiting for the GPU";
    case RunState::Training: return "Training";
    case RunState::Paused: return "Paused";
    case RunState::PreparationFailed: return "Preparation failed";
    case RunState::Preparing: return "Preparing";
    case RunState::EarlyStopped: return "Early stopped";
    case RunState::Stopped: return "Stopped";
    case RunState::Failed: return "Failed";
    case RunState::Completed: return "Completed";
    case RunState::ModelLoaded: return "Model loaded";
    case RunState::Idle: break;
    }
    return "Idle";
}

bool Running(RunState s) { return s == RunState::Training || s == RunState::Paused || s == RunState::WaitingForGpu; }
bool Ended(RunState s) {
    return s == RunState::EarlyStopped || s == RunState::Stopped || s == RunState::Failed || s == RunState::Completed;
}

// A stop code has no spaces ("completed_all_epochs"); a failure's reason is a sentence.
bool IsCode(const std::string& text) { return !text.empty() && text.find(' ') == std::string::npos; }

// "validation_loss_plateau_patience_3" (`judged` "loss", or the key of the
// run's measure) -> 3; 0 when it is not that code.
int PlateauPatience(const std::string& reason, const std::string& judged) {
    const std::string prefix = "validation_" + judged + "_plateau_patience_";
    if (reason.rfind(prefix, 0) != 0) return 0;
    return std::atoi(reason.c_str() + prefix.size());
}

std::string Outcome(RunState state, const HeaderFacts& h, Tone& tone) {
    switch (state) {
    case RunState::Completed:
        tone = Tone::Good;
        if (const std::string limit = RunLimitWords(h.terminal_reason); !limit.empty()) return "Finished: " + limit + ".";
        return "Finished: every epoch ran.";
    case RunState::EarlyStopped: {
        tone = Tone::Bad;
        if (const int patience = PlateauPatience(h.terminal_reason, "loss"))
            return "Stopped early: the validation loss did not improve for " + Plural(patience, "epoch.", "epochs.");
        if (const int patience = h.measure ? PlateauPatience(h.terminal_reason, h.measure->key) : 0)
            return "Stopped early: the validation " + MeasureMidName(*h.measure) + " did not improve for " +
                   Plural(patience, "epoch.", "epochs.");
        if (h.terminal_reason == "plugin_requested_early_stop") return "Stopped early: a plugin asked the run to stop.";
        return "Stopped early.";
    }
    case RunState::Stopped:
        tone = Tone::Bad;
        return h.terminal_reason == "user_cancelled" ? "Stopped: you stopped the run before its last epoch."
                                                     : "Stopped before the last epoch.";
    case RunState::Failed:
        tone = Tone::Error;
        if (!h.missing_columns.empty()) {
            // NaN read from a file on disk is found only as its rows are read.
            const bool found_while_reading = std::any_of(h.missing_columns.begin(), h.missing_columns.end(),
                                                         [](const MissingColumn& c) { return c.at_least; });
            return found_while_reading ? "Failed: the data has missing values the check before training could not "
                                         "see (NaN in a file on disk)."
                                       : "Failed: the data has missing values (empty cells or NaN), which training "
                                         "does not use.";
        }
        // A resume the plan check refused (Train > Resume a run): its reason.
        if (const std::string prefix = "resume_failed: "; h.terminal_reason.rfind(prefix, 0) == 0) {
            std::string why = h.terminal_reason.substr(prefix.size());
            if (!why.empty() && why.back() != '.') why += '.';
            return "Not resumed: " + why;
        }
        return h.terminal_reason.empty() ? "Failed." : "Failed: " + h.terminal_reason;
    case RunState::PreparationFailed:
        tone = Tone::Error;
        return h.preparation_error.empty() ? "Training preparation failed." : h.preparation_error;
    default:
        return {};
    }
}

std::string Place(const Route& r) {
    if (r.effective_backend == "arrayfire_cpu") return "the CPU (ArrayFire CPU)";
    const std::string word = rl_device::BackendWord(r.effective_backend);
    return r.device_name.empty() ? word : word + " (" + r.device_name + ")";
}

std::string Rows(const HeaderFacts& h) {
    std::vector<std::string> parts;
    if (h.train_rows > 0) parts.push_back(Thousands(static_cast<double>(h.train_rows)) + " training");
    if (h.validation_rows > 0) parts.push_back(Thousands(static_cast<double>(h.validation_rows)) + " validation");
    if (h.test_rows > 0) parts.push_back(Thousands(static_cast<double>(h.test_rows)) + " test");
    if (parts.empty()) return {};
    std::string text;
    for (size_t i = 0; i < parts.size(); ++i) text += (i == 0 ? "" : ", ") + parts[i];
    return text + " rows";
}

}  // namespace

bool ShowsRunTrace(const RunFacts& run, const HeaderFacts& h) {
    const RunState state = StateOf(run, h);
    return state == RunState::Training || state == RunState::Paused || Ended(state);
}

std::string ActiveModelWords(const std::string& provenance, int epoch) {
    std::string words;
    if (provenance == "loaded_checkpoint_for_testing") words = "a checkpoint loaded for testing";
    else if (provenance == "restored_best_checkpoint") words = "the best validation checkpoint";
    else if (provenance == "run_final_state") words = "the final state of the run";
    if (!words.empty() && epoch > 0) words += ", epoch " + std::to_string(epoch);
    return words;
}

Header BuildHeader(const RunFacts& run, const HeaderFacts& h) {
    Header out;
    out.state = StateOf(run, h);
    out.pill = PillWord(out.state);
    out.pause_offered = h.paused || h.waiting_for_gpu.empty();
    const bool running = Running(out.state);
    const bool ended = Ended(out.state);

    // The status line and the progress bar.
    switch (out.state) {
    case RunState::WaitingForGpu:
        out.status = "Starts when the other run ends";
        out.status_tooltip = h.waiting_for_gpu + "\nStop cancels the run while it waits.";
        break;
    case RunState::Training:
    case RunState::Paused: {
        const int epoch = std::max(1, run.current_epoch);
        out.status = "Epoch " + std::to_string(epoch);
        if (run.total_epochs > 0) out.status += " of " + std::to_string(run.total_epochs);
        if (run.total_batches > 0 && run.current_batch > 0)
            out.status += kDot + std::string("batch ") + std::to_string(run.current_batch) + " of " +
                          std::to_string(run.total_batches);
        break;
    }
    case RunState::Preparing: out.status = "Getting the data and model ready"; break;
    case RunState::PreparationFailed: out.status = "Training did not start"; break;
    case RunState::Idle: out.status = "No training run yet"; break;
    case RunState::ModelLoaded: break;
    case RunState::EarlyStopped:
    case RunState::Stopped:
    case RunState::Failed:
    case RunState::Completed: {
        const std::string time = FormatTrainingDuration(run.total_seconds);
        // A resumed run timed only the part after its checkpoint: the time
        // names the epochs it covers.
        std::string timed = " in " + time;
        if (h.resumed_after_epoch > 0) {
            const int first = h.resumed_after_epoch + 1;
            const int last = run.last_executed_epoch;
            const std::string part = last > first    ? "epochs " + std::to_string(first) + "-" + std::to_string(last) + " in " + time
                                     : last == first ? "epoch " + std::to_string(first) + " in " + time
                                                     : time + " since";
            timed = " (resumed after epoch " + std::to_string(h.resumed_after_epoch) + "; " + part + ")";
        }
        if (run.total_epochs <= 0) {
            out.status = "Ran for " + time;
        } else if (out.state == RunState::Completed && run.last_executed_epoch >= run.total_epochs) {
            out.status = "All " + Plural(run.total_epochs, "epoch", "epochs") + timed;
        } else {
            out.status = std::to_string(run.last_executed_epoch) + " of " +
                         Plural(run.total_epochs, "epoch", "epochs") + timed;
            if (run.current_epoch > run.last_executed_epoch)
                out.status += ", stopped during epoch " + std::to_string(run.current_epoch);
        }
        break;
    }
    }
    if (out.state == RunState::Preparing) {
        out.show_progress = true;
        out.progress = std::clamp(h.preparation_progress, 0.0, 1.0);
        out.progress_text = h.preparation_message.empty() ? "Preparing training..." : h.preparation_message;
    } else if ((running || ended) && run.total_epochs > 0) {
        out.show_progress = true;
        if (running) {
            out.progress = run.total_batches > 0
                ? TrainingFractionComplete(run.current_epoch, run.current_batch, run.total_batches, run.total_epochs)
                : static_cast<double>(run.current_epoch) / run.total_epochs;
        } else {
            out.progress = static_cast<double>(run.last_executed_epoch) / run.total_epochs;
        }
        out.progress = std::clamp(out.progress, 0.0, 1.0);
        out.progress_tooltip = Format("%.0f%% of all epochs", out.progress * 100.0);
    }

    // Where it ran and on what data (not while waiting: the route is not known yet).
    if (ShowsRunTrace(run, h)) {
        if (h.route && !h.route->effective_backend.empty()) {
            const Route& r = *h.route;
            out.where = std::string(running ? "Runs on " : "Ran on ") + Place(r);
            if (r.fallback && !r.requested_backend.empty())
                out.where += " (the chosen " + rl_device::BackendWord(r.requested_backend) + " device failed its check)";
            // "compatibility policy", "strict policy", "strict + path policy"
            if (const auto policy = ParseExecutionPolicy(r.policy)) {
                std::string word = ExecutionPolicyWord(*policy);
                for (auto& ch : word) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                out.where += kDot + word + " policy";
            }
            out.where_tooltip = r.effective_backend + " device " + std::to_string(r.effective_device_id) +
                                (r.device_name.empty() ? "" : kDot + r.device_name);
            if (!r.requested_backend.empty() && r.requested_backend != r.effective_backend)
                out.where_tooltip += "\nChosen: " + r.requested_backend;
        }
        // A resumed run: from which epoch, and whether exactly.
        if (h.resumed_after_epoch > 0) {
            const std::string resumed = "resumed after epoch " + std::to_string(h.resumed_after_epoch) + ", " +
                                        (h.resume_exact ? "exact" : "not exact");
            out.where = out.where.empty() ? "R" + resumed.substr(1) : out.where + kDot + resumed;
            if (!out.where_tooltip.empty()) out.where_tooltip += "\n";
            out.where_tooltip += h.resume_exact
                ? std::string("Exact: the seeds and the data order replay, so the run gives what it would have "
                              "given had it never stopped.")
                : "Not exact: " + (h.resume_not_exact_reason.empty() ? std::string("the run continues, not bit for bit.")
                                                                     : h.resume_not_exact_reason);
        }
        std::vector<std::string> data;
        if (!h.dataset.empty()) data.push_back(h.dataset);
        if (const std::string rows = Rows(h); !rows.empty()) data.push_back(rows);
        if (h.samples_per_batch > 0) data.push_back("batches of " + Thousands(h.samples_per_batch));
        for (size_t i = 0; i < data.size(); ++i) out.data += (i == 0 ? "" : kDot) + data[i];
    }

    // While it trains: the latest batches of the epoch that runs.
    if (out.state == RunState::Training || out.state == RunState::Paused) {
        const double finished = run.train_loss_epochs.Empty() ? 0.0 : run.train_loss_epochs.x.back();
        const auto fresh = [&](const std::optional<Point>& p) { return p && p->x > finished + 1e-9; };
        if (fresh(run.latest_loss_point)) {
            out.now = "Latest batches: loss " + Format("%.4f", run.latest_loss_point->y);
            if (fresh(run.latest_accuracy_point) && !run.MeasuredOnly())
                out.now += kDot + std::string("accuracy ") + Format("%.2f%%", run.latest_accuracy_point->y);
            // The batch is on the status line; the speed here.
            if (run.batches_per_second > 0.0)
                out.now_detail = "(" + Format(run.batches_per_second >= 10.0 ? "%.0f" : "%.1f", run.batches_per_second) +
                                 " batches/s)";
        }
    }

    out.outcome = Outcome(out.state, h, out.outcome_tone);
    if (ended && !h.try_note.empty()) out.outcome += " " + h.try_note;
    out.missing_values = out.state == RunState::Failed && !h.missing_columns.empty();

    // The active model, once no run trains.
    if (!running && out.state != RunState::Preparing) {
        const bool loaded = out.state == RunState::ModelLoaded || h.active_model_provenance == "loaded_checkpoint_for_testing";
        const bool restored = h.active_model_provenance == "restored_best_checkpoint" ||
                              (h.active_model_provenance.empty() && h.checkpoint_epoch > 0 && !h.checkpoint_path.empty());
        if (loaded || restored)
            out.active_model = "Active model: " + ActiveModelWords(loaded ? "loaded_checkpoint_for_testing"
                                                                          : "restored_best_checkpoint",
                                                                   h.checkpoint_epoch);
        else if (ended && (!h.active_model_provenance.empty() || !h.checkpoint_path.empty()))
            out.active_model = "Active model: " + ActiveModelWords("run_final_state", run.last_executed_epoch);
        if ((loaded || restored) && h.checkpoint_epoch > 0) {
            std::string figures;
            const auto add = [&figures](const std::string& figure) {
                if (!figures.empty()) figures += ", ";
                figures += figure;
            };
            // First the figure that chose the epoch: the run's own measure
            // when it judges the run, else the loss.
            if (h.measure && h.measure->judges_run && h.checkpoint_val_measure)
                add(MeasureMidName(*h.measure) + " " + MeasureText(*h.measure, *h.checkpoint_val_measure));
            if (h.has_checkpoint_validation) {
                add("loss " + Format("%.4f", h.checkpoint_val_loss));
                if (h.classification && !MeasuredInsteadOfAccuracy(h.measure) && IsAccuracy(h.checkpoint_val_accuracy))
                    add("accuracy " + Format("%.2f%%", h.checkpoint_val_accuracy * 100.0));
            }
            if (!figures.empty()) out.active_model_detail = "(validation " + figures + ")";
        }
    }
    if (ended && h.has_test) {
        if (MeasuredInsteadOfAccuracy(h.measure)) {
            out.test = "Held-out test: " + MeasureHeaderWords(*h.measure, h.test_measure);
            if (!MeasuresHeldOutClasses(h.measure)) out.test += ", loss " + Format("%.4f", h.test_loss);
        } else if (h.classification && IsAccuracy(h.test_accuracy)) {
            out.test = "Held-out test: accuracy " + Format("%.2f%%", h.test_accuracy * 100.0) + ", loss " +
                       Format("%.4f", h.test_loss);
        } else {
            out.test = "Held-out test: loss " + Format("%.4f", h.test_loss);
            if (h.test_mae > 0.0) out.test += ", mean absolute error " + Format("%.4g", h.test_mae);
        }
        if (h.measure && !h.measure->instead_of_accuracy && !h.test_measure.text.empty())
            out.test += ", " + MeasureHeaderWords(*h.measure, h.test_measure);
        if (h.test_preference)
            out.test += ", margin " + Format("%.4f", h.test_margin) + ", reward accuracy " +
                        Format("%.2f%%", h.test_reward_accuracy * 100.0);
        if (h.test_rows > 0) out.test_detail = "(" + Thousands(static_cast<double>(h.test_rows)) + " rows the model never saw)";
    }

    // Run details > The run.
    if (ended) {
        const std::string code = !h.missing_columns.empty() ? std::string("missing_values")
                                 : IsCode(h.terminal_reason) ? h.terminal_reason
                                                             : h.terminal_status;
        if (!code.empty()) out.run_rows.push_back({"Stop code", code});
    }
    if ((running || ended) && h.resumed_after_epoch > 0) {
        std::string resumed = "after epoch " + std::to_string(h.resumed_after_epoch) + kDot +
                              (h.resume_exact ? "exact" : "not exact");
        if (!h.resume_exact && !h.resume_not_exact_reason.empty()) resumed += ": " + h.resume_not_exact_reason;
        out.run_rows.push_back({"Resumed", resumed});
    }
    if (h.checkpoint_epoch > 0 || h.checkpoint_step > 0) {
        std::string checkpoint;
        if (h.checkpoint_epoch > 0) checkpoint = "epoch " + std::to_string(h.checkpoint_epoch);
        if (h.checkpoint_step > 0) checkpoint += (checkpoint.empty() ? "" : ", ") + std::string("step ") + std::to_string(h.checkpoint_step);
        out.run_rows.push_back({"Checkpoint", checkpoint});
    }
    if (!h.checkpoint_path.empty()) out.run_rows.push_back({"Path", h.checkpoint_path});
    if ((running || ended) && h.samples_per_batch > 0) {
        std::string batches = Plural(h.samples_per_batch, "sample", "samples") + " each";
        if (h.batches_per_update > 1) batches += kDot + std::string("an update every ") + std::to_string(h.batches_per_update) + " batches";
        batches += kDot + (h.metric_interval > 0 ? "metrics every " + Plural(h.metric_interval, "batch", "batches")
                                                 : std::string("metrics at the first and last batch"));
        out.run_rows.push_back({"Batches", batches});
    }
    if (running && run.current_batch > 0) out.run_rows.push_back({"Last batch loss", Format("%.4f", h.last_batch_loss)});
    if ((running || ended) && !h.data_wait.empty()) out.run_rows.push_back({"Waited for data", h.data_wait});
    if ((running || ended) && !h.try_note.empty()) out.run_rows.push_back({"Rows used", h.try_note});
    for (DetailRow& row : TaskRows(h.tasks)) out.run_rows.push_back(std::move(row));
    return out;
}

namespace {

constexpr const char* kNoRunAccuracy = "This run has no accuracy: its loss counts no right or wrong answers";
constexpr const char* kMeasureInstead = "The run's own measure, in place of an accuracy: its loss counts no right or wrong answers";
constexpr const char* kHeldOutClasses =
    "The classes of this part are not in Train, so the model has no loss or accuracy for them.";

RunCell Missing(std::string tooltip = "Not recorded") { return {"\xE2\x80\x94", std::move(tooltip), Tone::Faint}; }

// A run that ended before its test did has Test rows and no result.
const char* NoTestResult(const TrainingRunComparisonRecord& r) {
    return r.test_sample_count > 0 ? "No test result" : "No test rows";
}

RunCell Result(const std::string& status) {
    if (status == "completed" || status == "complete") return {"Completed", "Status code: " + status, Tone::Good};
    if (status == "early_stopped") return {"Early stopped", "Status code: " + status, Tone::Bad};
    if (status == "cancelled" || status == "stopped") return {"Stopped", "Status code: " + status, Tone::Bad};
    if (status == "failed") return {"Failed", "Status code: " + status, Tone::Error};
    return {status.empty() ? std::string("Unknown") : status, "Status code: " + status, Tone::Plain};
}

RunCell Device(const TrainingRunComparisonRecord& r) {
    if (r.device_backend.empty()) return Missing();
    RunCell cell;
    cell.text = rl_device::BackendWord(r.device_backend);
    if (r.device_fallback) cell.text += " (fallback)";
    if (!r.device_name.empty()) cell.tooltip = r.device_name + "\n";
    cell.tooltip += "Backend: " + r.device_backend;
    if (r.device_fallback) cell.tooltip += "\nThe chosen device failed its check; the run moved here.";
    return cell;
}

std::string Triple(const std::string& a, const std::string& b, const std::string& c) {
    return a + " / " + b + " / " + c;
}

}  // namespace

RunsTable BuildRunsTable(const std::vector<TrainingRunComparisonRecord>& records, bool checkpoint_loaded) {
    RunsTable t;
    t.columns = {"Run", "Result", "Best val loss", "Best val acc", "Test acc", "Epochs", "Time", "Device",
                 "Run id", "Domain", "Sequence batches", "Split", "Rows", "Role sources", "Role origins",
                 "Role labels", "Partition", "Partition match", "Role checks", "Model", "Architecture", "Batch",
                 "Learning rate", "Best epochs", "Test loss", "Best checkpoint", "Patience", "Checkpoint"};
    t.key_note = std::to_string(RunsTable::kKeyColumns) + " of " + std::to_string(t.columns.size()) +
                 " columns; All columns shows the rest (partitions, roles, learning rate, checkpoint).";
    t.all_note = "Partition match compares each run with the top one: runs on different partitions are not "
                 "directly comparable.";
    t.empty = "A row appears here when a training run ends.";
    if (checkpoint_loaded)
        t.loaded_note = "The checkpoint loaded for testing is the active model, not a new run, so it has no row.";

    for (const TrainingRunComparisonRecord& r : records) {
        std::vector<RunCell> row;
        row.reserve(t.columns.size());
        // Key columns.
        RunCell run;
        const std::string& what = r.dataset_name.empty() ? r.run_id : r.dataset_name;
        run.text = r.finished_at.empty() ? what : r.finished_at + kDot + what;
        if (!r.try_note.empty()) run.text += " (a try)";
        run.tooltip = "Run " + r.run_id + (r.dataset_name.empty() ? "" : "\nDataset " + r.dataset_name) +
                      (r.try_note.empty() ? "" : "\n" + r.try_note);
        row.push_back(run);
        row.push_back(Result(r.run_status));
        if (r.has_validation_metrics) {
            row.push_back({Format("%.4f", r.best_val_loss), "At epoch " + std::to_string(r.best_val_loss_epoch)});
            row.push_back(IsAccuracy(r.best_val_accuracy)
                              ? RunCell{Format("%.2f%%", r.best_val_accuracy * 100.0),
                                        "At epoch " + std::to_string(r.best_val_accuracy_epoch)}
                          : !r.val_measure.empty() ? RunCell{r.val_measure, kMeasureInstead}
                                                   : Missing(kNoRunAccuracy));
        } else if (!r.val_measure.empty()) {
            row.push_back({r.val_measure, kHeldOutClasses});
            row.push_back(Missing(kHeldOutClasses));
        } else {
            row.push_back(Missing("No validation rows"));
            row.push_back(Missing("No validation rows"));
        }
        if (r.has_test_metrics) {
            const std::string loss = "Loss " + Format("%.4f", r.final_test_loss) +
                                     (r.test_sample_count > 0
                                          ? " on " + Thousands(static_cast<double>(r.test_sample_count)) + " test rows"
                                          : std::string());
            row.push_back(IsAccuracy(r.final_test_accuracy)
                              ? RunCell{Format("%.2f%%", r.final_test_accuracy * 100.0), loss}
                          : !r.test_measure.empty()
                              ? RunCell{r.test_measure, std::string(kMeasureInstead) + "\n" + loss}
                              : Missing(std::string(kNoRunAccuracy) + "\n" + loss));
        } else if (!r.test_measure.empty()) {
            row.push_back({r.test_measure, kHeldOutClasses});
        } else {
            row.push_back(Missing(NoTestResult(r)));
        }
        // A run that ended early, also before its first epoch finished; a
        // completed run that did not report its epochs ran them all.
        const bool completed = r.run_status == "completed" || r.run_status == "complete";
        if (r.epochs_run < r.epochs && !(completed && r.epochs_run == 0)) {
            row.push_back({std::to_string(r.epochs_run) + " of " + std::to_string(r.epochs),
                           r.epochs_run == 0 ? std::string("Ended before its first epoch finished")
                                             : "Ended after epoch " + std::to_string(r.epochs_run)});
        } else {
            row.push_back({std::to_string(r.epochs), {}});
        }
        row.push_back({FormatTrainingDuration(r.elapsed_seconds), {}});
        row.push_back(Device(r));

        // The rest.
        row.push_back({r.run_id, {}});
        row.push_back({r.preprocessing_domain, {}});
        row.push_back({r.sequence_batch_enabled ? "yes" : "no", {}});
        row.push_back({Format("%.0f", r.train_ratio * 100.0) + "/" + Format("%.0f", r.val_ratio * 100.0) + "/" +
                           Format("%.0f", r.test_ratio * 100.0) + "%",
                       "Training / validation / test"});
        row.push_back({Triple(Thousands(static_cast<double>(r.train_sample_count)),
                              Thousands(static_cast<double>(r.val_sample_count)),
                              Thousands(static_cast<double>(r.test_sample_count))),
                       "Training / validation / test rows"});
        row.push_back({Triple(r.train_source_name, r.dev_source_name, r.test_source_name), "Training / validation / test"});
        row.push_back({Triple(r.train_origin, r.dev_origin, r.test_origin), "Training / validation / test"});
        row.push_back({Triple(r.train_label_column, r.dev_label_column, r.test_label_column),
                       "Training / validation / test"});
        if (r.partition_manifest_fingerprint.empty()) {
            row.push_back(Missing());
        } else {
            row.push_back({r.partition_manifest_fingerprint.substr(0, 8), r.partition_manifest_fingerprint});
        }
        const auto match = CompareTrainingRunPartitions(records.front(), r);
        row.push_back({TrainingRunPartitionCompatibilityLabel(match),
                       match == TrainingRunPartitionCompatibility::DifferentManifest
                           ? "Not directly comparable: this run used a different partition than the top run."
                           : std::string()});
        RunCell checks;
        checks.text = "Dev " + r.dev_schema_compatibility + "/" + r.dev_leakage_status + kDot + "Test " +
                      r.test_schema_compatibility + "/" + r.test_leakage_status;
        if (!r.dev_partition_status_reason.empty() || !r.test_partition_status_reason.empty())
            checks.tooltip = "Dev: " + (r.dev_partition_status_reason.empty() ? "no further detail"
                                                                              : r.dev_partition_status_reason) +
                             "\nTest: " + (r.test_partition_status_reason.empty() ? "no further detail"
                                                                                  : r.test_partition_status_reason);
        row.push_back(checks);
        row.push_back({r.model_family, {}});
        row.push_back({r.architecture_summary, {}});
        row.push_back({std::to_string(r.batch_size), {}});
        row.push_back({Format("%g", r.learning_rate), {}});
        if (r.has_validation_metrics) {
            row.push_back(IsAccuracy(r.best_val_accuracy)
                              ? RunCell{"loss " + std::to_string(r.best_val_loss_epoch) + kDot + "acc " +
                                            std::to_string(r.best_val_accuracy_epoch),
                                        "The epochs of the best validation loss and accuracy"}
                              : RunCell{"loss " + std::to_string(r.best_val_loss_epoch),
                                        "The epoch of the best validation loss"});
        } else {
            row.push_back(Missing(r.val_measure.empty() ? "No validation rows" : kHeldOutClasses));
        }
        if (r.has_test_metrics) {
            row.push_back({Format("%.4f", r.final_test_loss), {}});
        } else {
            row.push_back(Missing(r.test_measure.empty() ? NoTestResult(r) : kHeldOutClasses));
        }
        row.push_back({r.save_best_checkpoint ? "yes" : "no", "Keeps the best validation checkpoint"});
        if (r.early_stopping_patience > 0) {
            row.push_back({std::to_string(r.early_stopping_patience), "Epochs without improvement before it stops"});
        } else {
            row.push_back(Missing("No early stopping"));
        }
        if (r.checkpoint_used.empty()) {
            row.push_back(Missing());
        } else {
            row.push_back({r.checkpoint_used, r.checkpoint_used});
        }
        t.rows.push_back(std::move(row));
    }
    return t;
}

std::string MetricsCsv(const std::vector<CsvColumn>& columns) {
    std::vector<double> rows;
    for (const CsvColumn& column : columns) {
        for (size_t i = 0; i < column.values.Size(); ++i) rows.push_back(column.values.x[i]);
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const auto number = [](double value) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.8g", value);
        return std::string(text);
    };
    std::string csv = "Epoch";
    for (const CsvColumn& column : columns) csv += "," + EscapeTrainingRunComparisonCsvField(column.name);
    csv += "\n";
    // Each column's points in order of x: one pass per column over the rows.
    std::vector<size_t> next(columns.size(), 0);
    std::vector<std::vector<size_t>> order(columns.size());
    for (size_t c = 0; c < columns.size(); ++c) {
        order[c].resize(columns[c].values.Size());
        for (size_t i = 0; i < order[c].size(); ++i) order[c][i] = i;
        const Series& v = columns[c].values;
        std::stable_sort(order[c].begin(), order[c].end(), [&v](size_t a, size_t b) { return v.x[a] < v.x[b]; });
    }
    for (const double x : rows) {
        csv += number(x);
        for (size_t c = 0; c < columns.size(); ++c) {
            csv += ",";
            const Series& v = columns[c].values;
            size_t& k = next[c];
            while (k < order[c].size() && v.x[order[c][k]] < x) ++k;
            // The last point at this x, as a map keyed by x kept it.
            size_t found = order[c].size();
            while (k < order[c].size() && v.x[order[c][k]] == x) found = order[c][k++];
            if (found < order[c].size()) csv += number(v.y[found]);
        }
        csv += "\n";
    }
    return csv;
}

std::vector<DetailRow> TaskRows(const std::vector<EngineTask>& tasks) {
    std::vector<DetailRow> rows;
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (i == 3) {
            rows.push_back({"Engine tasks", "and " + std::to_string(tasks.size() - 3) + " more"});
            break;
        }
        const EngineTask& t = tasks[i];
        rows.push_back({"Engine task", t.name + kDot + Format("%.0f%%", t.progress * 100.0) + kDot +
                                           (t.status.empty() ? std::string("running") : t.status)});
    }
    return rows;
}

}  // namespace cyxwiz::training_dashboard
