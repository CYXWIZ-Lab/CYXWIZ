// Results > Cross-validation and Learning curve wording (TOFIX129 D4), on the
// approved mockup's penguins figures (5 stratified folds of a small classifier,
// species from bill length and body mass): the headline with its spread, the
// range and the single test beside it, the fold that stands out, the learning
// curve's plateau and gap, a regression's MAE, progress and the shares field.
// A time-to-event graph (TOFIX272 272.2, approved mockup): 5 folds x 3
// repeats scored by the C-index, the repeat filter and its mean row (M1),
// the strata, best-epoch and events chips (M2), a stratum lower in most
// folds (M3), the validation C-index in the progress line (M4), too few
// events (M7), the live table and the node's settings line. A classifier's
// folds with a validation part publish their best epoch's validation loss;
// CSV names and texts with a comma or quote are quoted (RFC 4180).
// Train on all rows (TOFIX272 272.4, approved mockup): the card's words on
// the same figures, the Epochs field's start (the folds' median best epoch,
// or the graph's without a validation part), the started line, a Cox Model
// graph's fit card and result lines, and why the button is disabled.
// Other model steps (TOFIX274 274.2c): a blend's, a classifier's and a
// number's words, a classifier's folds without a loss, whose class shares
// the folds keep.

#include "../src/core/cross_validation_presentation.h"
#include "../src/core/test_executor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::folds_view;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

CrossValidationOutcome PenguinsFolds() {
    CrossValidationOutcome o;
    o.ok = true;
    o.folds = 5;
    o.rows = 333;
    o.seconds = 161.0;
    const double accuracy[] = {0.9403, 0.9701, 0.9403, 0.9545, 0.9242};
    const double f1[] = {0.9369, 0.9698, 0.9442, 0.9488, 0.9244};
    const double loss[] = {0.1515, 0.1419, 0.1136, 0.1522, 0.2452};
    for (int k = 0; k < 5; ++k) {
        CrossValidationRun r;
        r.fold = k + 1;
        r.train_rows = k < 3 ? 266 : 267;
        r.val_rows = k < 3 ? 67 : 66;
        r.val.accuracy = accuracy[k];
        r.val.macro_f1 = f1[k];
        r.val.loss = loss[k];
        o.runs.push_back(r);
    }
    return o;
}

void CheckCrossValidation() {
    const CrossValidationView v = BuildCrossValidationView(PenguinsFolds(), SingleTest{CrossValidationTarget::Classes, 0.985});
    Check(v.headline == "Accuracy 94.6% \xC2\xB1 1.7 over 5 folds", "headline: " + v.headline);
    Check(v.pills.size() == 4 && v.pills[0] == "macro F1 0.945 \xC2\xB1 0.017" && v.pills[2] == "range 92.4% .. 97.0%" &&
              v.pills[3] == "2 min 41 s",
          "pills: " + (v.pills.empty() ? std::string() : v.pills[0] + " | " + v.pills.back()));
    Check(Has(v.sentence, "Each fold scores 92.4% to 97.0%, so expect about 95% on new rows.") &&
              Has(v.sentence, "The single test said 98.5%, better than every fold: that split was a lucky one"),
          "sentence: " + v.sentence);
    Check(v.rows.size() == 5 && v.rows[4].flagged && !v.rows[0].flagged && Has(v.note, "Fold 5's loss is high (0.245)"),
          "fold 5 stands out: " + v.note);
    CrossValidationOutcome part = PenguinsFolds();
    part.try_note = "A try on one batch.";
    const std::string part_note = BuildCrossValidationView(part).note;
    Check(Has(part_note, "Fold 5's loss is high") && Has(part_note, " A try on one batch.") && !Has(v.note, "try"),
          "folds trained on part of the rows are marked: " + part_note);
    Check(v.headers.size() == 6 && v.headers[0] == "Fold" && v.headers[3] == "accuracy" && v.rows[0].cells[3] == "94.0%" &&
              v.rows[0].cells[1] == "266" && v.mean.cells[0] == "mean" && v.mean.cells[3] == "94.6%" && v.filters.empty() &&
              v.watch_column == 5,
          "fold rows and mean");
    Check(Has(v.note, "and its accuracy low"), "fold 5's accuracy is low too: " + v.note);
    CrossValidationOutcome confident = PenguinsFolds();
    confident.runs[4].val.accuracy = 0.973;  // the highest accuracy, the highest loss (seen in the Engine)
    Check(Has(BuildCrossValidationView(confident).note, "though its accuracy is not low: a few mistakes made with great confidence"),
          "high loss, high accuracy: " + BuildCrossValidationView(confident).note);
    Check(v.bars.size() == 5 && v.percent && v.bars_label == "accuracy", "bars");
    Check(Has(BuildCrossValidationView(PenguinsFolds(), SingleTest{CrossValidationTarget::Classes, 0.95}).sentence,
              "The single test's 95.0% is inside that range."),
          "a test inside the range");
    Check(!Has(BuildCrossValidationView(PenguinsFolds(), SingleTest{CrossValidationTarget::Numbers, 0.95}).sentence, "single test"),
          "a test of another kind is not set beside the folds");
    Check(!Has(BuildCrossValidationView(PenguinsFolds()).sentence, "single test"), "no test: not mentioned");
    const std::string csv = OutcomeCsv(PenguinsFolds());
    Check(csv.rfind("repeat,fold,share,train_rows,val_rows,val_accuracy,val_macro_f1,val_loss,epochs,seconds\n1,1,1,266,67,0.9403,", 0) == 0 &&
              Has(csv, "\n1,5,1,267,66,0.9242,0.9244,0.2452,") && Has(csv, "# kind,classes") && Has(csv, "# rows used,333"),
          "csv: " + csv.substr(0, 140));

    // A fold whose loss is not finite went wrong: said, never a mean of the
    // others (or 0.000 when no fold has one).
    CrossValidationOutcome wrong = PenguinsFolds();
    wrong.runs[1].val.loss = std::numeric_limits<double>::quiet_NaN();
    const CrossValidationView one = BuildCrossValidationView(wrong);
    Check(std::find(one.pills.begin(), one.pills.end(), "val loss not finite in 1 of 5 trainings") != one.pills.end() &&
              one.rows[1].cells.back() == "not finite" && one.rows[0].cells.back() != "not finite",
          "a fold with no finite loss is said: " + one.rows[1].cells.back());
    for (auto& run : wrong.runs) run.val.loss = std::numeric_limits<double>::infinity();
    const CrossValidationView all = BuildCrossValidationView(wrong);
    Check(std::find(all.pills.begin(), all.pills.end(), "val loss not finite in 5 of 5 trainings") != all.pills.end(),
          "no fold with a finite loss is not a loss of 0");

    // With a validation part: each fold's best epoch and its validation loss.
    CrossValidationOutcome validated = PenguinsFolds();
    validated.validation_part = true;
    validated.validation_share = 0.1 / 0.9;
    for (size_t k = 0; k < validated.runs.size(); ++k) {
        validated.runs[k].fit_val_rows = 30;
        validated.runs[k].best_epoch = 10 + static_cast<int>(k);
        validated.runs[k].best_val_loss = 0.1 + 0.01 * static_cast<double>(k);
    }
    const CrossValidationView vv = BuildCrossValidationView(validated);
    Check(vv.headers == std::vector<std::string>{"Fold", "training rows", "validation rows", "held-out rows", "best epoch",
                                                 "best val loss", "accuracy", "macro F1", "val loss"} &&
              vv.rows[0].cells[4] == "10" && vv.rows[0].cells[5] == "0.100" && vv.mean.cells[4] == "median 12" &&
              vv.mean.cells[5] == "0.120" && vv.watch_column == 8,
          "best val loss column");
    Check(Has(vv.rows_line, "Each fold's validation part: 11% of its training rows."), "validation share: " + vv.rows_line);
    const std::string vcsv = OutcomeCsv(validated);
    Check(vcsv.rfind("repeat,fold,share,train_rows,val_rows,fit_val_rows,best_epoch,best_val_loss,val_accuracy,", 0) == 0 &&
              Has(vcsv, "\n1,1,1,266,67,30,10,0.1,0.9403,") && Has(vcsv, "# validation share,0.1111111111"),
          "csv with a validation part: " + vcsv.substr(0, 160));
}

void CheckLearningCurve() {
    CrossValidationOutcome o;
    o.ok = true;
    const double shares[] = {0.1, 0.25, 0.5, 0.75, 1.0};
    const int rows[] = {27, 67, 133, 200, 266};
    const double train[] = {0.993, 0.943, 0.952, 0.955, 0.953};
    const double val[] = {0.922, 0.934, 0.940, 0.940, 0.943};
    for (int s = 0; s < 5; ++s)
        for (int k = 0; k < 5; ++k) {
            CrossValidationRun r;
            r.fold = k + 1;
            r.share = shares[s];
            r.train_rows = rows[s];
            r.train.accuracy = train[s];
            r.val.accuracy = val[s];
            o.runs.push_back(r);
        }
    const LearningCurveView v = BuildLearningCurveView(o, CurveScore::Accuracy);
    Check(v.points.size() == 5 && v.percent && v.higher_is_better, "five points of accuracy");
    Check(v.table[4][0] == "266" && v.table[4][1] == "95.3%" && v.table[4][2] == "94.3%" && v.table[4][3] == "1.0", "table at full size");
    Check(v.sentence == "Validation accuracy levels off at about 94.3% from 67 rows; more of the same rows will not help much.",
          "sentence: " + v.sentence);
    Check(Has(v.advice, "The gap is 1.0 points at full size, so the model is not memorising"), "advice: " + v.advice);

    // A dip at full size inside the folds' spread is not a fall (seen in the
    // Engine: 88.3%, 87.7% then 84.1% with a spread of about 5 points).
    CrossValidationOutcome dip = o;
    const double dip_val[] = {0.353, 0.702, 0.883, 0.877, 0.841};
    for (auto& r : dip.runs) {
        const int s = r.share == 0.1 ? 0 : r.share == 0.25 ? 1 : r.share == 0.5 ? 2 : r.share == 0.75 ? 3 : 4;
        r.val.accuracy = dip_val[s] + (r.fold - 3) * 0.025;  // sd about 4 points
    }
    const LearningCurveView d = BuildLearningCurveView(dip, CurveScore::Accuracy);
    Check(Has(d.sentence, "levels off at about 84.1% from 200 rows"), "dip within the spread: " + d.sentence);

    // Still rising, and memorising.
    for (auto& r : o.runs) {
        if (r.share == 1.0) r.val.accuracy = 0.80;
        if (r.share == 0.75) r.val.accuracy = 0.75;
        if (r.share == 1.0) r.train.accuracy = 0.99;
    }
    const LearningCurveView w = BuildLearningCurveView(o, CurveScore::Accuracy);
    Check(Has(w.sentence, "is still improving at 266 rows (75.0% to 80.0%): more rows would likely help"), "rising: " + w.sentence);
    Check(Has(w.advice, "Training scores 19.0 points better than validation at full size: the model memorises"), "memorising: " + w.advice);

    // Loss: lower is better.
    const LearningCurveView loss = BuildLearningCurveView(o, CurveScore::Loss);
    Check(!loss.higher_is_better && !loss.percent && loss.score_name == "loss", "loss is lower-better and not a percent");
}

void CheckRegression() {
    CrossValidationOutcome o;
    o.ok = true;
    o.kind = CrossValidationTarget::Numbers;
    const double mae[] = {318.2, 300.5, 340.0, 290.4, 600.0};
    for (int k = 0; k < 5; ++k) {
        CrossValidationRun r;
        r.fold = k + 1;
        r.val.mae = mae[k];
        r.val.rmse = mae[k] * 1.2;
        r.val.r2 = 0.7;
        o.runs.push_back(r);
    }
    const CrossValidationView v = BuildCrossValidationView(o, SingleTest{CrossValidationTarget::Numbers, 318.2});
    Check(v.headline.rfind("MAE 369.8 \xC2\xB1 ", 0) == 0 && v.headers[3] == "MAE" && !v.percent, "regression headline: " + v.headline);
    Check(Has(v.sentence, "expect an error of about 369.8 on new rows.") && Has(v.sentence, "inside that range"), "regression sentence: " + v.sentence);
    Check(v.rows[4].flagged && Has(v.note, "Fold 5's MAE (600.0) stands apart"), "a hard fold: " + v.note);
    // A fold whose numbers do not vary has no R-squared: a dash in its row, and
    // the chip is the mean of the others.
    o.runs[1].val.r2 = std::numeric_limits<double>::quiet_NaN();
    const CrossValidationView flat = BuildCrossValidationView(o);
    Check(flat.pills.size() == 3 && flat.pills[1] == "R\xC2\xB2 0.700 \xC2\xB1 0.000" && flat.rows[1].cells[5] == "-" &&
              flat.rows[0].cells[5] == "0.700" && flat.mean.cells[5] == "0.700",
          "a fold with no R-squared: " + flat.pills[1] + ", " + flat.rows[1].cells[5]);
    for (auto& run : o.runs) run.val.r2 = std::numeric_limits<double>::quiet_NaN();
    const CrossValidationView none = BuildCrossValidationView(o);
    Check(none.pills[1] == "R\xC2\xB2 not defined" && none.rows[0].cells[5] == "-" && none.mean.cells[5] == "-",
          "no fold with an R-squared: " + none.pills[1]);
}

void CheckProgressAndShares() {
    CrossValidationProgress p;
    p.run = 3;
    p.runs = 5;
    p.fold = 3;
    p.folds = 5;
    p.epoch = 22;
    p.epochs = 40;
    // Two trainings finished, 18 s each; the third has run 4 s: 3 left at
    // 18 s less the 4 s spent, whatever the epochs say.
    CrossValidationRun took;
    took.seconds = 18.0;
    const std::string line = ProgressLine(p, 40.0, {took, took});
    Check(line == "Fold 3 of 5 \xC2\xB7 epoch 22 of 40 \xC2\xB7 about 50 s left", "progress: " + line);
    // The same run after 30 s of compiling and preparing its data: the clock
    // starts at the first fold, so the running fold still counts (not
    // "about 40 s left", as when the preparation counted as time in it).
    FoldClock clock;
    CrossValidationProgress preparing;  // no run yet
    clock.Progress(preparing, 10.0);
    CrossValidationProgress fold1 = p;
    fold1.run = 1;
    clock.Progress(fold1, 30.0);
    clock.Progress(p, 66.0);  // a later fold does not move it
    const std::string after_preparation = ProgressLine(p, clock.InFolds(70.0), {took, took});
    Check(clock.InFolds(70.0) == 40.0 && after_preparation == line, "time left after a long preparation: " + after_preparation);
    Check(FoldClock{}.InFolds(70.0) == 0.0, "no fold yet: no time in folds");
    // The first training of 15, 114 of 300 epochs in 18 s: at most about 12 min
    // more, "up to" since its validation part may stop it early.
    CrossValidationProgress first;
    first.run = 1;
    first.runs = 15;
    first.fold = 1;
    first.folds = 5;
    first.epoch = 114;
    first.epochs = 300;
    first.validation_part = true;
    first.may_stop_early = true;
    const std::string first_line = ProgressLine(first, 18.0);
    Check(first_line == "Fold 1 of 5 \xC2\xB7 epoch 114 of 300 \xC2\xB7 up to 12 min left", "first training: " + first_line);
    first.may_stop_early = false;
    Check(Has(ProgressLine(first, 18.0), "about 12 min left"),
          "a validation part without early stopping trains every epoch: about");
    first.validation_part = false;
    Check(Has(ProgressLine(first, 18.0), "about 12 min left"), "without a validation part it trains every epoch: about");
    p.waiting = "Waiting for the GPU: another training run is using NVIDIA GeForce GTX 1050 Ti";
    Check(ProgressLine(p, 62.0) == "Fold 3 of 5 \xC2\xB7 " + p.waiting, "a fold waiting for the GPU says why: " + ProgressLine(p, 62.0));
    std::vector<double> shares;
    std::string error;
    Check(ParseShares("10%, 25%, 50%, 75%, 100%", shares, error) && shares.size() == 5 && shares[0] == 0.1 && shares[4] == 1.0, "percent list");
    Check(ParseShares("0.5 0.25 1", shares, error) && shares.size() == 3 && shares[0] == 0.25, "fractions, sorted");
    Check(SharesText({0.1, 0.25, 1.0}) == "10%, 25%, 100%", "shares text");
    Check(!ParseShares("10%, 150%", shares, error) && Has(error, "at most 100%"), "over 100% refused: " + error);
    Check(!ParseShares("half", shares, error) && Has(error, "not a number"), "words refused: " + error);
    Check(!ParseShares("50%", shares, error) && Has(error, "two shares"), "one share refused: " + error);
}

// 5 folds x 3 repeats of a time-to-event graph with a validation part and
// strata A / B: C-index 0.70 .. 0.76 with repeat 2's fold 1 at 0.670, B
// lower than A in 11 of the 15 trainings, 156 or 157 held-out events each.
CrossValidationOutcome TimeToEventFolds() {
    CrossValidationOutcome o;
    o.ok = true;
    o.kind = CrossValidationTarget::TimeToEvent;
    o.folds = 5;
    o.repeats = 3;
    o.validation_part = true;
    o.validation_share = 0.15 / 0.85;
    o.strata_column = "variant";
    o.rows = 1275;
    o.events = 781;
    o.test_rows_left_out = 225;
    o.seconds = 95.0;
    const double c[] = {0.731, 0.744, 0.722, 0.755, 0.738, 0.670, 0.729, 0.741, 0.733, 0.736,
                        0.728, 0.750, 0.735, 0.739, 0.742};
    const int epochs[] = {74, 29, 80, 66, 100, 52, 74, 91, 70, 74, 63, 74, 85, 77, 74};
    for (int i = 0; i < 15; ++i) {
        CrossValidationRun r;
        r.repeat = i / 5 + 1;
        r.fold = i % 5 + 1;
        r.train_rows = 867;
        r.fit_val_rows = 153;
        r.val_rows = 255;
        r.val.events = i % 5 == 0 ? 157 : 156;
        r.val.c_index = c[i];
        r.val.c_index_text = "C-index";
        // B lower than A in 11 of 15: i = 0..10.
        const double gap = i < 11 ? 0.04 : -0.01;
        r.val.strata = {{"A", 128, c[i] + gap / 2.0}, {"B", 127, c[i] - gap / 2.0}};
        r.best_epoch = epochs[i];
        r.best_val_c_index = c[i] + 0.01;
        r.epochs = 100;
        o.runs.push_back(r);
    }
    return o;
}

void CheckTimeToEvent() {
    const CrossValidationOutcome o = TimeToEventFolds();
    const CrossValidationView v = BuildCrossValidationView(o, SingleTest{CrossValidationTarget::TimeToEvent, 0.739});
    Check(v.headline == "C-index 0.733 \xC2\xB1 0.019 over 5 folds \xC3\x97 3 repeats", "headline: " + v.headline);
    // M2: strata means, range, best epoch median (range), events per fold.
    Check(v.pills.size() == 5 && v.pills[0] == "variant A 0.746 \xC2\xB7 B 0.720" &&
              v.pills[1] == "range 0.670 .. 0.755" && v.pills[2] == "best epoch 74 (29 .. 100)" &&
              v.pills[3] == "156-157 events per fold" && v.pills[4] == "1 min 35 s",
          "chips: " + v.pills[0] + " | " + v.pills[1] + " | " + v.pills[2] + " | " + v.pills[3]);
    Check(Has(v.sentence, "Each fold puts 0.670 to 0.755 of its comparable pairs in the right order, so expect a C-index of "
                          "about 0.73 on new rows.") &&
              Has(v.sentence, "The single test's 0.739 is inside that range."),
          "sentence: " + v.sentence);
    Check(v.rows_line == "1,275 rows used (781 events); the graph's 225 test rows were left out. Each fold's validation part: "
                         "18% of its training rows.",
          "rows line: " + v.rows_line);
    // RFC 4180: a stratum, target or strata column with a comma or quote is quoted.
    CrossValidationOutcome quoted = o;
    quoted.target = "time, days";
    quoted.strata_column = "site \"x\"";
    for (auto& r : quoted.runs) r.val.strata = {{"north, east", 128, 0.7}, {"B", 127, 0.7}};
    const std::string qcsv = OutcomeCsv(quoted);
    Check(Has(qcsv, ",val_c_index_B,\"val_c_index_north, east\",") && Has(qcsv, "# target,\"time, days\"") &&
              Has(qcsv, "# strata column,\"site \"\"x\"\"\""),
          "quoted csv: " + qcsv.substr(0, 200));
    Check(v.headers == std::vector<std::string>{"Repeat", "Fold", "training rows", "validation rows", "held-out rows", "events",
                                                "best epoch", "val C-index", "C-index", "variant A", "variant B"},
          "time-to-event columns, no accuracy");
    Check(v.rows.size() == 15 && v.rows[5].flagged && v.rows[5].cells[0] == "2" && v.rows[5].cells[1] == "1" &&
              v.rows[5].cells[8] == "0.670" && v.watch_column == 8,
          "repeat 2, fold 1 stands out");
    Check(Has(v.note, "Repeat 2, fold 1 scores 0.670, below the mean less 1.5 standard deviations (0.704): its rows are harder to rank."), "flag note: " + v.note);
    // M3: the stratum lower in most folds.
    Check(Has(v.note, "Variant B scores lower than A in 11 of 15 folds."), "strata sentence: " + v.note);
    Check(v.mean.cells[0] == "mean" && v.mean.cells[2] == "867" && v.mean.cells[3] == "153" && v.mean.cells[6] == "median 74",
          "mean row of every repeat");
    Check(v.bars.size() == 15 && v.bar_flagged[5] && !v.bar_flagged[0] && v.bars_label == "C-index" && !v.percent, "bars");
    // M1: the repeat filter; the mean row follows it, the bars stay.
    Check(v.filters == std::vector<std::string>{"All repeats", "Repeat 1", "Repeat 2", "Repeat 3"} && v.filter == 0, "filters");
    const CrossValidationView r3 = BuildCrossValidationView(o, std::nullopt, 3);
    double mean3 = 0.0;
    for (size_t i = 10; i < 15; ++i) mean3 += *o.runs[i].val.c_index / 5.0;
    char text[16];
    std::snprintf(text, sizeof(text), "%.3f", mean3);
    Check(r3.filter == 3 && r3.rows.size() == 5 && r3.rows[0].cells[0] == "3" && r3.mean.cells[0] == "mean 3" &&
              r3.mean.cells.size() > 8 && r3.mean.cells[8] == text && r3.bars.size() == 15 &&
              std::count(r3.bar_shown.begin(), r3.bar_shown.end(), true) == 5 && !r3.bar_shown[0] && r3.bar_shown[14],
          "repeat 3 shown: mean " + (r3.mean.cells.size() > 8 ? r3.mean.cells[8] : std::string()) + " (" + text + ")");
    Check(BuildCrossValidationView(o, std::nullopt, 7).filter == 3, "a filter past the repeats is clamped");
    // A narrow panel scrolls the table sideways with Repeat and Fold kept in view.
    Check(r3.frozen_columns == 2 && r3.headers[0] == "Repeat" && r3.headers[1] == "Fold" &&
              BuildCrossValidationView(PenguinsFolds()).frozen_columns == 1,
          "the columns naming a training stay in view: Repeat and Fold, or Fold alone");
    // Data Studio's Results stage and footer after the run.
    const FinishedRunLine done = FinishedRun(o, false);
    Check(done.stage == "cross-validation: 5 folds \xC3\x97 3 repeats" && !done.failed &&
              done.line.starts_with("Cross-validation \xC2\xB7 " + v.headline + " \xC2\xB7 "),
          "finished run: " + done.stage + " | " + done.line);
    CrossValidationOutcome broke = o;
    broke.ok = false;
    broke.error = "the graph has no Data Split";
    const FinishedRunLine failed = FinishedRun(broke, false);
    Check(failed.failed && failed.stage.empty() && failed.line == "Cross-validation failed: the graph has no Data Split",
          "failed run: " + failed.line);
    broke.cancelled = true;
    Check(FinishedRun(broke, true).cancelled && FinishedRun(broke, true).line == "Learning curve cancelled", "cancelled run");
    // The results belong to the graph they ran on: another graph loaded (a
    // new generation) or another project drops them.
    const std::string ran_on = GraphIdentity("D:/projects/a", 4);
    Check(OutcomeBelongs(ran_on, GraphIdentity("D:/projects/a", 4)) && !OutcomeBelongs(ran_on, GraphIdentity("D:/projects/a", 5)) &&
              !OutcomeBelongs(ran_on, GraphIdentity("D:/projects/b", 4)) && OutcomeBelongs("", GraphIdentity("D:/projects/b", 9)),
          "results show only under the graph and project they ran on");

    // M4: the running fold's validation C-index.
    CrossValidationProgress p;
    p.run = 8;
    p.runs = 15;
    p.fold = 3;
    p.folds = 5;
    p.repeat = 2;
    p.repeats = 3;
    p.epoch = 41;
    p.epochs = 100;
    p.kind = CrossValidationTarget::TimeToEvent;
    p.validation_part = true;
    p.val_c_index = 0.7312;
    const std::vector<CrossValidationRun> seven(o.runs.begin(), o.runs.begin() + 7);
    const std::string line = ProgressLine(p, 300.0, seven);
    Check(line.rfind("Repeat 2 of 3 \xC2\xB7 fold 3 of 5 \xC2\xB7 epoch 41 of 100 \xC2\xB7 val C-index 0.731 \xC2\xB7 about ", 0) == 0 &&
              Has(line, " left"),
          "progress: " + line);
    const LiveTable live = BuildLiveTable({o.runs[0], o.runs[1]}, p, false);
    Check(live.headers == std::vector<std::string>{"Repeat", "Fold", "training rows", "validation rows", "held-out rows", "events",
                                                   "best epoch", "val C-index", "C-index"} &&
              live.rows.size() == 2 && live.rows[0][0] == "1" && live.rows[0][5] == "157" && live.rows[0][8] == "0.731",
          "the live table");
    Check(live.frozen_columns == 2, "the live table keeps Repeat and Fold in view");
    CrossValidationProgress classes;
    classes.folds = 5;
    Check(BuildLiveTable({PenguinsFolds().runs[0]}, classes, false).headers ==
              std::vector<std::string>{"Fold", "training rows", "validation rows", "accuracy"},
          "classes keep accuracy in the live table");

    // M7: too few events.
    Check(TooFewEventsReason(5, 1) == "Too few events for 5 folds: the smallest fold would hold 1 event", "one event");
    Check(TooFewEventsReason(5, 0) == "Too few events for 5 folds: the smallest fold would hold 0 events", "no events");
    Check(TooFewEventsReason(5, 2).empty(), "two events are enough");
    GraphTarget target;
    target.kind = CrossValidationTarget::TimeToEvent;
    target.loss_strata_column = "variant";
    target.validation_share = 0.15 / 0.85;
    target.split_test = 0.15;
    target.events = 9;
    CrossValidationSettings settings;
    settings.folds = 5;
    Check(FoldSettingsBlocker(target, settings) == "Too few events for 5 folds: the smallest fold would hold 1 event",
          "Run is blocked: " + FoldSettingsBlocker(target, settings));
    target.events = 781;
    Check(FoldSettingsBlocker(target, settings).empty(), "enough events");

    // The node's settings line.
    settings.repeats = 3;
    Check(NodeSettingsLine("Cross-Validation", settings, target, false) ==
              "From the graph's node \"Cross-Validation\": 5 folds \xC3\x97 3 repeats, event shares kept, validation part 18% "
              "of the training rows, strata variant, seed 42. Edit them in the node.",
          "node line: " + NodeSettingsLine("Cross-Validation", settings, target, false));
    settings.strata_column = std::string();
    settings.validation_part = ValidationPart::Off;
    Check(Has(NodeSettingsLine("Cross-Validation", settings, target, false), "event shares kept, no strata, seed 42"),
          "no strata, no validation part: " + NodeSettingsLine("Cross-Validation", settings, target, false));

    // The latest test's C-index.
    TestingMetrics m;
    m.time_to_event_mode = true;
    m.measure = std::make_shared<const cyxwiz::RunMeasure>(cyxwiz::CIndexMeasure());
    m.test_measure.value = 0.739;
    const auto single = SingleTestOf(m);
    Check(single && single->kind == CrossValidationTarget::TimeToEvent && std::abs(single->value - 0.739) < 1e-6,
          "a time-to-event test gives its C-index");
    m.test_measure.value.reset();
    Check(!SingleTestOf(m), "a test without a C-index gives none");

    // The graph's nodes give its kind and the Cox Loss's strata.
    gui::MLNode cox{};
    cox.id = 1;
    cox.type = gui::NodeType::CoxLoss;
    cox.parameters["strata_column"] = "variant";
    gui::MLNode split{};
    split.id = 2;
    split.type = gui::NodeType::DataSplit;
    split.parameters = {{"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"}};
    const GraphTarget from_nodes = GraphTargetOf({cox, split}, {});
    Check(from_nodes.kind == CrossValidationTarget::TimeToEvent && from_nodes.loss_strata_column == "variant" &&
              std::abs(from_nodes.validation_share - 0.15 / 0.85) < 1e-9 && std::abs(from_nodes.split_test - 0.15) < 1e-9 &&
              std::abs(GraphTargetOf({cox}, {}).validation_share - 0.1 / 0.9) < 1e-9 && !from_nodes.fitted,
          "a Cox Loss graph is time to event");

    // The strata choices: the data steps' table once they ran (a column a
    // step makes is one, a column a step drops is not), else the Data
    // Input's; never the target, the event or the split's own column.
    const std::vector<std::string> source_columns = {"age", "site", "time", "event", "__partition__"};
    const std::vector<std::string> not_strata = {"time", "event", "__partition__"};
    Check(StrataChoices(source_columns, {}, not_strata) == std::vector<std::string>{"age", "site"},
          "before the steps ran the strata choices are the Data Input's columns");
    Check(StrataChoices(source_columns, {"age", "age_group", "time", "event", "__partition__"}, not_strata) ==
              std::vector<std::string>{"age", "age_group"},
          "once the steps ran the strata choices are their table's columns");
    Check(StrataChoices({}, {}, not_strata).empty(), "no table gives no strata choice");

    // A graph that trains nothing, its Data Split's rows through a Cox Model
    // (rows -> Cox Model -> Data Split): time to event, fitted, no validation
    // part (no epochs), its strata the settings' only.
    const auto pin = [](int id, bool input) {
        gui::NodePin p;
        p.id = id;
        p.type = gui::PinType::Dataset;
        p.is_input = input;
        return p;
    };
    gui::MLNode rows{};
    rows.id = 10;
    rows.type = gui::NodeType::DataInput;
    rows.outputs = {pin(101, false)};
    gui::MLNode model{};
    model.id = 11;
    model.type = gui::NodeType::CoxModel;
    model.name = "Cox Model";
    model.parameters = {{"target_col", "duration"}, {"event_column", "event"}};
    model.inputs = {pin(111, true)};
    model.outputs = {pin(112, false)};
    gui::MLNode cut = split;
    cut.id = 12;
    cut.inputs = {pin(121, true)};
    const std::vector<gui::NodeLink> wires = {{1, 10, 101, 11, 111}, {2, 11, 112, 12, 121}};
    const GraphTarget fitted = GraphTargetOf({rows, model, cut}, wires);
    Check(fitted.kind == CrossValidationTarget::TimeToEvent && fitted.fitted && fitted.fitted->event_column == "event" &&
              fitted.fitted->time_column == "duration" && fitted.fitted->risk_column == "risk" &&
              fitted.loss_strata_column.empty(),
          "a Cox Model before the Data Split of a graph with no loss is time to event, fitted");
    Check(!GraphTargetOf({rows, model, cut, cox}, wires).fitted, "with a loss it trains: not fitted");
    CrossValidationSettings by_strata;
    by_strata.strata_column = "variant";
    const std::string fitted_line = NodeSettingsLine("Cross-Validation", by_strata, fitted, false);
    Check(fitted_line.find("validation part") == std::string::npos && fitted_line.find("strata variant") != std::string::npos &&
              fitted_line.find("event shares kept") != std::string::npos,
          "the node's line has no validation part for a fitted graph: " + fitted_line);
    Check(fitted_line.find("event shares kept if the rows hold an event column") != std::string::npos,
          "before the rows load, the line promises no event shares it cannot check: " + fitted_line);
    GraphTarget loaded = fitted;
    loaded.fold_events_column = "event";
    const std::string loaded_line = NodeSettingsLine("Cross-Validation", by_strata, loaded, false);
    Check(loaded_line.find("event shares kept, ") != std::string::npos,
          "the rows hold the Cox Model's event column: the shares are kept: " + loaded_line);
    // The event a data step makes: the line says whose shares the folds keep,
    // or that they keep none, and why.
    GraphTarget renamed = fitted;
    renamed.fold_events_column = "status";
    const std::string renamed_line = NodeSettingsLine("Cross-Validation", by_strata, renamed, false);
    Check(renamed_line.find("event shares kept by the Data Input's 'status' (the data steps make 'event')") != std::string::npos,
          "the folds keep the Data Input's own event column's shares: " + renamed_line);
    renamed.fold_events_column = "";
    const std::string unstratified_line = NodeSettingsLine("Cross-Validation", by_strata, renamed, false);
    Check(unstratified_line.find("event shares not kept (the data steps make 'event', and the Data Input's rows hold no "
                                 "event column of their own)") != std::string::npos &&
              unstratified_line.find("event shares kept") == std::string::npos,
          "the folds keep no event shares when the steps make the event: " + unstratified_line);

    // The folds' fits that left a column out: one note line naming them.
    CrossValidationOutcome left;
    left.ok = true;
    left.kind = CrossValidationTarget::TimeToEvent;
    left.fitted = true;
    left.folds = 3;
    for (int k = 1; k <= 3; ++k) {
        CrossValidationRun r;
        r.fold = k;
        r.train_rows = 200;
        r.val_rows = 100;
        r.val.c_index = 0.70;
        r.val.events = 40;
        if (k != 2) r.note = "left out of the fit, one value in every row: 'flag' (coefficient 0)";
        left.runs.push_back(r);
    }
    const auto left_view = BuildCrossValidationView(left);
    Check(left_view.note == "Fold 1 and fold 3: left out of the fit, one value in every row: 'flag' (coefficient 0).",
          "the note names the folds and the column left out: " + left_view.note);
    std::vector<std::string> left_columns;
    for (const auto& column : OutcomeColumns(left)) left_columns.push_back(column.name);
    Check(std::find(left_columns.begin(), left_columns.end(), "epochs") == left_columns.end() &&
              std::find(left_columns.begin(), left_columns.end(), "best_epoch") == left_columns.end() &&
              std::find(left_columns.begin(), left_columns.end(), "val_c_index") != left_columns.end(),
          "a fitted run's table has no epochs or best epoch");
    Check(CurveScores(CrossValidationTarget::Numbers)[0] == CurveScore::Mae, "numbers' curve scores");
}

void CheckAllRows() {
    // The mockup's figures: 15 trainings, best epochs 29 .. 100 (median 74),
    // each given 100 epochs, batch 1050 and Adam at 0.005.
    CrossValidationOutcome o = TimeToEventFolds();
    o.graph_epochs = 100;
    o.batch_size = 1050;
    o.optimizer = "Adam 0.005";
    const AllRowsEpochs e = AllRowsEpochsOf(o);
    Check(e.measured && e.epochs == 74 && e.low == 29 && e.high == 100 && e.runs == 15,
          "Epochs starts at the median best epoch: " + std::to_string(e.epochs));
    const AllRowsCard card = BuildAllRowsCard(o);
    Check(!card.fitted && card.button == "Train on all rows..." && card.title == "Train on all rows" && card.action == "Train",
          "the trained graph's button, title and action");
    Check(card.button_hint == "Train the graph once on the rows these folds used, with no validation part, keeping the "
                              "graph's test rows for Test.",
          "the button's hover: " + card.button_hint);
    Check(card.paragraph == "Trains the graph once on the 1,275 rows these folds used (781 events), with fresh weights and no "
                            "validation part. The graph's 225 test rows stay out, so Test can still score the result.",
          "the card's paragraph, as the mockup: " + card.paragraph);
    Check(card.epochs == 74 && card.epochs_note == "median best epoch of the 15 runs (29 .. 100); the graph says 100",
          "the Epochs note: " + card.epochs_note);
    Check(card.rows == "1,275 \xC2\xB7 no validation part \xC2\xB7 test rows 225 kept out", "the Rows row: " + card.rows);
    Check(card.settings == "from the graph (batch 1050, Adam 0.005, selected device)", "the settings row: " + card.settings);
    Check(card.warning == "It runs as Train does: the model it makes replaces the trained model in use, and the Training "
                          "Dashboard shows the run.",
          "the warning: " + card.warning);
    Check(card.action_hint == "Train the graph with these epochs through Train", "the Train hover: " + card.action_hint);
    Check(card.epochs_key == "Epochs" && card.rows_key == "Rows" && card.settings_key == "Batch, optimiser, device",
          "the facts table's keys");
    Check(card.epochs_hint == "Epochs of the one training on all rows; it starts at the median best epoch of the folds, "
                              "or the graph's epochs without a validation part",
          "the Epochs hover: " + card.epochs_hint);
    Check(card.busy == "Starting the training..." && card.cancel == "Cancel" && card.close == "Close" &&
              card.open_dashboard == "Open Training Dashboard" && card.unavailable == "Not available.",
          "the spinner line and the buttons");
    // The started line counts the launch's own table, not the folds' rows.
    Check(AllRowsStartedLine(o, 1276, 224, 74) == "Training on all rows started: 1,276 rows, 74 epochs. Watch it in the "
                                                  "Training Dashboard; Test scores it on the 224 test rows when it ends.",
          "the started line: " + AllRowsStartedLine(o, 1276, 224, 74));
    Check(AllRowsStartedLine(o, 1275, 1, 1) == "Training on all rows started: 1,275 rows, 1 epoch. Watch it in the "
                                               "Training Dashboard; Test scores it on the 1 test row when it ends.",
          "one epoch and one test row are singular");

    // One run picked a best epoch; none did.
    CrossValidationOutcome one = o;
    for (size_t i = 1; i < one.runs.size(); ++i) one.runs[i].best_epoch = 0;
    Check(BuildAllRowsCard(one).epochs == 74 &&
              BuildAllRowsCard(one).epochs_note == "best epoch of the one run (74); the graph says 100",
          "one best epoch: " + BuildAllRowsCard(one).epochs_note);
    CrossValidationOutcome none = o;
    for (auto& run : none.runs) run.best_epoch = 0;
    Check(BuildAllRowsCard(none).epochs == 100 &&
              BuildAllRowsCard(none).epochs_note == "no best epoch was measured; the graph says 100",
          "no best epoch measured: " + BuildAllRowsCard(none).epochs_note);

    // Validation part off: the graph's epochs.
    CrossValidationOutcome off = o;
    off.validation_part = false;
    const AllRowsEpochs off_epochs = AllRowsEpochsOf(off);
    Check(!off_epochs.measured && off_epochs.epochs == 100, "without a validation part, the graph's epochs");
    Check(BuildAllRowsCard(off).epochs == 100 &&
              BuildAllRowsCard(off).epochs_note == "no best epoch was measured (validation part off)",
          "validation part off: " + BuildAllRowsCard(off).epochs_note);
    off.graph_epochs = 0;
    Check(AllRowsEpochsOf(off).epochs == 1, "never fewer than one epoch");

    // Classes: the same card, no events; no test rows.
    CrossValidationOutcome classes = PenguinsFolds();
    classes.graph_epochs = 40;
    classes.batch_size = 16;
    classes.optimizer = "Adam 0.01";
    classes.test_rows_left_out = 0;
    const AllRowsCard classes_card = BuildAllRowsCard(classes);
    Check(classes_card.paragraph == "Trains the graph once on the 333 rows these folds used, with fresh weights and no "
                                    "validation part. The graph has no test rows among them, so Test can score the "
                                    "result only on a separate Test input.",
          "classes without test rows: " + classes_card.paragraph);
    Check(classes_card.rows == "333 \xC2\xB7 no validation part \xC2\xB7 no test rows" && classes_card.epochs == 40 &&
              classes_card.epochs_note == "no best epoch was measured (validation part off)" &&
              classes_card.settings == "from the graph (batch 16, Adam 0.01, selected device)",
          "classes: rows, epochs and settings: " + classes_card.rows);
    Check(AllRowsStartedLine(classes, 333, 0, 40) == "Training on all rows started: 333 rows, 40 epochs. Watch it in "
                                                     "the Training Dashboard.",
          "no test rows: the started line says nothing of Test: " + AllRowsStartedLine(classes, 333, 0, 40));

    // A separate Test input on the Data Split, which the folds never read and
    // their left-out count does not hold: the card names it, the started
    // line too.
    CrossValidationOutcome input = classes;
    input.test_input = true;
    input.test_input_rows = 299;
    const AllRowsCard input_card = BuildAllRowsCard(input);
    Check(input_card.paragraph == "Trains the graph once on the 333 rows these folds used, with fresh weights and no "
                                  "validation part. The graph's test rows, its separate Test input (299 rows), stay out, "
                                  "so Test can still score the result.",
          "a Test input: " + input_card.paragraph);
    Check(input_card.rows == "333 \xC2\xB7 no validation part \xC2\xB7 test rows from the Test input (299) kept out",
          "a Test input's Rows row: " + input_card.rows);
    Check(AllRowsStartedLine(input, 333, 0, 40) == "Training on all rows started: 333 rows, 40 epochs. Watch it in the "
                                                   "Training Dashboard; Test scores it on the separate Test input when "
                                                   "it ends.",
          "a Test input: the started line: " + AllRowsStartedLine(input, 333, 0, 40));
    input.test_input_rows = 0;
    Check(BuildAllRowsCard(input).rows == "333 \xC2\xB7 no validation part \xC2\xB7 test rows from the Test input kept out" &&
              Has(BuildAllRowsCard(input).paragraph, "its separate Test input, stay out"),
          "a Test input not in memory: no count");
    input.test_rows_left_out = 51;
    input.test_input_rows = 299;
    Check(Has(BuildAllRowsCard(input).paragraph, "The graph's 51 test rows and its separate Test input (299 rows) stay out,") &&
              Has(BuildAllRowsCard(input).rows, "test rows 51 and the Test input (299) kept out"),
          "a test share and a Test input: " + BuildAllRowsCard(input).paragraph);

    // A Cox Model graph: Fit on all rows.
    CrossValidationOutcome fitted = o;
    fitted.fitted = true;
    const AllRowsCard fit_card = BuildAllRowsCard(fitted);
    Check(fit_card.fitted && fit_card.button == "Fit on all rows..." && fit_card.title == "Fit on all rows" &&
              fit_card.action == "Fit",
          "the fitted graph's button, title and action");
    Check(fit_card.button_hint == "Fit the graph's Cox Model once on the rows these folds used, and score the graph's test "
                                  "rows by its C-index. Nothing is kept.",
          "the fit button's hover: " + fit_card.button_hint);
    Check(fit_card.paragraph == "Fits the graph's Cox Model once on the 1,275 rows these folds used (781 events), through "
                                "the graph's data steps. The graph's 225 test rows stay out of the fit and are scored by "
                                "its C-index.",
          "the fit paragraph: " + fit_card.paragraph);
    Check(fit_card.rows == "1,275 \xC2\xB7 no validation part \xC2\xB7 test rows 225 kept out", "the fit's Rows row");
    Check(fit_card.warning == "Nothing is kept: the trained model in use, the project's prepared data and the Cox Model's "
                              "model file stay as they are.",
          "the fit warning: " + fit_card.warning);
    Check(fit_card.action_hint == "Run the graph's data steps once with these rows as the training rows",
          "the Fit hover: " + fit_card.action_hint);
    Check(fit_card.busy == "Fitting on all rows..." && fit_card.epochs_key.empty() && fit_card.open_dashboard.empty(),
          "a fit: its spinner line, no Epochs row, no dashboard");
    fitted.test_rows_left_out = 0;
    Check(Has(BuildAllRowsCard(fitted).paragraph, "The graph has no test rows, so there is no C-index to score."),
          "a fitted graph without test rows: " + BuildAllRowsCard(fitted).paragraph);
    // Its Data Split's separate Test input: scored by the fit, so the card
    // must not say there is nothing to score.
    fitted.test_input = true;
    fitted.test_input_rows = 299;
    const AllRowsCard input_fit = BuildAllRowsCard(fitted);
    Check(input_fit.paragraph == "Fits the graph's Cox Model once on the 1,275 rows these folds used (781 events), through "
                                 "the graph's data steps. The graph's test rows, its separate Test input (299 rows), stay "
                                 "out of the fit and are scored by its C-index.",
          "a fitted graph with a Test input: " + input_fit.paragraph);
    Check(input_fit.rows == "1,275 \xC2\xB7 no validation part \xC2\xB7 test rows from the Test input (299) kept out",
          "its Rows row: " + input_fit.rows);

    // The fit's result lines.
    AllRowsFit fit;
    fit.ok = true;
    fit.rows = 1201;
    fit.events = 736;
    fit.test_rows = 299;
    fit.test_events = 183;
    fit.test_c_index = 0.7203;
    fit.test_c_index_text = "0.720";
    Check(AllRowsFittedLine(fit).text == "Fitted on all rows: 1,201 rows (736 events). C-index on the 299 test rows (183 "
                                         "events): 0.720." &&
              !AllRowsFittedLine(fit).failed,
          "the fitted line: " + AllRowsFittedLine(fit).text);
    AllRowsFit noted = fit;
    noted.note = "left out of the fit, one value in every row: 'flag' (coefficient 0)";
    Check(AllRowsFittedLine(noted).text == "Fitted on all rows: 1,201 rows (736 events). C-index on the 299 test rows (183 "
                                           "events): 0.720. Left out of the fit, one value in every row: 'flag' "
                                           "(coefficient 0).",
          "a column left out: " + AllRowsFittedLine(noted).text);
    AllRowsFit pairs = fit;
    pairs.test_c_index.reset();
    Check(Has(AllRowsFittedLine(pairs).text, "(183 events): no comparable pairs."),
          "no comparable pairs: " + AllRowsFittedLine(pairs).text);
    AllRowsFit untested = fit;
    untested.test_rows = 0;
    untested.test_c_index.reset();
    Check(AllRowsFittedLine(untested).text == "Fitted on all rows: 1,201 rows (736 events). The graph has no test rows to "
                                              "score.",
          "no test rows: " + AllRowsFittedLine(untested).text);
    AllRowsFit failed;
    failed.error = "the graph's split leaves no rows to fit on";
    Check(AllRowsFittedLine(failed).failed &&
              AllRowsFittedLine(failed).text == "Could not fit on all rows: the graph's split leaves no rows to fit on",
          "a failed fit: " + AllRowsFittedLine(failed).text);
    AllRowsFit cancelled;
    cancelled.cancelled = true;
    Check(!AllRowsFittedLine(cancelled).failed && AllRowsFittedLine(cancelled).text == "Fit on all rows cancelled.",
          "a cancelled fit");

    // The run stands for its own graph, and for that graph with the node Add
    // to the graph put in since; any other graph is a changed one.
    Check(!GraphChangedSinceRun("a1", "a1", ""), "the run's own graph is unchanged");
    Check(GraphChangedSinceRun("b2", "a1", ""), "another graph is a changed one");
    Check(!GraphChangedSinceRun("b2", "a1", "b2"), "the run's graph with the added node is unchanged");
    Check(!GraphChangedSinceRun("a1", "a1", "b2"), "and so is the run's graph once the node is taken out again");
    Check(GraphChangedSinceRun("c3", "a1", "b2"), "an edit after the node was added is a change");
    Check(!GraphChangedSinceRun("b2", "", ""), "a run whose graph is unknown never counts as changed");

    // Why the button is disabled, first reason first.
    CrossValidationOutcome series = o;
    series.time_series = true;
    Check(AllRowsBlocker(series, true, "Training is running", true) ==
              "A time series is cut in time order by its own split, and training on all rows marks the rows by the "
              "shared split rule: train it with Train",
          "a time series comes first: it never applies");
    Check(AllRowsBlocker(o, true, "Training is running", true) == "The graph changed since this run: run again first",
          "a changed graph comes next");
    Check(AllRowsBlocker(o, false, "Training is running", true) == "Training is running", "then the launch's reason");
    Check(AllRowsBlocker(o, false, "", true) == "It is fitting", "then a fit going");
    Check(AllRowsBlocker(o, false, "", false).empty(), "otherwise enabled");
}

// The other model steps of a graph that trains nothing (Random Forest,
// Gradient Boosting, a blend): their words, a classifier's folds without a
// loss, and the fit on all rows by accuracy or MAE.
void CheckFittedModels() {
    FittedModelStep forest;
    forest.node = 3;
    forest.name = "Forest";
    forest.model = "Random Forest";
    forest.kind = CrossValidationTarget::Classes;
    forest.target_column = "species";
    forest.members.push_back({3, "Forest", "Random Forest", CrossValidationTarget::Classes, "species", ""});
    FittedModelStep cox;
    cox.node = 1;
    cox.name = "Cox Model";
    cox.model = "Cox Model";
    cox.time_column = "duration";
    cox.event_column = "event";
    cox.members.push_back({1, "Cox Model", "Cox Model", CrossValidationTarget::TimeToEvent, "duration", "event"});
    FittedModelStep trees = cox;
    trees.node = trees.members.front().node = 2;
    trees.name = trees.members.front().name = "Trees";
    trees.model = trees.members.front().model = "Gradient Boosting";
    FittedModelStep blend = cox;
    blend.node = 5;
    blend.name = "Blend";
    blend.model = "Combine Predictions";
    blend.members.push_back(trees.members.front());

    // The view's opening sentence.
    Check(FittedFoldsSentence(cox) == "Fits the open graph's Cox Model once per fold on the other folds' rows, and scores the "
                                      "fold it did not see by the C-index of its risk. Nothing trains; the graph's own test "
                                      "rows stay out.",
          "a Cox Model's sentence, as it was: " + FittedFoldsSentence(cox));
    Check(Has(FittedFoldsSentence(trees), "Fits the open graph's Gradient Boosting once per fold") &&
              Has(FittedFoldsSentence(trees), "it did not see by the C-index of its risk."),
          "a risk of trees: " + FittedFoldsSentence(trees));
    Check(Has(FittedFoldsSentence(forest), "Fits the open graph's Random Forest once per fold") &&
              Has(FittedFoldsSentence(forest), "it did not see by the accuracy and macro F1 of its classes."),
          "classes: " + FittedFoldsSentence(forest));
    Check(Has(FittedFoldsSentence(blend), "Fits the open graph's model steps once per fold") &&
              Has(FittedFoldsSentence(blend), "the fold they did not see by the C-index of 'Blend'."),
          "a blend names its steps for the fit and its node for the score: " + FittedFoldsSentence(blend));
    FittedModelStep refused = forest;
    refused.refusal = "the answer of 'KNN' comes from a step that learns from every row";
    Check(FittedFoldsSentence(refused) == "The answer of 'KNN' comes from a step that learns from every row.",
          "an answer that cannot be scored says why: " + FittedFoldsSentence(refused));

    // A classifier's folds: no loss, so none in the chips, the table and the
    // CSV, no epochs, and the fold that stands apart goes by its accuracy.
    CrossValidationOutcome classes = PenguinsFolds();
    classes.fitted = true;
    classes.words = forest.Words();
    const double accuracy[] = {0.94, 0.95, 0.94, 0.95, 0.80};
    for (size_t k = 0; k < classes.runs.size(); ++k) {
        classes.runs[k].val.accuracy = accuracy[k];
        classes.runs[k].val.loss = 0.0;
    }
    const CrossValidationView v = BuildCrossValidationView(classes);
    Check(v.headline == "Accuracy 91.6% \xC2\xB1 6.5 over 5 folds" && v.pills.size() == 3 &&
              v.pills[0] == "macro F1 0.945 \xC2\xB1 0.017" && v.pills[1] == "range 80.0% .. 95.0%",
          "the headline and chips, no loss: " + v.headline);
    Check(v.headers == std::vector<std::string>{"Fold", "training rows", "validation rows", "accuracy", "macro F1"} &&
              v.rows[0].cells.size() == 5 && v.mean.cells.size() == 5 && v.mean.cells[3] == "91.6%",
          "the table has no loss column");
    Check(v.watch_column == 3 && v.rows[4].flagged && !v.rows[0].flagged &&
              v.note == "Fold 5's accuracy (80.0%) stands apart: its rows are harder to classify.",
          "a fold of low accuracy stands apart: " + v.note);
    const std::string csv = OutcomeCsv(classes);
    Check(csv.rfind("repeat,fold,share,train_rows,val_rows,val_accuracy,val_macro_f1,seconds\n", 0) == 0 && !Has(csv, "loss"),
          "the CSV has no loss and no epochs: " + csv.substr(0, 90));

    // Fit on all rows, by kind.
    const AllRowsCard card = BuildAllRowsCard(classes);
    Check(card.fitted && card.button_hint == "Fit the graph's Random Forest once on the rows these folds used, and score the "
                                             "graph's test rows by its accuracy and macro F1. Nothing is kept.",
          "a classifier's fit button: " + card.button_hint);
    Check(card.paragraph == "Fits the graph's Random Forest once on the 333 rows these folds used, through the graph's data "
                            "steps. The graph has no test rows, so there is no accuracy to score.",
          "a classifier's fit without test rows: " + card.paragraph);
    Check(Has(card.warning, "and the Random Forest's model file stay as they are."), "its warning: " + card.warning);
    classes.test_rows_left_out = 45;
    Check(Has(BuildAllRowsCard(classes).paragraph,
              "The graph's 45 test rows stay out of the fit and are scored by its accuracy and macro F1."),
          "a classifier's fit: " + BuildAllRowsCard(classes).paragraph);
    CrossValidationOutcome numbers = classes;
    numbers.kind = CrossValidationTarget::Numbers;
    numbers.words = trees.Words();
    Check(Has(BuildAllRowsCard(numbers).paragraph, "Fits the graph's Gradient Boosting once on the 333 rows") &&
              Has(BuildAllRowsCard(numbers).paragraph, "are scored by its MAE, RMSE and R\xC2\xB2."),
          "a number's fit: " + BuildAllRowsCard(numbers).paragraph);
    CrossValidationOutcome blended = TimeToEventFolds();
    blended.fitted = true;
    blended.words = blend.Words();
    const AllRowsCard blend_card = BuildAllRowsCard(blended);
    Check(blend_card.paragraph == "Fits the graph's model steps once on the 1,275 rows these folds used (781 events), through "
                                  "the graph's data steps. The graph's 225 test rows stay out of the fit and are scored by "
                                  "the C-index of 'Blend'.",
          "a blend's fit: " + blend_card.paragraph);
    Check(Has(blend_card.warning, "and the model steps' model files stay as they are."), "its warning: " + blend_card.warning);

    AllRowsFit fit;
    fit.ok = true;
    fit.kind = CrossValidationTarget::Classes;
    fit.words = forest.Words();
    fit.rows = 288;
    fit.test_rows = 45;
    fit.test.accuracy = 0.9111;
    fit.test.macro_f1 = 0.905;
    Check(AllRowsFittedLine(fit).text == "Fitted on all rows: 288 rows. Accuracy on the 45 test rows: 91.1%, macro F1 0.905.",
          "a classifier's fitted line: " + AllRowsFittedLine(fit).text);
    fit.kind = CrossValidationTarget::Numbers;
    fit.test.mae = 1.25;
    fit.test.rmse = 1.6;
    fit.test.r2 = 0.81;
    Check(AllRowsFittedLine(fit).text == "Fitted on all rows: 288 rows. MAE on the 45 test rows: 1.250, RMSE 1.600, R\xC2\xB2 0.810.",
          "a number's fitted line: " + AllRowsFittedLine(fit).text);
    fit.kind = CrossValidationTarget::TimeToEvent;
    fit.words = blend.Words();
    fit.events = 150;
    fit.test_events = 20;
    fit.test_c_index = 0.7203;
    fit.test_c_index_text = "0.720";
    Check(AllRowsFittedLine(fit).text == "Fitted on all rows: 288 rows (150 events). C-index of 'Blend' on the 45 test rows (20 "
                                         "events): 0.720.",
          "a blend's fitted line: " + AllRowsFittedLine(fit).text);

    // The node's settings line: whose class shares the folds keep.
    GraphTarget target;
    target.kind = CrossValidationTarget::Classes;
    target.fitted = forest;
    const CrossValidationSettings settings{};
    const auto line = [&] { return NodeSettingsLine("Cross-Validation", settings, target, false); };
    Check(Has(line(), "class shares kept if the rows hold a label column, seed 42"), "before the rows load: " + line());
    target.fold_events_column = "species";
    Check(Has(line(), "class shares kept, seed 42"), "the rows hold the target: " + line());
    target.fold_events_column = "kind";
    Check(Has(line(), "class shares kept by the Data Input's 'kind' (the data steps make 'species')"),
          "by the Data Input's own label: " + line());
    target.fold_events_column = "";
    Check(Has(line(), "class shares not kept (the data steps make 'species', and the Data Input's rows hold no label column of "
                      "their own)"),
          "no label in the rows: " + line());
    target.fitted.reset();
    target.fold_events_column.reset();
    Check(Has(line(), "class shares kept, seed 42"), "a graph that trains classes, as before: " + line());
}

}  // namespace

int main() {
    CheckCrossValidation();
    CheckLearningCurve();
    CheckRegression();
    CheckProgressAndShares();
    CheckTimeToEvent();
    CheckAllRows();
    CheckFittedModels();
    std::cout << "cross-validation presentation: headline, range and single test, standing-out fold, learning curve, regression, "
                 "progress, shares, time to event with repeats, filter, chips, strata, too few events, best val loss, "
                 "validation share, quoted csv, frozen columns, finished run, graph-bound results, train on all rows, fitted "
                 "classes, numbers and blends. OK\n";
    return 0;
}
