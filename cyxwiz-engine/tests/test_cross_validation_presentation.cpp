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

#include "../src/core/cross_validation_presentation.h"
#include "../src/core/test_executor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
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

}  // namespace

int main() {
    CheckCrossValidation();
    CheckLearningCurve();
    CheckRegression();
    CheckProgressAndShares();
    CheckTimeToEvent();
    std::cout << "cross-validation presentation: headline, range and single test, standing-out fold, learning curve, regression, "
                 "progress, shares, time to event with repeats, filter, chips, strata, too few events, best val loss, "
                 "validation share, quoted csv, frozen columns, finished run, graph-bound results. OK\n";
    return 0;
}
