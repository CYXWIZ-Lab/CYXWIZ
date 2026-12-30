// What the screens say about what an RL run keeps of itself (core/rl_keeping_presentation): the dashboard's
// saved line, the best policy against the last one, the card for a run that was cut off, and the RL rows of
// Train > Resume a run... The main figures are the approved drawing's: PPO on HalfCheetah with 16 copies.

#include "../src/core/rl_keeping_presentation.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::rl_keeping;
using Run = rl::RLTrainingRun;
using State = Run::BestOrLast::State;

namespace {

int failures = 0;
void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
}
void Same(const std::string& got, const std::string& want) { Check(got == want, "got '" + got + "', want '" + want + "'"); }
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
bool Near(double a, double b) { return std::abs(a - b) < 1e-9; }

// A computer whose clock is UTC, and one two hours ahead of it
std::tm UtcClock(std::time_t t) {
    std::tm out{};
#ifdef _WIN32
    gmtime_s(&out, &t);
#else
    gmtime_r(&t, &out);
#endif
    return out;
}
std::tm TwoHoursAhead(std::time_t t) { return UtcClock(t + 7200); }

const float kNone = std::numeric_limits<float>::quiet_NaN();

// The drawing's run while it trains: saved a minute ago at update 136, best at update 131
RunFacts Training() {
    RunFacts f;
    f.learner = "PPO";
    f.training = true;
    f.save_minutes = 5;
    f.total_steps = 1024000;
    f.saved.on = true;
    f.saved.run_folder = "runs/ppo-1";
    f.saved.folder = "runs/ppo-1/steps-0000557056";
    f.saved.update = 136;
    f.saved.steps = 557056;
    f.saved.saved_utc = "2026-12-26T14:32:10Z";
    f.best = {131, 536576, 4812.0f};
    f.now = UtcTime("2026-12-26T14:33:20Z");
    return f;
}

// ... and at its end, with its two policies played on 100 starts
RunFacts Compared(double difference, double deviation = 1000.0) {
    RunFacts f = Training();
    f.training = false;
    f.end = End::Finished;
    f.saved.update = 250;
    f.saved.steps = 1024000;
    f.policies.two = true;
    f.policies.best = {131, 536576, 4812.0f};
    f.policies.last = {250, 1024000, 4302.0f};
    auto& c = f.compared;
    c.state = State::Done;
    c.played = c.total = 200;
    c.best = {131, 536576, 4790.0, 4000.0, 4600.0, 4800.0, 4900.0, 5000.0};
    c.last = {250, 1024000, 4215.0, 3000.0, 3900.0, 4200.0, 4500.0, 4950.0};
    c.difference = {100, difference, deviation};  // the last one's return less the best one's
    c.within_chance = std::abs(difference) <= 2.0 * deviation / 10.0;
    c.keeps_best = !c.within_chance && difference < 0.0;
    f.policies.keeps_best = c.keeps_best;
    return f;
}

// A run as its folder lists it: the drawing's, cut off at update 136 of 250
rl::RunCheckpointInfo Listed(const std::string& saved_utc = "2026-12-26T14:32:10Z") {
    rl::RunCheckpointInfo run;
    run.folder = std::filesystem::path("runs") / "ppo-1766758925000" / "steps-0000557056";
    run.run_id = "ppo-" + std::to_string(static_cast<long long>(UtcTime("2026-12-26T14:22:05Z")) * 1000);
    run.learner = "PPO";
    run.environment = "HalfCheetah";
    run.saved_utc = saved_utc;
    run.engine_version = "1.0.8";
    run.steps = 557056;
    run.total_steps = 1024000;
    run.update = 136;
    run.copies = 16;
    run.steps_per_update = 4096;
    run.mean_return = 4540.0f;
    run.best_update = 131;
    run.best_steps = 536576;
    run.best_mean_return = 4812.0f;
    run.seconds = 652.0;
    return run;
}

bool Always(const rl::RunCheckpointInfo&) { return true; }
bool Never(const rl::RunCheckpointInfo&) { return false; }

void CheckTimes() {
    Check(UtcTime("1970-01-01T00:00:00Z") == 0 && UtcTime("2000-01-01T00:00:00Z") == 946684800,
          "a checkpoint's time is read as UTC");
    // ... and one with an offset is not read as if it were
    for (const char* bad : {"", "yesterday", "2026-12-26 14:32:10", "2026-12-26T14:32:10", "2026-13-26T14:32:10Z",
                            "2026-12-00T14:32:10Z", "2026-12-26T14:32:10+01:00"})
        Check(UtcTime(bad) == static_cast<std::time_t>(-1), std::string("'") + bad + "' is not a time");
}

void CheckKeptLine() {
    // ---- While it trains
    KeptLine line = BuildKeptLine(Training());
    Same(line.saved, "Saved 1 minute ago, at update 136.");
    Same(line.best, "Best so far: 4812.0 at update 131.");
    Check(line.resumed.empty() && line.Shown() && line.saved_tone == Tone::Faint, "a new run says nothing of a resume");
    Same(line.save_now_label, "Save now");
    Check(line.save_now && line.save_now_enabled && Has(line.save_now_tooltip, "at the next update") &&
              Has(line.saved_tooltip, "steps-0000557056"),
          "Save now is offered while it trains, and the line says where the checkpoint is: " + line.saved_tooltip);
    {
        RunFacts f = Training();
        f.now = UtcTime("2026-12-26T14:32:40Z");
        Same(BuildKeptLine(f).saved, "Saved just now, at update 136.");
        f.now = UtcTime("2026-12-26T14:39:10Z");
        Same(BuildKeptLine(f).saved, "Saved 7 minutes ago, at update 136.");
        f.now = UtcTime("2026-12-26T16:40:00Z");
        Same(BuildKeptLine(f).saved, "Saved 2 hours ago, at update 136.");
        f.now = UtcTime("2026-12-27T15:00:00Z");
        Same(BuildKeptLine(f).saved, "Saved 1 day ago, at update 136.");
        // Each unit starts at its own first second
        for (const auto& [at, want] : std::vector<std::pair<const char*, const char*>>{
                 {"2026-12-26T14:33:09Z", "Saved just now, at update 136."},
                 {"2026-12-26T14:33:10Z", "Saved 1 minute ago, at update 136."},
                 {"2026-12-26T15:32:09Z", "Saved 59 minutes ago, at update 136."},
                 {"2026-12-26T15:32:10Z", "Saved 1 hour ago, at update 136."},
                 {"2026-12-27T14:32:09Z", "Saved 23 hours ago, at update 136."},
                 {"2026-12-27T14:32:10Z", "Saved 1 day ago, at update 136."}}) {
            f.now = UtcTime(at);
            Same(BuildKeptLine(f).saved, want);
        }
        // A clock set back, or a time that cannot be read: no guess
        f.now = UtcTime("2026-12-26T14:00:00Z");
        Same(BuildKeptLine(f).saved, "Saved at update 136.");
        f.saved.saved_utc = "some time";
        Same(BuildKeptLine(f).saved, "Saved at update 136.");
    }
    {
        RunFacts f = Training();
        f.saved.saving = true;
        line = BuildKeptLine(f);
        Check(line.save_now && !line.save_now_enabled, "Save now waits while a checkpoint is written");
        Same(line.save_now_tooltip, "A checkpoint is being written.");
        Same(line.save_now_label, "Saving...");
        Same(line.saved, "Saved 1 minute ago, at update 136.");
        // Asked for, and the update that writes it is still to come: the click shows
        f.saved.saving = false;
        f.saved.asked = true;
        line = BuildKeptLine(f);
        Check(line.save_now && !line.save_now_enabled, "Save now waits for the checkpoint it asked for");
        Same(line.save_now_tooltip, "A checkpoint is written at the next update.");
        Same(line.save_now_label, "Saves at the next update");
        f.by_steps = true;
        Same(BuildKeptLine(f).save_now_tooltip, "A checkpoint is written at the next report.");
        Same(BuildKeptLine(f).save_now_label, "Saves at the next report");
    }
    {
        // A paused run writes nothing until it is resumed: the words say when
        RunFacts f = Training();
        f.saved.asked = true;
        f.paused = true;
        line = BuildKeptLine(f);
        Same(line.save_now_label, "Saves once the run is resumed");
        Same(line.save_now_tooltip, "The run is paused: a checkpoint is written at the next update once it is resumed.");
        f.saved.asked = false;
        line = BuildKeptLine(f);
        Check(line.save_now && line.save_now_enabled, "Save now is offered on a paused run");
        Same(line.save_now_label, "Save now");
        Same(line.save_now_tooltip, "Writes a checkpoint at the next update, whatever the interval. The run is paused: "
                                    "that is once it is resumed.");
        f.by_steps = true;
        Check(Has(BuildKeptLine(f).save_now_tooltip, "at the next report, whatever the interval. The run is paused"),
              "a SAC, TD3 or DQN run names its report: " + BuildKeptLine(f).save_now_tooltip);
    }
    // ---- Before the first checkpoint
    {
        RunFacts f = Training();
        f.saved.folder.clear();
        f.best = {};
        line = BuildKeptLine(f);
        Same(line.saved, "Not saved yet: the first checkpoint is written after 5 minutes, or at Stop.");
        Check(line.best.empty() && line.save_now && Has(line.saved_tooltip, "ppo-1") && !Has(line.saved_tooltip, "steps-"),
              "before 100 episodes there is no best, and the line names the run's folder");
        f.save_minutes = 1;
        Same(BuildKeptLine(f).saved, "Not saved yet: the first checkpoint is written after 1 minute, or at Stop.");
        f.save_minutes = 0;
        Same(BuildKeptLine(f).saved, "Not saved yet: this run is saved at Stop and at its end.");
        f.saved.saving = true;
        Same(BuildKeptLine(f).saved, "Saving the first checkpoint...");
        f.saved.saving = false;
        f.training = false;
        f.end = End::Failed;
        Same(BuildKeptLine(f).saved, "Nothing was saved.");
    }
    // ---- A run that writes none
    {
        RunFacts f = Training();
        f.saved = {};
        line = BuildKeptLine(f);
        Same(line.saved, "This run writes no checkpoints: Keep resume checkpoints is 0 on the PPO node.");
        Check(!line.save_now && line.save_now_label.empty() && line.saved_tooltip.empty() && !line.best.empty(),
              "it has no Save now, and still a best");
    }
    // ---- A checkpoint that was not written
    {
        RunFacts f = Training();
        f.saved.update = 130;
        f.saved.error = "the disk is full";
        line = BuildKeptLine(f);
        Same(line.saved, "The last checkpoint was not written: the disk is full. The newest on disk is the one of update 130.");
        Check(line.saved_tone == Tone::Error, "that is an error");
        f.saved.folder.clear();
        f.saved.error = "The folder cannot be written.";
        Same(BuildKeptLine(f).saved, "The last checkpoint was not written: The folder cannot be written.");
    }
    // ---- SAC, TD3, DQN: a place in the run is a step
    {
        RunFacts f = Training();
        f.learner = "SAC";
        f.by_steps = true;
        f.saved.update = 30;
        f.saved.steps = 30000;
        f.best = {25, 25000, 912.44f};
        line = BuildKeptLine(f);
        Same(line.saved, "Saved 1 minute ago, at step 30,000.");
        Same(line.best, "Best so far: 912.4 at step 25,000.");
        Check(Has(line.save_now_tooltip, "at the next report"), "a SAC run is saved at a report");
        f.saved = {};
        Same(BuildKeptLine(f).saved, "This run writes no checkpoints: Keep resume checkpoints is 0 on the SAC node.");
    }
    // ---- After a resume: where it started, and the checkpoint it went on from until it writes its own
    {
        RunFacts f = Training();
        f.resumed = {true, 136, 557056, false, ""};
        line = BuildKeptLine(f);
        Same(line.resumed, "Resumed at update 137, with new episodes.");
        Same(line.saved, "Last saved at update 136.");
        Same(line.best, "Best so far: 4812.0 at update 131.");
        Check(Has(line.resumed_tooltip, "start new episodes") && line.resumed_note.empty() && line.save_now,
              "it says what starts again, and Save now stays");
        f.saved.update = 150;
        f.saved.steps = 614400;
        Same(BuildKeptLine(f).saved, "Saved 1 minute ago, at update 150.");
        f.resumed.same_copies = true;
        f.resumed.note = "steps-0000561152 could not be used (model/policy.cyxmodel is missing).";
        line = BuildKeptLine(f);
        Same(line.resumed, "Resumed at update 137, in the same episodes.");
        Check(Has(line.resumed_tooltip, "as if it had never stopped") && Has(line.resumed_note, "could not be used"),
              "the same episodes go on, and a checkpoint that could not be used is named");
        f.by_steps = true;
        f.resumed.same_copies = false;
        Same(BuildKeptLine(f).resumed, "Resumed at step 557,056, with new episodes.");
        // The checkpoint held the copies and they start anew all the same: the hover says why, once
        f.resumed.copies_note = "The copies were saved with MuJoCo 401 and this is MuJoCo 402";
        line = BuildKeptLine(f);
        Check(Has(line.resumed_tooltip, "each loses at most the one it was in. The copies were saved with MuJoCo 401 and "
                                        "this is MuJoCo 402."),
              "why saved copies start new episodes: " + line.resumed_tooltip);
        f.resumed.copies_note = "The lanes were repainted.";
        Check(Has(BuildKeptLine(f).resumed_tooltip, "it was in. The lanes were repainted.") &&
                  !Has(BuildKeptLine(f).resumed_tooltip, "repainted.."),
              "a reason that ends with a stop keeps one");
        f.resumed.same_copies = true;
        Check(!Has(BuildKeptLine(f).resumed_tooltip, "repainted"), "copies that go on have no such reason");
    }
    // ---- After the run
    {
        RunFacts f = Training();
        f.training = false;
        f.end = End::Finished;
        f.saved.update = 250;
        f.saved.steps = 1024000;
        f.best = {250, 1024000, 4812.0f};
        line = BuildKeptLine(f);
        Same(line.saved, "Saved at update 250.");
        Same(line.best, "Best: 4812.0 at update 250.");
        Check(!line.save_now, "a run that has ended has no Save now");
        f.policies.two = true;  // the choice between the two says where the best one is
        Check(BuildKeptLine(f).best.empty(), "with two policies the choice says where the best is");
    }
    // ---- Clear all... while the two policies are compared would take the Skip button and the choice with it
    {
        Check(BuildKeptLine(Training()).clear_blocked.empty(), "while it trains the header says why Clear all... waits");
        RunFacts f = Compared(-575.0);
        Check(BuildKeptLine(f).clear_blocked.empty(), "after the comparison Clear all... is offered");
        f.compared.state = State::Playing;
        Same(BuildKeptLine(f).clear_blocked,
             "The run's two policies are being compared: skip the comparison, or wait for its end, first.");
    }
}

void CheckComparison() {
    RunFacts f = Training();
    f.training = false;
    f.end = End::Finished;
    Check(!BuildComparison(f).shown, "nothing is compared before the run says so");
    f.compared.state = State::Playing;
    f.compared.played = 64;
    f.compared.total = 200;
    f.compared.best.update = 131;
    f.compared.best.steps = 536576;
    f.compared.last.update = 250;
    f.compared.last.steps = 1024000;
    Comparison c = BuildComparison(f);
    Check(c.shown && Near(c.progress, 0.32) && !c.skip_tooltip.empty(), "the comparison shows how far it is");
    Same(c.title, "Which policy to keep");
    Same(c.text, "Plays the best one (update 131) and the last one (update 250) on the same 100 starts, without exploration.");
    Same(c.count, "64 of 200 episodes");
    Same(c.skip, "Skip, keep the last");
    Check(!BuildChoice(f).shown, "the choice waits for the comparison");
    {
        // ... also once the run has its two policies
        RunFacts two = f;
        two.policies.two = true;
        two.policies.best = {131, 536576, 4812.0f};
        two.policies.last = {250, 1024000, 4302.0f};
        Check(!BuildChoice(two).shown, "the choice of a run with two policies waits for their comparison");
        // The bar stops at its end, and a comparison of no episodes is at its start
        two.compared.played = 300;
        Check(Near(BuildComparison(two).progress, 1.0), "the comparison's bar does not pass its end");
        two.compared.total = 0;
        Check(Near(BuildComparison(two).progress, 0.0), "a comparison of no episodes is at its start");
    }
    f.by_steps = true;
    f.compared.total = 2;
    f.compared.played = 0;
    c = BuildComparison(f);
    Same(c.text, "Plays the best one (step 536,576) and the last one (step 1,024,000) on the same 1 start, without exploration.");
    Same(c.count, "0 of 2 episodes");
    for (const State state : {State::None, State::Done, State::Skipped, State::Failed}) {
        f.compared.state = state;
        Check(!BuildComparison(f).shown, "a comparison that does not play is not shown as one");
    }
}

void CheckChoice() {
    // ---- The best one did better than chance allows: -575 against 200
    RunFacts f = Compared(-575.0);
    Choice choice = BuildChoice(f);
    Check(choice.shown && choice.rows.size() == 2, "after the comparison the two policies are offered");
    Same(choice.title, "The best policy is kept: it did better on the same 100 starts");
    Same(choice.difference, "Start by start the best policy made 575.0 more than the last one on average. Chance alone "
                            "explains up to 200.0.");
    Same(choice.note, "Play policy, Save policy... and Evaluate use the chosen one. The grey line holds the middle half "
                      "of the episodes, the mark their median.");
    if (choice.rows.size() == 2) {
        const Candidate& best = choice.rows[0];
        const Candidate& last = choice.rows[1];
        Check(best.best && !last.best && best.chosen && !last.chosen, "the best one's row is first, and chosen");
        Same(best.name, "Best");
        Same(best.where, "update 131, 536,576 steps");
        Same(best.value, "4790.0");
        Same(best.value_label, "mean return");
        Same(last.name, "Last");
        Same(last.where, "update 250, all 1,024,000 steps");  // the run trained every step of its Total steps
        Same(last.value, "4215.0");
        Same(best.tooltip, "The run's policy where its mean return over 100 training episodes was highest. Choose it "
                           "for Play policy, Save policy... and Evaluate.");
        Same(last.tooltip, "The run's policy at its end. Choose it for Play policy, Save policy... and Evaluate.");
        Check(choice.note_tone == Tone::Faint, "the note is plain help");
        // One bar for both: from 3,000, the lowest either made, to 5,000
        Check(best.has_range && Near(best.from, 0.8) && Near(best.to, 0.95) && Near(best.mark, 0.9) && last.has_range &&
                  Near(last.from, 0.45) && Near(last.to, 0.75) && Near(last.mark, 0.6),
              "each row's middle half and median lie on a bar the two share");
        Same(best.range_tooltip, "The middle half of its 100 episodes made 4600.0 to 4900.0, with a median of 4800.0. All "
                                 "of them: 4000.0 to 5000.0.");
    }
    // The user takes the other one, and the first one again
    f.policies.keeps_best = false;
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is chosen");
    Check(choice.rows.size() == 2 && !choice.rows[0].chosen && choice.rows[1].chosen, "the chosen row follows the user");

    // ---- Within chance: the last one, which trained longer
    f = Compared(-100.0);
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: on the same 100 starts the difference is within chance");
    Same(choice.difference, "Start by start the best policy made 100.0 more than the last one on average. Chance alone "
                            "explains up to 200.0.");
    Check(choice.rows.size() == 2 && choice.rows[1].chosen, "the last one is chosen");
    f.policies.keeps_best = true;
    Same(BuildChoice(f).title, "The best policy is chosen");

    // ---- The last one did better
    f = Compared(300.0);
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: it did better on the same 100 starts");
    Same(choice.difference, "Start by start the last policy made 300.0 more than the best one on average. Chance alone "
                            "explains up to 200.0.");
    // The bar the two share ends at the higher of the two highest: here the last one's 6,000
    f.compared.last = {250, 1024000, 5090.0, 4100.0, 4900.0, 5100.0, 5300.0, 6000.0};
    choice = BuildChoice(f);
    Check(choice.rows.size() == 2 && Near(choice.rows[0].from, 0.3) && Near(choice.rows[0].to, 0.45) &&
              Near(choice.rows[0].mark, 0.4) && Near(choice.rows[1].from, 0.45) && Near(choice.rows[1].to, 0.65) &&
              Near(choice.rows[1].mark, 0.55),
          "the shared bar reaches the last one's highest when that is the higher");
    f = Compared(0.0, 0.0);
    Same(BuildChoice(f).difference, "Start by start the two made the same on average.");
    // One start, and both made the same on it: no room on the bar
    f = Compared(0.0, 0.0);
    f.compared.difference.starts = 1;
    f.compared.best = {131, 536576, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0};
    f.compared.last = {250, 1024000, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0};
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: on the same 1 start the difference is within chance");
    Check(choice.rows.size() == 2 && Near(choice.rows[0].from, 0.0) && Near(choice.rows[0].to, 1.0) &&
              Near(choice.rows[0].mark, 0.5) && Has(choice.rows[0].range_tooltip, "its 1 episode made"),
          "returns that are all the same fill the bar");

    // ---- SAC: the rows are named by their steps
    f = Compared(-575.0);
    f.by_steps = true;
    choice = BuildChoice(f);
    Check(choice.rows.size() == 2, "a SAC run has the two rows too");
    if (choice.rows.size() == 2) Same(choice.rows[0].where, "536,576 steps");

    // ---- Not played: skipped, failed, a stopped run, a run that asks for none. The training's own means.
    f = Compared(-575.0);
    f.compared = {};
    f.compared.state = State::Skipped;
    f.compared.played = 64;
    f.compared.total = 200;
    f.policies.keeps_best = false;
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: the comparison was skipped");
    Same(choice.difference, "The comparison was skipped after 64 of 200 episodes: the mean returns are the ones in "
                            "training, where the best is the luckiest of many averages.");
    Same(choice.note, "Play policy, Save policy... and Evaluate use the chosen one.");
    Check(choice.rows.size() == 2 && !choice.rows[0].has_range && !choice.rows[1].has_range && choice.rows[1].chosen &&
              choice.difference_tone == Tone::Faint,
          "a comparison that did not finish shows no ranges");
    if (choice.rows.size() == 2) {
        Same(choice.rows[0].value, "4812.0");
        Same(choice.rows[0].value_label, "mean return in training");
        Same(choice.rows[1].value, "4302.0");
    }
    f.policies.keeps_best = true;
    Same(BuildChoice(f).title, "The best policy is chosen");
    f.policies.keeps_best = false;
    f.compared.state = State::Failed;
    f.compared.message = "The lane is closed";
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: the two could not be compared");
    Same(choice.difference, "The two could not be compared: The lane is closed.");
    Check(choice.difference_tone == Tone::Caution, "a comparison that failed is a caution");
    f.compared = {};
    f.end = End::Stopped;
    choice = BuildChoice(f);
    Same(choice.title, "The last policy is kept: the two were not compared");
    Check(Has(choice.difference, "A stopped run does not compare the two: the mean returns are the ones in training"),
          "a stopped run says why it compared nothing: " + choice.difference);
    f.end = End::Failed;
    Check(Has(BuildChoice(f).difference, "A run that failed does not compare the two: "), "and so does a failed one");
    f.end = End::Finished;
    f.learner = "TD3";
    Check(Has(BuildChoice(f).difference, "Compare best and last is off on the TD3 node: "),
          "a run that asked for no comparison names the setting");
    // A mean that training never had (fewer than 100 episodes) is a dash
    f.policies.last.mean_return = kNone;
    choice = BuildChoice(f);
    if (choice.rows.size() == 2) Same(choice.rows[1].value, "\xE2\x80\x94");

    // ---- A run that ended before its Total steps (a Stop, a return to stop at), or whose total is not known
    f = Compared(-575.0);
    f.total_steps = 2048000;
    if (BuildChoice(f).rows.size() == 2) Same(BuildChoice(f).rows[1].where, "update 250, 1,024,000 steps");
    f.total_steps = 0;
    if (BuildChoice(f).rows.size() == 2) Same(BuildChoice(f).rows[1].where, "update 250, 1,024,000 steps");
    f = Compared(-575.0);
    f.by_steps = true;
    if (BuildChoice(f).rows.size() == 2) {
        Same(BuildChoice(f).rows[0].where, "536,576 steps");
        Same(BuildChoice(f).rows[1].where, "all 1,024,000 steps");
    }

    // ---- A policy loaded since (File > Load policy..., a cut-off run's) is the one in use
    f = Compared(-575.0);
    f.other_policy = "walker.cyxmodel";
    choice = BuildChoice(f);
    Check(choice.shown && choice.rows.size() == 2 && !choice.rows[0].chosen && !choice.rows[1].chosen,
          "with another policy in use neither row is the chosen one");
    Same(choice.title, "The best policy is kept: it did better on the same 100 starts");
    Same(choice.note, "Play policy, Save policy... and Evaluate now use walker.cyxmodel, which was loaded since. Choose "
                      "Best or Last to use this run's policy again. The grey line holds the middle half of the "
                      "episodes, the mark their median.");
    Check(choice.note_tone == Tone::Caution, "and the note is a caution");

    // ---- Nothing to choose
    f = Compared(-575.0);
    f.policies.two = false;
    Check(!BuildChoice(f).shown, "a run with one policy offers no choice");
    f = Compared(-575.0);
    f.training = true;
    Check(!BuildChoice(f).shown, "nor does a run that trains");
}

void CheckCutOff() {
    const std::time_t now = UtcTime("2026-12-26T15:00:00Z");
    CutOff card = BuildCutOff({Listed()}, Always, now, UtcClock);
    Check(card.shown, "the graph's last run, cut off, is offered");
    Same(card.pill, "Cut off");
    Same(card.title, "The last run of this graph did not end");
    Same(card.line, "PPO on HalfCheetah \xC3\x97 16, saved today at 14:32: update 136 of 250, 557,056 steps, mean return 4540.0.");
    Check(card.run_folder == Listed().folder.parent_path() && card.checkpoint == Listed().folder &&
              card.policy == Listed().folder / "model/policy.cyxmodel",
          "it names the run's folder, its checkpoint and the policy file");
    Check(Has(card.resume_tooltip, "start new episodes") && !Has(card.play_tooltip, "untrained") &&
              !card.others_tooltip.empty() && Has(card.not_now_tooltip, "Resume a run"),
          "each action says what it does");
    Same(card.resume, "Resume");
    Same(card.play, "Play its policy");
    Same(card.others, "Other runs...");
    Same(card.not_now, "Not now");

    // The time is the computer's own
    Same(BuildCutOff({Listed()}, Always, now, TwoHoursAhead).line,
         "PPO on HalfCheetah \xC3\x97 16, saved today at 16:32: update 136 of 250, 557,056 steps, mean return 4540.0.");
    Check(Has(BuildCutOff({Listed("2026-12-25T20:11:00Z")}, Always, now, UtcClock).line, ", saved yesterday at 20:11: "),
          "a run of the day before says yesterday");
    Check(Has(BuildCutOff({Listed("2026-12-24T09:40:00Z")}, Always, now, UtcClock).line, ", saved on 24 Dec at 09:40: "),
          "an older one its day");
    Check(Has(BuildCutOff({Listed("2025-12-24T09:40:00Z")}, Always, now, UtcClock).line, ", saved on 24 Dec 2025 at 09:40: "),
          "and its year when it is another");
    // Late in the evening two hours ahead it is the next day already
    Check(Has(BuildCutOff({Listed("2026-12-26T22:30:00Z")}, Always, UtcTime("2026-12-26T23:00:00Z"), TwoHoursAhead).line,
              ", saved today at 00:30: "),
          "today is the computer's day");
    {
        // A total that is no whole number of updates: the update that passes it is a whole one
        rl::RunCheckpointInfo run = Listed();
        run.total_steps = 1000000;
        Check(Has(BuildCutOff({run}, Always, now, UtcClock).line, ": update 136 of 245, 557,056 steps, "),
              "a run's updates are counted up to the one that passes its total steps");
    }
    {
        rl::RunCheckpointInfo run = Listed("not a time");
        run.mean_return = kNone;
        run.steps_per_update = 0;
        run.same_copies = true;
        card = BuildCutOff({run}, Always, now, UtcClock);
        Same(card.line, "PPO on HalfCheetah \xC3\x97 16: update 136, 557,056 steps.");
        Check(Has(card.resume_tooltip, "and so do the environment's copies"), "copies that were saved go on");
    }
    // SAC: by its steps, and a run saved before it learned
    {
        rl::RunCheckpointInfo run = Listed();
        run.learner = "SAC";
        run.environment = "Pendulum";
        run.copies = 1;
        run.steps = 5000;
        run.total_steps = 20000;
        run.steps_per_update = 0;
        run.learning_starts = 10000;
        run.mean_return = kNone;
        card = BuildCutOff({run}, Always, now, UtcClock);
        Same(card.line, "SAC on Pendulum \xC3\x97 1, saved today at 14:32: 5,000 of 20,000 steps.");
        Check(Has(card.play_tooltip, "had not started to learn") && Has(card.play_tooltip, "its first 10,000 steps are random actions"),
              "a run saved before it learned says that its policy is untrained: " + card.play_tooltip);
        run.steps = 10000;  // its last random step: nothing was learned from it yet
        Check(Has(BuildCutOff({run}, Always, now, UtcClock).play_tooltip, "had not started to learn"),
              "nor has a run saved at its last random step learned");
        run.steps = 10001;
        Check(!Has(BuildCutOff({run}, Always, now, UtcClock).play_tooltip, "untrained"), "one that learned does not");
    }
    // A PPO run saved before its first update has not learned either
    {
        rl::RunCheckpointInfo run = Listed();
        run.update = 0;
        run.steps = 0;
        const std::string play = BuildCutOff({run}, Always, now, UtcClock).play_tooltip;
        Check(Has(play, "saved before its first update, so that policy is the untrained one") && !Has(play, "random actions"),
              "nor has a PPO run before an update: " + play);
    }

    // ---- Which run is the graph's last one
    rl::RunCheckpointInfo newer = Listed("2026-12-26T14:50:00Z"), older = Listed("2026-12-26T14:32:10Z");
    newer.folder = std::filesystem::path("runs") / "ppo-2" / "steps-0000004096";
    newer.ended = "finished";
    Check(!BuildCutOff({newer, older}, Always, now, UtcClock).shown, "a later run of the graph that ended is its last one");
    // ... but not a later run of another graph
    const auto only_older = [](const rl::RunCheckpointInfo& run) { return run.saved_utc == "2026-12-26T14:32:10Z"; };
    card = BuildCutOff({newer, older}, only_older, now, UtcClock);
    Check(card.shown && card.checkpoint == older.folder, "a later run of another graph is passed over");
    for (const char* ended : {"finished", "stopped", "failed"}) {
        rl::RunCheckpointInfo run = Listed();
        run.ended = ended;
        Check(!BuildCutOff({run}, Always, now, UtcClock).shown, std::string("a run that ") + ended + " is not offered");
    }
    {
        rl::RunCheckpointInfo run = Listed();
        run.training = true;
        Check(!BuildCutOff({run}, Always, now, UtcClock).shown, "a run that trains now was not cut off");
    }
    Check(!BuildCutOff({}, Always, now, UtcClock).shown && !BuildCutOff({Listed()}, Never, now, UtcClock).shown &&
              !BuildCutOff({Listed()}, nullptr, now, UtcClock).shown,
          "no run of this graph: no card");
}

void CheckResumeRuns() {
    // The drawing's three rows: cut off at update 136, at its end, and another graph's
    rl::RunCheckpointInfo cut = Listed();
    rl::RunCheckpointInfo ended = Listed("2026-12-25T20:30:00Z");
    ended.folder = std::filesystem::path("runs") / "ppo-b" / "steps-0001024000";
    ended.run_id = "ppo-" + std::to_string(static_cast<long long>(UtcTime("2026-12-25T20:11:00Z")) * 1000);
    ended.steps = 1024000;
    ended.update = 250;
    ended.ended = "finished";
    ended.kept = "best";
    rl::RunCheckpointInfo other = Listed("2026-12-24T09:45:00Z");
    other.folder = std::filesystem::path("runs") / "ppo-c" / "steps-0000278528";
    other.run_id = "ppo-" + std::to_string(static_cast<long long>(UtcTime("2026-12-24T09:40:00Z")) * 1000) + "-2";
    other.steps = 278528;
    other.update = 68;
    other.ended = "stopped";

    GraphNow now;
    now.compiles = true;
    now.total_steps = 1024000;
    now.fits = [](const rl::RunCheckpointInfo& run) { return run.update != 68; };
    now.resume_problem = [](const rl::RunCheckpointInfo& run) -> std::string {
        if (run.update == 68)
            return "The graph is not the one this run was trained with: the policy network's layer 2 units: '64' in the "
                   "saved run, '128' now.";
        if (run.steps >= 1024000) return "This run trained all its steps. Raise Total steps on the PPO node to train it further.";
        return {};
    };
    const std::filesystem::path folder = "runs";
    ResumeRunList list = BuildResumeRunList(folder, {cut, ended, other}, now, UtcClock);
    Check(list.rows.size() == 3 && list.folder == folder, "one row for each run");
    Same(list.heading, "Resume checkpoints the runs of this graph kept, in runs");
    if (list.rows.size() == 3) {
        const ResumeRunRow& first = list.rows[0];
        Same(first.run, "HalfCheetah PPO, 26 Dec 14:22");
        Same(first.checkpoint, "steps-0000557056");
        Same(first.continues_at, "update 137, 557,056 steps");
        Same(first.saved, "2026-12-26 14:32");
        Same(first.status, "New episodes");
        Same(first.line, "HalfCheetah PPO, 26 Dec 14:22 continues at update 137 and trains to 1,024,000 steps. Its 16 "
                         "copies start new episodes, so each loses at most the one it was in.");
        Check(first.can_resume && !first.exact && !first.caution && first.refusal.empty() &&
                  first.path == cut.folder.parent_path() && first.graph_file == cut.folder / "graph.cyxgraph" &&
                  Has(first.status_tooltip, "start new episodes"),
              "a run that was cut off goes on with new episodes; its row is the run's folder and names its graph");

        const ResumeRunRow& second = list.rows[1];
        Same(second.run, "HalfCheetah PPO, 25 Dec 20:11");
        Same(second.continues_at, "its end, 1,024,000 steps");
        Same(second.status, "Raise Total steps");
        Same(second.line, "This run trained all its steps. Raise Total steps on the PPO node to train it further.");
        Same(second.status_tooltip, second.line);
        Same(second.refusal, "This run trained all its steps. Raise Total steps on the PPO node to train it further");
        Check(!second.can_resume && second.caution && !second.exact, "a run at its end waits for more steps: a caution");

        const ResumeRunRow& third = list.rows[2];
        Same(third.run, "HalfCheetah PPO, 24 Dec 09:40");
        Same(third.continues_at, "update 69, 278,528 steps");
        Same(third.status, "Can't resume");
        Same(third.line, "The graph is not the one this run was trained with: the policy network's layer 2 units: '64' in "
                         "the saved run, '128' now.");
        Check(!third.can_resume && !third.caution, "another graph's run cannot go on: an error");

        // Details: every fact of the run, empty ones left out
        const auto detail = [](const ResumeRunRow& row, const std::string& label) {
            for (const auto& [key, value] : row.details)
                if (key == label) return value;
            return std::string("(none)");
        };
        Same(detail(first, "Checkpoint"), "steps-0000557056");
        Check(Has(detail(first, "Folder"), "ppo-1766758925000") && !Has(detail(first, "Folder"), "steps-"), "the run's folder");
        Same(detail(first, "Saved (UTC)"), "2026-12-26 14:32");
        Same(detail(first, "Steps"), "557,056 of 1,024,000");
        Same(detail(first, "Mean return"), "4540.0");
        Same(detail(first, "Best so far"), "4812.0 at update 131");
        Same(detail(first, "Trained for"), "10 m 52 s");
        Same(detail(first, "Copies"), "16");
        Same(detail(first, "Ended"), "Cut off: the run did not say how it ended");
        Same(detail(first, "Kept"), "(none)");
        Check(Has(detail(first, "Policy file"), "policy.cyxmodel") && Has(detail(first, "Policy file"), "model"),
              "the last policy's file: " + detail(first, "Policy file"));
        Same(detail(first, "CyxWiz"), "1.0.8");
        Same(detail(second, "Ended"), "Finished");
        Same(detail(second, "Kept"), "The best policy");
        Check(Has(detail(second, "Policy file"), "best"), "the kept policy's file: " + detail(second, "Policy file"));
        Same(detail(third, "Ended"), "Stopped");
    }

    // ---- The other states of a row
    {
        rl::RunCheckpointInfo run = Listed();
        run.same_copies = true;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        Check(list.rows.size() == 1 && list.rows[0].exact && list.rows[0].can_resume, "copies that were saved go on exactly");
        if (list.rows.size() == 1) {
            Same(list.rows[0].status, "Exact");
            Same(list.rows[0].line, "HalfCheetah PPO, 26 Dec 14:22 continues at update 137 and trains to 1,024,000 steps. "
                                    "Its 16 copies go on in the middle of their episodes: the run continues as if it had "
                                    "never stopped.");
        }
        run.copies = 1;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        if (list.rows.size() == 1) Check(Has(list.rows[0].line, "Its copy goes on in the middle of its episode: "), list.rows[0].line);
        run.same_copies = false;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        if (list.rows.size() == 1)
            Check(Has(list.rows[0].line, "Its copy starts a new episode, so it loses at most the one it was in."), list.rows[0].line);
    }
    {
        rl::RunCheckpointInfo run = Listed();
        run.training = true;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        Check(list.rows.size() == 1 && !list.rows[0].can_resume && list.rows[0].caution, "a run that trains now waits");
        if (list.rows.size() == 1) {
            Same(list.rows[0].status, "Training now");
            Same(list.rows[0].line, "This run is training now, in this CyxWiz or another one: stop it there first.");
            Check(Has(list.rows[0].details.empty() ? std::string() : list.rows[0].details.back().first, "CyxWiz"), "its details stay");
        }
    }
    {
        // A run that failed goes on, and says that it may fail again
        rl::RunCheckpointInfo run = Listed();
        run.ended = "failed";
        run.ended_message = "The gradient became NaN/inf at update 137; the networks stay as they were after update 136.";
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        Check(list.rows.size() == 1 && list.rows[0].can_resume, "a run that failed can go on");
        if (list.rows.size() == 1) {
            Check(Has(list.rows[0].line, " It ended on a failure (The gradient became NaN/inf at update 137; the networks stay as "
                                         "they were after update 136): with the same settings it may fail the same way."),
                  list.rows[0].line);
            bool said = false;
            for (const auto& [key, value] : list.rows[0].details) said |= key == "Ended" && Has(value, "Failed: The gradient became");
            Check(said, "its details say why it failed");
        }
        // One that holds its copies starts new episodes all the same: with them it is the same run again
        run.same_copies = true;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        Check(list.rows.size() == 1 && list.rows[0].can_resume && !list.rows[0].exact, "a run that failed does not go on exactly");
        if (list.rows.size() == 1) {
            Same(list.rows[0].status, "New episodes");
            Check(Has(list.rows[0].line, "Its 16 copies start new episodes: with the saved ones the run would fail again at "
                                         "the same step. It ended on a failure (The gradient became"),
                  list.rows[0].line);
            Check(Has(list.rows[0].status_tooltip, "start new episodes"), "and its hover says what starts again");
        }
        run.copies = 1;
        list = BuildResumeRunList(folder, {run}, now, UtcClock);
        if (list.rows.size() == 1)
            Check(Has(list.rows[0].line, "Its copy starts a new episode: with the saved one the run would fail again at the "
                                         "same step."),
                  list.rows[0].line);
    }
    {
        // A graph that does not compile: nothing can go on
        GraphNow broken;
        broken.problem = "The graph on the canvas does not compile: the Policy Head has no input";
        list = BuildResumeRunList(folder, {Listed()}, broken, UtcClock);
        Check(list.rows.size() == 1 && !list.rows[0].can_resume && !list.rows[0].caution, "a graph that does not compile goes on with nothing");
        if (list.rows.size() == 1) {
            Same(list.rows[0].status, "Can't resume");
            Same(list.rows[0].line, "The graph on the canvas does not compile: the Policy Head has no input.");
        }
        list = BuildResumeRunList(folder, {Listed()}, GraphNow{}, UtcClock);
        if (list.rows.size() == 1) Same(list.rows[0].line, "The graph on the canvas is not an RL graph that compiles.");
    }
    {
        // SAC: its place is a step; a run folder that is not named by a time keeps its name
        rl::RunCheckpointInfo run = Listed();
        run.learner = "SAC";
        run.run_id = "mine";
        run.folder = std::filesystem::path("runs") / "mine" / "steps-0000005000";
        run.steps = 5000;
        run.total_steps = 20000;
        run.update = 5;
        run.best_update = 4;
        run.best_steps = 4000;
        GraphNow sac = now;
        sac.total_steps = 30000;
        sac.resume_problem = [](const rl::RunCheckpointInfo&) { return std::string(); };
        list = BuildResumeRunList(folder, {run}, sac, UtcClock);
        Check(list.rows.size() == 1, "a SAC run has a row");
        if (list.rows.size() == 1) {
            Same(list.rows[0].run, "mine");
            Same(list.rows[0].continues_at, "step 5,000");
            Same(list.rows[0].line, "mine continues at step 5,000 and trains to 30,000 steps. Its 16 copies start new "
                                    "episodes, so each loses at most the one it was in.");
            bool best = false;
            for (const auto& [key, value] : list.rows[0].details) best |= key == "Best so far" && value == "4812.0 at step 4,000";
            Check(best, "its best is named by its step");
        }
        // The run's own total decides "its end", whatever the graph trains now
        run.steps = 20000;
        list = BuildResumeRunList(folder, {run}, sac, UtcClock);
        if (list.rows.size() == 1) Same(list.rows[0].continues_at, "its end, 20,000 steps");
        // ... but not when a Stop cut a training call, which is finished first
        run.call_cut = true;
        list = BuildResumeRunList(folder, {run}, sac, UtcClock);
        if (list.rows.size() == 1) Same(list.rows[0].continues_at, "step 20,000");
    }
    Same(RunName(Listed(), TwoHoursAhead), "HalfCheetah PPO, 26 Dec 16:22");

    // ---- No run
    list = BuildResumeRunList(folder, {}, now, UtcClock);
    Check(list.rows.empty() && Has(list.empty_text, "No RL run in runs kept a checkpoint.") &&
              Has(list.empty_text, "Keep resume checkpoints at 0"),
          "an empty folder says how a run comes to have a checkpoint: " + list.empty_text);

    // ---- A folder whose runs cannot be listed says so, with the reason
    const ResumeRunList unlisted = UnlistedResumeRuns(folder, "Access is denied");
    Check(unlisted.rows.empty() && unlisted.folder == folder, "a folder that cannot be listed has no row, and is named");
    Same(unlisted.heading, list.heading);
    Same(unlisted.empty_text, "The runs in this folder could not be listed: Access is denied.");
}

}  // namespace

int main() {
    CheckTimes();
    CheckKeptLine();
    CheckComparison();
    CheckChoice();
    CheckCutOff();
    CheckResumeRuns();
    if (failures) {
        std::printf("test_rl_keeping_presentation: %d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_rl_keeping_presentation: all checks passed\n");
    return EXIT_SUCCESS;
}
