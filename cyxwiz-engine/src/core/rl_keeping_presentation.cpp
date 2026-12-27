#include "rl_keeping_presentation.h"

#include "path_text.h"
#include "rl_playback_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace cyxwiz::rl_keeping {

namespace {

constexpr const char* kTimes = " \xC3\x97 ";
constexpr const char* kDash = "\xE2\x80\x94";
constexpr const char* kMonths[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};

std::string Thousands(int64_t n) {
    std::string digits = std::to_string(n < 0 ? -n : n);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return n < 0 ? "-" + digits : digits;
}

// A return as the dashboard's cards write it: one decimal
std::string Return(double value) {
    if (!std::isfinite(value)) return kDash;
    char text[64];
    std::snprintf(text, sizeof(text), "%.1f", value);
    return text;
}

std::string TwoDigits(int value) {
    char text[16];
    std::snprintf(text, sizeof(text), "%02d", value);
    return text;
}

// "1 minute", "5 minutes"
std::string Count(int64_t n, const char* one, const char* many) { return Thousands(n) + " " + (n == 1 ? one : many); }

// "just now", "1 minute ago", "3 hours ago"
std::string Ago(int64_t seconds) {
    if (seconds < 60) return "just now";
    if (seconds < 3600) return Count(seconds / 60, "minute", "minutes") + " ago";
    if (seconds < 86400) return Count(seconds / 3600, "hour", "hours") + " ago";
    return Count(seconds / 86400, "day", "days") + " ago";
}

// Where a run is: PPO's "update 131", a SAC, TD3 or DQN run's "step 30,000"
std::string At(const RunFacts& f, int update, int64_t steps) { return rl_playback::NetworksAt(update, steps, f.by_steps); }

std::string WithStop(std::string text) {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n')) text.pop_back();
    if (!text.empty() && text.back() != '.' && text.back() != '!' && text.back() != '?') text += '.';
    return text;
}

std::string WithoutStop(std::string text) {
    while (!text.empty() && (text.back() == '.' || text.back() == ' ')) text.pop_back();
    return text;
}

// "14:32"
std::string Clock(const std::tm& tm) { return TwoDigits(tm.tm_hour) + ":" + TwoDigits(tm.tm_min); }
// "26 Dec"
std::string Day(const std::tm& tm) {
    return std::to_string(tm.tm_mday) + " " + kMonths[std::clamp(tm.tm_mon, 0, 11)];
}

// "today at 14:32", "yesterday at 14:32", "on 24 Dec at 09:40", "on 24 Dec 2025 at 09:40"
std::string When(std::time_t saved, std::time_t now, LocalTime local) {
    const std::tm at = local(saved), today = local(now), yesterday = local(now - 86400);
    const auto same_day = [&at](const std::tm& other) {
        return at.tm_year == other.tm_year && at.tm_mon == other.tm_mon && at.tm_mday == other.tm_mday;
    };
    if (same_day(today)) return "today at " + Clock(at);
    if (same_day(yesterday)) return "yesterday at " + Clock(at);
    return "on " + Day(at) + (at.tm_year == today.tm_year ? "" : " " + std::to_string(at.tm_year + 1900)) + " at " + Clock(at);
}

// A run's reports are named by their steps: SAC, TD3 and DQN
bool BySteps(const rl::RunCheckpointInfo& run) { return run.learner != "PPO"; }

// It has learned: a PPO run after an update, another after its random steps
bool HasLearned(const rl::RunCheckpointInfo& run) {
    return BySteps(run) ? run.steps > run.learning_starts : run.update > 0;
}

// "its 16 copies", "its copy"
std::string Copies(int copies) { return copies == 1 ? std::string("copy") : std::to_string(copies) + " copies"; }

}  // namespace

std::tm SystemLocalTime(std::time_t utc) {
    std::tm out{};
#ifdef _WIN32
    localtime_s(&out, &utc);
#else
    localtime_r(&utc, &out);
#endif
    return out;
}

std::time_t UtcTime(const std::string& text) {
    std::tm tm{};
    int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
    char z = 0;
    if (std::sscanf(text.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d%c", &year, &month, &day, &hour, &minute, &second, &z) != 7 ||
        z != 'Z' || month < 1 || month > 12 || day < 1 || day > 31)
        return static_cast<std::time_t>(-1);
    tm.tm_year = year - 1900;
    tm.tm_mon = month - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min = minute;
    tm.tm_sec = second;
#ifdef _WIN32
    return _mkgmtime(&tm);
#else
    return timegm(&tm);
#endif
}

// ---------------------------------------------------------------- the run on the dashboard

KeptLine BuildKeptLine(const RunFacts& f) {
    KeptLine line;
    if (f.resumed.resumed) {
        // A PPO run goes on with the update after its checkpoint's; the others from the step they were at
        line.resumed = "Resumed at " + At(f, f.resumed.update + 1, f.resumed.steps) +
                       (f.resumed.same_copies ? ", in the same episodes." : ", with new episodes.");
        line.resumed_tooltip =
            f.resumed.same_copies
                ? "The networks, optimizers, running averages, random numbers and the environment's copies go on as "
                  "they were: the run continues as if it had never stopped."
                : "The networks, optimizers, running averages and random numbers go on as they were. The environment's "
                  "copies start new episodes: each loses at most the one it was in.";
        // The checkpoint held the copies, and they start anew all the same: why
        if (!f.resumed.same_copies && !f.resumed.copies_note.empty())
            line.resumed_tooltip += " " + WithStop(f.resumed.copies_note);
        line.resumed_note = f.resumed.note;
    }

    const bool has_checkpoint = !f.saved.folder.empty();
    const std::string at = has_checkpoint ? At(f, f.saved.update, f.saved.steps) : std::string();
    if (!f.saved.on) {
        line.saved = "This run writes no checkpoints: Keep resume checkpoints is 0 on the " + f.learner + " node.";
    } else if (!f.saved.error.empty()) {
        line.saved = "The last checkpoint was not written: " + WithStop(f.saved.error);
        if (has_checkpoint) line.saved += " The newest on disk is the one of " + at + ".";
        line.saved_tone = Tone::Error;
    } else if (!has_checkpoint) {
        line.saved = f.saved.saving      ? std::string("Saving the first checkpoint...")
                     : !f.training       ? std::string("Nothing was saved.")
                     : f.save_minutes > 0 ? "Not saved yet: the first checkpoint is written after " +
                                                Count(f.save_minutes, "minute", "minutes") + ", or at Stop."
                                          : std::string("Not saved yet: this run is saved at Stop and at its end.");
    } else if (f.resumed.resumed && f.saved.steps == f.resumed.steps) {
        line.saved = "Last saved at " + at + ".";  // the checkpoint it went on from
    } else {
        const std::time_t saved = UtcTime(f.saved.saved_utc);
        const bool ago = f.training && saved != static_cast<std::time_t>(-1) && f.now >= saved;
        line.saved = ago ? "Saved " + Ago(static_cast<int64_t>(f.now - saved)) + ", at " + at + "."
                         : "Saved at " + at + ".";
    }
    if (f.saved.on) {
        line.saved_tooltip = has_checkpoint ? "The checkpoint: " + PathText(f.saved.folder)
                                            : f.saved.run_folder.empty() ? std::string()
                                                                         : "The run's folder: " + PathText(f.saved.run_folder);
    }

    // After the run the choice between the two policies says where the best one is
    if (f.best.update > 0 && !f.policies.two)
        line.best = std::string(f.end == End::None ? "Best so far: " : "Best: ") + Return(f.best.mean_return) + " at " +
                    At(f, f.best.update, f.best.steps) + ".";

    line.save_now = f.training && f.saved.on;
    line.save_now_enabled = line.save_now && !f.saved.saving && !f.saved.asked;
    if (line.save_now) {
        const std::string next = std::string("the next ") + (f.by_steps ? "report" : "update");
        // A paused run writes nothing: that update or report comes once it is resumed
        if (f.saved.asked) {
            line.save_now_label = f.paused ? std::string("Saves once the run is resumed") : "Saves at " + next;
            line.save_now_tooltip = f.paused ? "The run is paused: a checkpoint is written at " + next + " once it is resumed."
                                             : "A checkpoint is written at " + next + ".";
        } else if (f.saved.saving) {
            line.save_now_label = "Saving...";
            line.save_now_tooltip = "A checkpoint is being written.";
        } else {
            line.save_now_label = "Save now";
            line.save_now_tooltip = "Writes a checkpoint at " + next + ", whatever the interval. " +
                                    (f.paused ? "The run is paused: that is once it is resumed." : "The training is not held up.");
        }
    }
    // Clear all... would take the comparison's card, its Skip and the choice after it
    if (f.compared.state == rl::RLTrainingRun::BestOrLast::State::Playing)
        line.clear_blocked = "The run's two policies are being compared: skip the comparison, or wait for its end, first.";
    return line;
}

Comparison BuildComparison(const RunFacts& f) {
    Comparison c;
    using State = rl::RLTrainingRun::BestOrLast::State;
    if (f.compared.state != State::Playing) return c;
    const int starts = f.compared.total / 2;
    c.shown = true;
    c.title = "Which policy to keep";
    c.text = "Plays the best one (" + At(f, f.compared.best.update, f.compared.best.steps) + ") and the last one (" +
             At(f, f.compared.last.update, f.compared.last.steps) + ") on the same " + Count(starts, "start", "starts") +
             ", without exploration.";
    c.progress = f.compared.total > 0 ? std::clamp(static_cast<double>(f.compared.played) / f.compared.total, 0.0, 1.0) : 0.0;
    c.count = Thousands(f.compared.played) + " of " + Count(f.compared.total, "episode", "episodes");
    c.skip = "Skip, keep the last";
    c.skip_tooltip = "Ends the comparison. The last policy is kept, and the best one stays to choose.";
    return c;
}

Choice BuildChoice(const RunFacts& f) {
    Choice choice;
    using State = rl::RLTrainingRun::BestOrLast::State;
    const auto& compared = f.compared;
    if (!f.policies.two || f.training || compared.state == State::Playing) return choice;
    choice.shown = true;
    const bool played = compared.state == State::Done;
    const bool keeps_best = f.policies.keeps_best;
    const int starts = played ? compared.difference.starts : 0;
    const std::string on_starts = "on the same " + Count(starts, "start", "starts");

    // The comparison's own answer, and the title when the user has left it there
    const bool answer_best = played && !compared.within_chance && compared.difference.mean < 0.0;
    if (keeps_best != answer_best) {
        choice.title = keeps_best ? "The best policy is chosen" : "The last policy is chosen";
    } else if (!played) {
        choice.title = compared.state == State::Skipped  ? "The last policy is kept: the comparison was skipped"
                       : compared.state == State::Failed ? "The last policy is kept: the two could not be compared"
                                                         : "The last policy is kept: the two were not compared";
    } else if (answer_best) {
        choice.title = "The best policy is kept: it did better " + on_starts;
    } else if (compared.within_chance) {
        choice.title = "The last policy is kept: " + on_starts + " the difference is within chance";
    } else {
        choice.title = "The last policy is kept: it did better " + on_starts;
    }

    // Both rows share one bar: from the lowest return either made to the highest
    const double low = std::min(compared.best.lowest, compared.last.lowest);
    const double high = std::max(compared.best.highest, compared.last.highest);
    const auto across = [low, high](double value) { return high > low ? std::clamp((value - low) / (high - low), 0.0, 1.0) : 0.5; };
    const auto row = [&](bool best) {
        Candidate c;
        c.best = best;
        c.name = best ? "Best" : "Last";
        const rl::RLTrainingRun::Best& at = best ? f.policies.best : f.policies.last;
        // The last policy of a run that trained every step of its Total steps says so
        const bool all = !best && f.total_steps > 0 && at.steps >= f.total_steps;
        c.where = (f.by_steps ? std::string() : "update " + Thousands(at.update) + ", ") + (all ? "all " : "") +
                  Count(at.steps, "step", "steps");
        c.tooltip = std::string(best ? "The run's policy where its mean return over 100 training episodes was highest."
                                     : "The run's policy at its end.") +
                    " Choose it for Play policy, Save policy... and Evaluate.";
        // A policy loaded since is the one in use: neither row is, and choosing one takes this run's again
        c.chosen = best == keeps_best && f.other_policy.empty();
        if (!played) {
            c.value = Return(at.mean_return);
            c.value_label = "mean return in training";
            return c;
        }
        const rl::RLTrainingRun::Played& p = best ? compared.best : compared.last;
        c.value = Return(p.mean);
        c.value_label = "mean return";
        c.has_range = true;
        c.from = high > low ? across(p.quarter) : 0.0;
        c.to = high > low ? across(p.three_quarters) : 1.0;
        c.mark = across(p.median);
        c.range_tooltip = "The middle half of its " + Count(starts, "episode", "episodes") + " made " + Return(p.quarter) +
                          " to " + Return(p.three_quarters) + ", with a median of " + Return(p.median) + ". All of them: " +
                          Return(p.lowest) + " to " + Return(p.highest) + ".";
        return c;
    };
    choice.rows = {row(true), row(false)};

    const char* in_training = "the mean returns are the ones in training, where the best is the luckiest of many averages.";
    if (played) {
        const auto& d = compared.difference;
        const double chance = d.starts >= 2 ? 2.0 * d.deviation / std::sqrt(static_cast<double>(d.starts)) : 0.0;
        if (d.mean == 0.0)
            choice.difference = "Start by start the two made the same on average.";
        else
            choice.difference = std::string("Start by start the ") + (d.mean < 0.0 ? "best" : "last") + " policy made " +
                                Return(std::abs(d.mean)) + " more than the " + (d.mean < 0.0 ? "last" : "best") +
                                " one on average. Chance alone explains up to " + Return(chance) + ".";
    } else if (compared.state == State::Skipped) {
        choice.difference = "The comparison was skipped after " + Thousands(compared.played) + " of " +
                            Count(compared.total, "episode", "episodes") + ": " + in_training;
    } else if (compared.state == State::Failed) {
        choice.difference = "The two could not be compared: " + WithStop(compared.message);
        choice.difference_tone = Tone::Caution;
    } else {
        choice.difference = (f.end == End::Stopped  ? std::string("A stopped run does not compare the two: ")
                             : f.end == End::Failed ? std::string("A run that failed does not compare the two: ")
                                                    : "Compare best and last is off on the " + f.learner + " node: ") +
                            in_training;
    }
    if (f.other_policy.empty()) {
        choice.note = "Play policy, Save policy... and Evaluate use the chosen one.";
    } else {
        choice.note = "Play policy, Save policy... and Evaluate now use " + f.other_policy +
                      ", which was loaded since. Choose Best or Last to use this run's policy again.";
        choice.note_tone = Tone::Caution;
    }
    if (played) choice.note += " The grey line holds the middle half of the episodes, the mark their median.";
    return choice;
}

// ---------------------------------------------------------------- a run that was cut off

CutOff BuildCutOff(const std::vector<rl::RunCheckpointInfo>& runs,
                   const std::function<bool(const rl::RunCheckpointInfo&)>& fits, std::time_t now, LocalTime local) {
    CutOff card;
    const auto last = std::find_if(runs.begin(), runs.end(), [&fits](const auto& run) { return fits && fits(run); });
    if (last == runs.end() || !last->ended.empty() || last->training) return card;
    const rl::RunCheckpointInfo& run = *last;
    card.shown = true;
    card.run_folder = run.folder.parent_path();
    card.checkpoint = run.folder;
    card.policy = rl::RunCheckpointPolicyFile(run.folder);
    card.pill = "Cut off";
    card.title = "The last run of this graph did not end";
    card.resume = "Resume";
    card.play = "Play its policy";
    card.others = "Other runs...";
    card.not_now = "Not now";

    card.line = run.learner + " on " + run.environment;
    if (run.copies > 0) card.line += kTimes + std::to_string(run.copies);
    if (const std::time_t saved = UtcTime(run.saved_utc); saved != static_cast<std::time_t>(-1))
        card.line += ", saved " + When(saved, now, local);
    card.line += ": ";
    if (BySteps(run)) {
        card.line += Thousands(run.steps) + " of " + Count(run.total_steps, "step", "steps");
    } else {
        card.line += "update " + Thousands(run.update);
        if (run.steps_per_update > 0 && run.total_steps > 0)
            card.line += " of " + Thousands((run.total_steps + run.steps_per_update - 1) / run.steps_per_update);
        card.line += ", " + Count(run.steps, "step", "steps");
    }
    if (std::isfinite(run.mean_return)) card.line += ", mean return " + Return(run.mean_return);
    card.line += ".";

    card.resume_tooltip = std::string("Goes on with this run from its last checkpoint. The networks, optimizers, running "
                                      "averages and random numbers go on as they were") +
                          (run.same_copies ? ", and so do the environment's copies."
                                           : "; the environment's copies start new episodes.");
    card.play_tooltip = "Loads the policy that checkpoint holds and plays it.";
    if (!HasLearned(run))
        card.play_tooltip += BySteps(run) ? " The run had not started to learn when it was saved (its first " +
                                                Count(run.learning_starts, "step", "steps") +
                                                " are random actions), so that policy is the untrained one."
                                          : std::string(" The run was saved before its first update, so that policy is "
                                                        "the untrained one.");
    card.others_tooltip = "Opens Resume a run with every run the folder holds.";
    card.not_now_tooltip = "Hides this until the graph is opened again. The run stays on disk: Train > Resume a run... "
                           "lists it.";
    return card;
}

// ---------------------------------------------------------------- Train > Resume a run...

std::string RunName(const rl::RunCheckpointInfo& run, LocalTime local) {
    // The run's id is its learner and the millisecond it started: "ppo-1766759000000", "ppo-1766759000000-2"
    const size_t dash = run.run_id.find('-');
    if (dash != std::string::npos) {
        char* end = nullptr;
        const long long ms = std::strtoll(run.run_id.c_str() + dash + 1, &end, 10);
        if (end != run.run_id.c_str() + dash + 1 && (*end == '\0' || *end == '-') && ms > 0) {
            const std::tm started = local(static_cast<std::time_t>(ms / 1000));
            return run.environment + " " + run.learner + ", " + Day(started) + " " + Clock(started);
        }
    }
    return PathText(run.folder.parent_path().filename());
}

ResumeRunList BuildResumeRunList(const std::filesystem::path& folder, const std::vector<rl::RunCheckpointInfo>& runs,
                                 const GraphNow& now, LocalTime local) {
    ResumeRunList list;
    list.folder = folder;
    list.heading = "Resume checkpoints the runs of this graph kept, in " + PathText(folder);
    list.empty_text = "No RL run in " + PathText(folder) +
                      " kept a checkpoint. A run writes one every few minutes, at Stop and at its end (the learner "
                      "node's Checkpoints settings); with Keep resume checkpoints at 0 it writes none.";
    for (const rl::RunCheckpointInfo& run : runs) {
        ResumeRunRow row;
        row.run = RunName(run, local);
        row.checkpoint = PathText(run.folder.filename());
        row.path = run.folder.parent_path();
        row.graph_file = rl::RunCheckpointGraphFile(run.folder);
        // "2026-12-26T14:32:10Z" as the supervised rows write it: "2026-12-26 14:32"
        row.saved = run.saved_utc.size() >= 16 ? run.saved_utc.substr(0, 10) + " " + run.saved_utc.substr(11, 5) : run.saved_utc;
        const bool by_steps = BySteps(run);
        const bool at_its_end = run.total_steps > 0 && run.steps >= run.total_steps && !run.call_cut;
        const std::string place = by_steps ? "step " + Thousands(run.steps) : "update " + Thousands(run.update + 1);
        row.continues_at = at_its_end  ? "its end, " + Count(run.steps, "step", "steps")
                           : by_steps ? place
                                      : place + ", " + Count(run.steps, "step", "steps");

        const bool fits = now.compiles && now.fits && now.fits(run);
        const std::string problem =
            !now.compiles ? WithStop(now.problem.empty() ? std::string("The graph on the canvas is not an RL graph that compiles")
                                                         : now.problem)
            : now.resume_problem ? now.resume_problem(run)
                                 : std::string();
        if (run.training) {
            row.status = "Training now";
            row.caution = true;
            row.line = "This run is training now, in this CyxWiz or another one: stop it there first.";
        } else if (!problem.empty() && fits) {
            // The graph is the run's own: only its steps are in the way
            row.status = "Raise Total steps";
            row.caution = true;
            row.line = problem;
        } else if (!problem.empty()) {
            row.status = "Can't resume";
            row.line = problem;
        } else {
            row.can_resume = true;
            // A run that failed starts new episodes: with the copies it saved it is the same run bit for bit
            const bool failed = run.ended == "failed";
            row.exact = run.same_copies && !failed;
            row.status = row.exact ? "Exact" : "New episodes";
            row.line = row.run + " continues at " + place + " and trains to " + Count(now.total_steps, "step", "steps") + ". ";
            const std::string copies = "Its " + Copies(std::max(1, run.copies));
            if (row.exact)
                row.line += copies + (run.copies == 1 ? " goes on in the middle of its episode" : " go on in the middle of their episodes") +
                            ": the run continues as if it had never stopped.";
            else if (run.same_copies)
                row.line += copies + (run.copies == 1 ? " starts a new episode: with the saved one"
                                                      : " start new episodes: with the saved ones") +
                            " the run would fail again at the same step.";
            else
                row.line += copies + (run.copies == 1 ? " starts a new episode, so it loses at most the one it was in."
                                                      : " start new episodes, so each loses at most the one it was in.");
            if (failed)
                row.line += " It ended on a failure" + (run.ended_message.empty() ? std::string() : " (" + WithoutStop(run.ended_message) + ")") +
                            ": with the same settings it may fail the same way.";
        }
        if (!row.can_resume) {
            row.refusal = WithoutStop(row.line);
            row.status_tooltip = row.line;
        } else if (row.exact) {
            row.status_tooltip = "It continues as if it had never stopped: the networks, optimizers, running averages, "
                                 "random numbers and the environment's copies go on as they were.";
        } else {
            row.status_tooltip = "The networks, optimizers, running averages and random numbers go on as they were. The "
                                 "environment's copies start new episodes: each loses at most the one it was in.";
        }

        const auto add = [&row](const char* label, const std::string& value) {
            if (!value.empty()) row.details.push_back({label, value});
        };
        add("Checkpoint", row.checkpoint);
        add("Folder", PathText(row.path));
        add("Saved (UTC)", row.saved);
        add("Steps", Thousands(run.steps) + " of " + Thousands(run.total_steps));
        if (std::isfinite(run.mean_return)) add("Mean return", Return(run.mean_return));
        if (run.best_update > 0)
            add("Best so far", Return(run.best_mean_return) + " at " +
                                   rl_playback::NetworksAt(run.best_update, run.best_steps, by_steps));
        if (run.seconds > 0) add("Trained for", rl_playback::Duration(run.seconds));
        if (run.copies > 0) add("Copies", std::to_string(run.copies));
        add("Ended", run.training              ? std::string("Training now")
                     : run.ended == "finished" ? std::string("Finished")
                     : run.ended == "stopped"  ? std::string("Stopped")
                     : run.ended == "failed"   ? "Failed" + (run.ended_message.empty() ? std::string() : ": " + run.ended_message)
                                               : std::string("Cut off: the run did not say how it ended"));
        if (!run.kept.empty()) add("Kept", run.kept == "best" ? "The best policy" : "The last policy");
        add("Policy file", PathText(rl::RunCheckpointPolicyFile(run.folder, run.kept == "best")));
        add("CyxWiz", run.engine_version);
        list.rows.push_back(std::move(row));
    }
    return list;
}

ResumeRunList UnlistedResumeRuns(const std::filesystem::path& folder, const std::string& why) {
    ResumeRunList list = BuildResumeRunList(folder, {}, GraphNow{});  // the folder and the heading
    list.empty_text = "The runs in this folder could not be listed: " + WithStop(why);
    return list;
}

}  // namespace cyxwiz::rl_keeping
