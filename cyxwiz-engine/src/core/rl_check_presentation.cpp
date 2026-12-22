#include "rl_check_presentation.h"

#include <algorithm>

namespace cyxwiz::rl_check {

namespace {

using rl::TaskCheckFinding;
using rl::TaskCheckId;
using rl::TaskCheckOutcome;
using rl::TaskCheckResult;
using rl::TaskCheckStop;
using rl::TaskCheckVerdict;

std::string Steps(int n) { return std::to_string(n) + (n == 1 ? " step" : " steps"); }

// Failed, then not checked, then passed, then what there was nothing to check of
int Rank(TaskCheckOutcome outcome) {
    switch (outcome) {
        case TaskCheckOutcome::Failed: return 0;
        case TaskCheckOutcome::NotChecked: return 1;
        case TaskCheckOutcome::Passed: return 2;
        case TaskCheckOutcome::NotNeeded: return 3;
    }
    return 3;
}

std::vector<TaskCheckFinding> Sorted(const TaskCheckResult& result) {
    auto findings = result.findings;
    std::stable_sort(findings.begin(), findings.end(),
                     [](const auto& a, const auto& b) { return Rank(a.outcome) < Rank(b.outcome); });
    return findings;
}

std::vector<Row> Rows(const std::vector<TaskCheckFinding>& findings) {
    std::vector<Row> rows;
    for (const auto& f : findings)
        rows.push_back({f.outcome == TaskCheckOutcome::Failed   ? Tone::Bad
                        : f.outcome == TaskCheckOutcome::Passed ? Tone::Good
                                                                : Tone::Plain,
                        f.checked, f.text});
    return rows;
}

void Tell(const TaskCheckResult& result, Card& card) {
    const auto findings = Sorted(result);
    const auto verdict = result.Verdict();
    if (verdict == TaskCheckVerdict::Failed) {
        const auto failed = std::count_if(findings.begin(), findings.end(),
                                          [](const auto& f) { return f.outcome == TaskCheckOutcome::Failed; });
        const auto& first = findings.front();
        card.tone = Tone::Bad;
        card.headline = failed == 1 ? "Problem found: " + first.checked : std::to_string(failed) + " problems found";
        card.text = (failed == 1 ? std::string() : first.checked + ": ") + first.text +
                    (failed == 1 && first.id == TaskCheckId::SameSeed ? " You can still train, but results will not repeat."
                                                                      : " You can still train.");
    } else if (result.stopped == TaskCheckStop::Cancelled) {
        card.headline = "Check cancelled";
        card.text = result.steps == 0 ? "Stopped before its first step." : "Stopped after " + Steps(result.steps) + ".";
        return;
    } else if (verdict == TaskCheckVerdict::Partly) {
        card.tone = Tone::Caution;
        card.headline = "No problem found, but not everything was checked";
        const auto& first = findings.front();
        card.text = first.outcome == TaskCheckOutcome::NotChecked ? first.text
                                                                  : "The time ran out after " + Steps(result.steps) + ".";
    } else {
        card.tone = Tone::Good;
        card.headline = "Task checked";
        card.text = "No problems in " + Steps(result.steps) + "." +
                    (result.first_end_text.empty() ? std::string() : " " + result.first_end_text);
    }
    card.rows = Rows(findings);
    card.open = verdict != TaskCheckVerdict::Passed;
}

}  // namespace

Card BuildCard(const Facts& facts) {
    Card card;
    card.button = "Check task";
    const bool same_task = facts.checked.key == facts.shown.key;

    if (facts.running) {
        card.action = Action::Cancel;
        card.button = "Cancel";
        card.headline = same_task ? "Checking the task..." : "Checking " + facts.checked_name + "...";
        card.text = facts.steps == 0
                        ? std::string("Making its copies")
                        : "Step " + std::to_string(facts.steps) + " of at most " + std::to_string(facts.max_steps);
        card.progress = facts.max_steps > 0
                            ? std::clamp(static_cast<float>(facts.steps) / static_cast<float>(facts.max_steps), 0.0f, 1.0f)
                            : 0.0f;
        if (facts.stopping) {
            card.headline = "Stopping...";
            card.text = "Waiting for the simulator to answer.";
            card.disabled_reason = "It stops as soon as the simulator answers";
        }
        return card;
    }
    if (facts.training) {
        card.headline = "Check task";
        card.text = "Available when training ends.";
        card.disabled_reason = "A run is training: the check would slow it down";
        return card;
    }
    if (facts.checked.key.empty() || !same_task) {
        card.headline = "Check task";
        card.text = "Runs the task for a moment with fixed actions, before you train, to see that it keeps its rules. "
                    "Up to 20 s.";
        return card;
    }
    card.button = "Check again";
    if (!facts.result) {
        card.headline = "Check cancelled";
        card.text = "Stopped before its first step.";
        return card;
    }
    if (facts.checked != facts.shown) {
        card.tone = Tone::Caution;
        card.headline = facts.checked.settings != facts.shown.settings
                            ? "The settings changed since this check"
                            : "The task's plugin or Python terms changed since this check";
        switch (facts.result->Verdict()) {
            case TaskCheckVerdict::Passed: card.text = "It had found no problems."; break;
            case TaskCheckVerdict::Failed: card.text = "It had found a problem."; break;
            case TaskCheckVerdict::Partly: card.text = "It had not checked everything."; break;
        }
        return card;
    }
    Tell(*facts.result, card);
    return card;
}

}  // namespace cyxwiz::rl_check
