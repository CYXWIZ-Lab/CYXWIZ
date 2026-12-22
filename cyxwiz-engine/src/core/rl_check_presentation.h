#pragma once

// What the Check task card of the RL Training Dashboard's Task rules tab says
// (TOFIX273 4n): before a check, while it runs, what it found, and when that no
// longer holds. The findings are core/rl/task_check's. Pure data in and out (no
// ImGui, no plugin call).

#include "rl/task_check.h"
#include "rl_rules_presentation.h"

#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::rl_check {

struct Facts {
    bool training = false;     // a run trains: no check starts beside it
    rl_rules::Target shown;    // the task on the tab
    rl_rules::Target checked;  // the one the check runs on, or ran on last; no key: none yet
    std::string checked_name;
    bool running = false;
    bool stopping = false;  // asked to stop; the environment has not answered yet
    int steps = 0;          // so far
    int max_steps = rl::kTaskCheckSteps;
    std::optional<rl::TaskCheckResult> result;  // the last check's; absent after one that never began
};

enum class Tone { Plain, Good, Caution, Bad };
enum class Action { Check, Cancel };

struct Row {
    Tone tone = Tone::Plain;  // Good: passed, Bad: failed, Plain: not checked, or nothing to check
    std::string checked, text;
};

struct Card {
    std::string headline;
    Tone tone = Tone::Plain;
    std::string text;
    Action action = Action::Check;
    std::string button;
    std::string disabled_reason;  // empty: the button can be used
    float progress = -1.0f;       // below 0: no bar
    std::vector<Row> rows;        // problems first
    bool open = false;            // the rows show at first
};

Card BuildCard(const Facts& facts);

}  // namespace cyxwiz::rl_check
