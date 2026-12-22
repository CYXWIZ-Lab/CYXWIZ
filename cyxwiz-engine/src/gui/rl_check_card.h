#pragma once

// The Check task card of the Task rules tab (TOFIX273 4n): starts a check
// (core/rl/task_check) on the Engine's background tasks, where it is listed and
// can be cancelled too, and draws what it found. Main thread only.

#include "../core/rl_rules_presentation.h"

#include <functional>
#include <memory>
#include <string>

namespace gui {

class RLCheckCard {
public:
    RLCheckCard();
    ~RLCheckCard();  // asks a running check to stop, and does not wait for it
    RLCheckCard(const RLCheckCard&) = delete;
    RLCheckCard& operator=(const RLCheckCard&) = delete;

    // Draws the card for the page's task. Nothing for a page without one,
    // unless a run trains (its card says when a check is possible again).
    void Draw(const cyxwiz::rl_rules::Page& page, bool training);
    // Checks the page's task, as the card's button does
    void Start(const cyxwiz::rl_rules::Page& page);
    // Asks a running check to stop: a training run starts, which needs the processor
    void Stop();
    // Stops a check of an environment `uses` owns, and waits until it has let go of its copies (its
    // plugin is stopping)
    void StopIfUses(const std::function<bool(const std::string& environment_key)>& uses);

private:
    struct Job;

    std::shared_ptr<Job> job_;  // the last check; its worker holds it too
    bool show_result_ = false;  // a result not drawn yet: its rows open or closed as it says
};

}  // namespace gui
