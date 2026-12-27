#pragma once

// The rules of an RL task on screen (TOFIX273 4n): where the Task rules tab
// of the RL Training Dashboard gets its page from (the graph's Environment
// node, or a run's environment) and how it draws one. The words are
// core/rl_rules_presentation's. Main thread only: these call the plugin.

#include "../core/graph_model.h"
#include "../core/rl_graph_compile.h"
#include "../core/rl_rules_presentation.h"
#include "rl_check_card.h"

#include <vector>

namespace gui {

// The rules of the graph's Environment node as its settings make them: the
// node `preferred` when it is one, else the one the learner trains on. The
// plugin is asked when the environment, its settings, its task or the loaded
// plugins change, and when `ask_again` is set (the tab was just opened), not
// every frame. The reference stays good until the next call.
const cyxwiz::rl_rules::Page& GraphRules(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                         int preferred, bool ask_again);

// The rules of a run's environment, asked once when it starts: they stay with
// the run when its plugin or the graph changes afterwards.
cyxwiz::rl_rules::Page RunRules(const cyxwiz::RLTrainingConfiguration& config);

// Draws the page into the current window, with the Check task card under its
// first line of cards. True when its button to the Train tab was clicked.
bool RenderRules(const cyxwiz::rl_rules::Page& page, RLCheckCard& check, bool training);

}  // namespace gui
