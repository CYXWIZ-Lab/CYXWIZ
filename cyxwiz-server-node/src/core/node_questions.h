// node_questions.h - what the owner is asked before the node takes itself away from
// whoever uses it: the same words in its window, its commands and its icon.
#pragma once

#include "core/node_status.h"
#include "core/start_with_computer.h"

#include <optional>
#include <string>

namespace cyxwiz::servernode::core {

// "when you sign in to Windows", after "The node starts"
std::string StartsWhen(StartEntry::When when);

// The rule is the server's and can change, so no number. `surely` false: it depends on
// whether the server notices.
std::string ReputationCost(const std::string& act = "Leaving a reservation early", bool surely = true);
// The same with what happens to the job, of a node that leaves its server and runs on
std::string CostOfLeaving();

// `starts`: whether the node comes back by itself; empty: it is another computer's.
// `models`: so many answer the owner's own programs
std::string AskBeforeStop(const NodeStatus& node, std::optional<StartEntry::When> starts, int models);
// Empty: nothing is lost
std::string AskBeforeRestart(const NodeStatus& node, bool has_job);
std::string AskBeforeOtherServer(const NodeStatus& node, const std::string& server);  // the one it leaves
std::string AskBeforeSignOut(const NodeStatus& node, bool has_open_devices);  // where jobs are not closed in, by its owner's word
// Its owner lends no device any more. Empty: nobody has the machine.
std::string AskBeforeLendingNothing(const NodeStatus& node);
// `device` is lent though jobs on it cannot be closed in
std::string AskBeforeOpenJobs(const std::string& device);
std::string AskBeforeStopJob(const std::string& job);
std::string AskBeforeStopModel(const std::string& model);

}  // namespace cyxwiz::servernode::core
