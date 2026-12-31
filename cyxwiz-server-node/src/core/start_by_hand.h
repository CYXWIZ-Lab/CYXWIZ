// start_by_hand.h - the node of this machine as somebody who starts it by hand gets
// it. Its commands and its window start it the same way.
#pragma once

#include "core/start_with_computer.h"

namespace cyxwiz::servernode::core {

// As cyxwiz-server-daemon, typed in this folder, finds its settings; without a
// settings file it says none. `programs`: the folder of the node's programs. Throws
// std::runtime_error with a sentence, as the others here.
NodeStart HowItWouldRun(const std::filesystem::path& programs);

// Its log. Throws for settings that the node could not read.
std::filesystem::path LogOf(const NodeStart& start);

// Starts it in the background, without waiting until it answers: as `entry` does,
// when that one starts it with the computer, else for this time. Returns its log.
std::filesystem::path StartInBackground(const std::filesystem::path& programs, StartWithComputer* entry);

}  // namespace cyxwiz::servernode::core
