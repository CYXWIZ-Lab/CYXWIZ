// model_words.h - the models that this node serves in words: the same in its window
// and its commands.
#pragma once

#include "daemon.pb.h"

#include <cstdint>
#include <string>

namespace cyxwiz::servernode::core {

std::string FormatWords(const cyxwiz::daemon::ServedModel& model);  // "CyxWiz model"
// "answers since 09:12", "loads", "could not be loaded"
std::string StateWords(const cyxwiz::daemon::ServedModel& model, std::int64_t now);
std::string MegabyteWords(std::uint64_t bytes);  // "412 MB", at least one
// "about 412 MB": what a model needs is reckoned. "-": it has none
std::string MemoryWords(const cyxwiz::daemon::ServedModel& model);
// "1,284, the last one 2 min ago"
std::string RequestWords(const cyxwiz::daemon::ServedModel& model, std::int64_t now);
std::string TimeWords(const cyxwiz::daemon::ServedModel& model);  // for one request: "8.3 ms"; "-": none yet

// What a terminal of this system runs to ask the model once, with input that it answers:
// PowerShell on Windows, a shell elsewhere. `address`: of ListModels. Empty: it does not answer now.
std::string ExampleCommand(const cyxwiz::daemon::ServedModel& model, const std::string& address, bool windows);

}  // namespace cyxwiz::servernode::core
