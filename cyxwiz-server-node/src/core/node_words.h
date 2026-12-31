// node_words.h - what this node lends, its jobs and its times in words: the same
// in its window, its terminal and its commands.
#pragma once

#include "core/node_jobs.h"
#include "daemon.pb.h"

#include <cstdint>
#include <string>

namespace cyxwiz::servernode::core {

std::string Grouped(std::uint64_t number);            // 6048 -> "6,048"
std::string Took(std::int64_t seconds);               // "40 s", "31 min", "2 h 5 min"
std::string When(std::int64_t at, std::int64_t now);  // "Today 17:05", "Yesterday 09:12", "24 Dec 17:05"
std::string Capital(std::string words);               // its first letter

// "6,048 MB" of a card, "6 of 8 threads" or "all 8 threads" of the processor; empty: it is not lent
std::string LentAmount(const cyxwiz::daemon::NodeDevice& device);

std::string JobName(const NodeJob& job);
std::string EpochWords(const NodeJob& job);  // "epoch 7 of 20", the last whole one; "first of 20 epochs"
// "Finished", "Training, epoch 7 of 20", "Stopped: The reservation ended."
std::string Outcome(const NodeJob& job);

// "cloud.example.com, answers"; empty: the node has no server
std::string ServerWords(const cyxwiz::daemon::GetStatusResponse& status);

// How long a sign-in code counts: "9 minutes", at least one
std::string CodeTime(std::int64_t seconds);

}  // namespace cyxwiz::servernode::core
