// processor.h - this machine's processor: its name, its cores and threads, and how many
// of them the node may use.
#pragma once

#include <string>

namespace cyxwiz::servernode::core {

std::string ProcessorName();  // "Intel(R) Core(TM) i5-1135G7 CPU @ 2.40GHz"
int ProcessorThreads();       // all of the machine's, also while the node uses fewer
int ProcessorCores();         // each runs one thread or two; what the system does not say counts as one per thread

// Whether this system can keep a program to some of the threads. macOS cannot.
bool CanLimitThreads();

// Keeps this process, the programs that train its jobs and those it starts from now on, to
// `threads` of the processor's threads; 0 or more than it has: all of them. Counts at once.
// Returns what went wrong; empty: it is done.
std::string UseThreads(int threads);
int UsedThreads();  // how many this process may use now

}  // namespace cyxwiz::servernode::core
