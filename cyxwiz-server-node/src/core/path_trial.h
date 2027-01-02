// path_trial.h - Whether jobs train on a compute path while they are closed in. The device
// check does not show it: a driver can serve the node and not a program that gets to little of
// this computer. So the node tries it with a small training of its own, started as a job's is,
// and remembers what came of it.
#pragma once

#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

struct PathTrial {
    std::string path;      // "arrayfire_cuda:0"
    std::string tried_on;  // the device, its driver and this build: of others it says nothing
    std::string why;       // why it does not train closed in; empty: it does
    bool operator==(const PathTrial&) const = default;
};
using PathTrials = std::vector<PathTrial>;

}  // namespace cyxwiz::servernode::core
