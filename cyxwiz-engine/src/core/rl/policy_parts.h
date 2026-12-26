#pragma once

// What a policy file holds of a run, where it lives while the run trains: the
// networks and loose tensors by the names the file gives them, the observation
// statistics and the optimizers. It points into the trainer: read it between
// two updates, on the thread that trains, before training goes on.

#include "../executable_model.h"
#include "vec_normalize.h"

#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/tensor.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

using NamedNetworks = std::vector<std::pair<const char*, IExecutableModel*>>;

struct PolicyParts {
    NamedNetworks networks;                                  // "policy", "value"; "actor", "q1", ...
    std::vector<std::pair<const char*, Tensor>> tensors;     // "log_std"; "log_ent_coef"
    const VecNormalize* normalizer = nullptr;
    std::map<std::string, OptimizerState> optimizers;
};

// Each optimizer's state from a saved run's `states`, by name. False with the
// reason: one is missing, or is not of these networks.
bool ImportOptimizerStates(const std::vector<std::pair<const char*, Optimizer*>>& optimizers,
                           const std::map<std::string, OptimizerState>& states, std::string& error);

}  // namespace cyxwiz::rl
