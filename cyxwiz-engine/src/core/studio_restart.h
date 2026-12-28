#pragma once
#include "training_recipe.h"
#include "training_checkpoint.h"

namespace cyxwiz {
// Captured from the matching project on the UI thread. Verification uses
// only these local inputs, never a filename supplied by a saved run.
struct StudioRestart {
    TrainingConfiguration config;
    TrainingRecipe recipe;
    RunIdentity identity;
    std::string error;
};

struct ReplayDifference {
    std::string parameter, role;
    std::vector<size_t> shape;
    size_t offset = 0;
    float expected = 0.f, actual = 0.f;
    int step = 0;
};

// Only call with an identity freshly constructed from the open local graph.
std::string IdentifyReplayInputs(RunIdentity& identity, const TrainingRecipe& recipe);
std::string CheckStudioRestart(const std::string& run, const std::filesystem::path& from,
                               const std::filesystem::path& target, const StudioRestart& inputs);
} // namespace cyxwiz
