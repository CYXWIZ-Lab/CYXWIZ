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
    // Only a hint for finding a legacy local cache. Verify both checkpoints
    // against the newly bound reader as usual before starting replay.
    std::string image_manifest;
    // A prepared artifact can be large. Open it on the debugger task, only
    // after an explicit check or rebuild, without publishing to the registry.
    std::function<void(StudioRestart&)> prepare{};
    void Prepare() {
        if (auto load = std::move(prepare); load && error.empty()) load(*this);
    }
};

struct ReplayDifference {
    std::string parameter, role;
    std::vector<size_t> shape;
    size_t offset = 0;
    float expected = 0.f, actual = 0.f;
    int step = 0;
};

// Only call with an identity freshly constructed from the open local graph.
std::string IdentifyReplayInputs(RunIdentity& identity, const TrainingRecipe& recipe,
                                 const std::function<bool()>& cancelled = {});
std::string CheckStudioRestart(const std::string& run, const std::filesystem::path& from,
                               const std::filesystem::path& target, const StudioRestart& inputs,
                               const std::function<bool()>& cancelled = {});
} // namespace cyxwiz
