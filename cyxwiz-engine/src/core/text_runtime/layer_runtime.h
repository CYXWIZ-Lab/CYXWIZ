#pragma once

// The model's own layers behind TextRuntime: its Forward, and its layers'
// cache where every layer has one. Always there, for every model.

#include "core/text_runtime/text_runtime.h"

#include <memory>

namespace cyxwiz {

class IExecutableModel;
class SequentialModel;

struct LayerRuntimeSettings {
    // Use the layers' cache when every layer has one.
    bool keep_positions = true;
    // With the cache, a long text is read in parts of this many tokens, and
    // `cancel` is asked after each part. 0: at once.
    size_t tokens_at_once = 0;
    // The first this many scores. 0: all of them.
    size_t score_count = 0;
    // Tokens the layers' cache already holds from an earlier call.
    std::vector<int64_t> held;
};

// The runtime uses `model` and does not own it.
std::unique_ptr<TextRuntime> MakeLayerRuntime(SequentialModel& model, LayerRuntimeSettings settings = {});
std::unique_ptr<TextRuntime> MakeLayerRuntime(IExecutableModel& model, LayerRuntimeSettings settings = {});

}  // namespace cyxwiz
