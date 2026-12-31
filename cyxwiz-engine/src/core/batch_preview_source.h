#pragma once

// The batches of a graph's Data Loader for a screen (batch_view_presentation.h),
// made by the batchers a run reads, in the order of its first epoch: the data
// steps before the Data Split run (or their kept result is read), then the
// batcher of the data's kind.

#include "batch_view_presentation.h"
#include "data_parts.h"
#include "graph_compiler.h"
#include "graph_model.h"
#include "loader_settings.h"
#include "materialization_cache.h"
#include "training_input_preparation.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct BatchPreviewRequest {
    // The graph as compiled, without errors, and its nodes and links.
    TrainingConfiguration config;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    // The Data Loader's pins: their names, and by their types how a cell is shown.
    std::vector<DataPin> pins;
    StepRunRoots roots;
    MaterializationCacheConfig cache_config;
};

// The Data Loader's settings on the screen in place of the compiled ones, so a
// batch shows them before they are applied. Why they cannot be used, when a value
// is not one or two cannot both hold.
std::string UseLoaderSettings(TrainingConfiguration& config, const std::map<std::string, std::string>& parameters);

std::unique_ptr<batch_view::BatchPreviewSource> MakeBatchPreviewSource(BatchPreviewRequest request);

}  // namespace cyxwiz
