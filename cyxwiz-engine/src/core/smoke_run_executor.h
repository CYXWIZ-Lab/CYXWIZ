#pragma once

#include "debug_session.h"
#include "graph_compiler.h"
#include "graph_model.h"
#include "materialization_cache.h"
#include "training_input_preparation.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

namespace debug_prep { struct History; }
struct PreviewPicture;

// Only a display name and a bounded preview survive capture. Neither the
// gallery nor saved-run loading should ever open a file named by a recording.
struct SmokeImage {
    size_t row = 0;
    std::string source;
    int label = -1;
    int predicted = -1;
    std::vector<float> probabilities;
    std::shared_ptr<const PreviewPicture> preview;
};

struct SmokeRunResult {
    bool supported = false;
    bool success = false;
    std::string summary;
    int requested_samples = 100;
    size_t train_samples = 0;
    int samples_seen = 0;
    int batches_seen = 0;
    float average_loss = 0.0f;
    float last_accuracy = 0.0f;  // below 0: the run has none (kNoAccuracy, run_measure.h)
    std::vector<ValidationIssue> issues;
    std::vector<DebugTraceRecord> traces;
    // The run was stopped by the caller before it finished.
    bool stopped = false;
    std::vector<std::string> classes;
    std::vector<SmokeImage> images;

    // Stored separately so history listings and trace exports stay lightweight.
    bool SaveGallery(const std::string& run_id) const;
    bool LoadGallery(const std::string& run_id);
};

struct SmokeRunOptions {
    // Same prepared-data cache as Train, so a Smoke Run reuses (or seeds)
    // the prepared data instead of running the steps every time.
    MaterializationCacheConfig cache_config;
    // The project's folders, for a run of the data steps.
    StepRunRoots roots;
    // Inspect one Train batch and stop before model construction.
    bool pipeline_only = false;
    // Checked during materialization and between batches.
    std::function<bool()> should_stop;
    debug_prep::History* preparation = nullptr;
};

class SmokeRunExecutor {
public:
    SmokeRunResult Run(
        TrainingConfiguration config,
        const std::vector<gui::MLNode>& nodes,
        const std::vector<gui::NodeLink>& links,
        const std::string& run_id,
        int max_samples = 100,
        const SmokeRunOptions& options = {}) const;
};

} // namespace cyxwiz
