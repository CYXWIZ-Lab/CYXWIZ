#pragma once

// Recompiles the graph on the canvas in the background shortly after each
// edit (TOFIX123), so the Properties panel and canvas colours always show
// the compile of the current graph. One worker at a time; a newer edit
// waits for it and compiles again. The worker also reads the model's
// layers, one at a time (model_memory_estimate.h), to count learnable
// parameters per layer and estimate a training step's memory (skipped while
// training runs).
//
// Not an AsyncTaskManager task on purpose: a compile per edit would flood
// Background Tasks. Update() is called from the UI thread every frame.

#include "compiled_node_presentation.h"
#include "graph_compiler.h"
#include "model_memory_estimate.h"
#include "weight_match.h"
#include "layer_capture_plan.h"

#include <chrono>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class LiveGraphCompile {
public:
    using Clock = std::chrono::steady_clock;

    ~LiveGraphCompile();

    // Call every frame with the canvas graph. Starts a compile once the graph
    // has been unchanged for the debounce delay; collects a finished one.
    void Update(const std::vector<gui::MLNode>& nodes,
                const std::vector<gui::NodeLink>& links,
                bool count_parameters,
                Clock::time_point now = Clock::now());

    LiveCompileState State() const;
    // The latest finished compile (possibly of an older revision while a new
    // one runs); nullptr before the first.
    const TrainingConfiguration* Config() const { return result_ ? &result_->config : nullptr; }
    const std::map<size_t, long long>& LayerParameters() const;
    bool ParametersCounted() const { return result_ && result_->parameters_counted; }
    // The model's layers that hold weights, by node name (available
    // once counted): what a weights file is matched against.
    const std::vector<weight_match::LayerSlot>& WeightSlots() const;
    // A training step's memory (once counted; `available` says whether it is known).
    const ModelMemoryEstimate& Memory() const;
    bool ParametersCounting() const { return pending_.valid(); }
    // Increments each time a compile finishes (for callers that mirror it).
    const std::vector<layer_capture::Request>& CaptureRequests() const {
        static const std::vector<layer_capture::Request> none;
        return UpToDate() && CleanConfig() && ParametersCounted() ? result_->requests : none;
    }
    uint64_t ResultSerial() const { return result_serial_; }
    // The hash of the graph seen by the last Update (a cache key for views
    // derived from the canvas, e.g. the Properties panel).
    uint64_t GraphRevision() const { return seen_revision_; }
    // The latest finished compile is of the graph as it is now (false while
    // an edit waits for the pause or compiles).
    bool UpToDate() const { return result_ && result_->revision == seen_revision_; }
    // The last Update saw no nodes: no graph is open on the canvas.
    bool CanvasEmpty() const { return canvas_empty_; }
    // The latest compile when it is of the graph as it is now and found no
    // error; nullptr otherwise.
    const TrainingConfiguration* CleanConfig() const;

    // Error-level issues of the latest compile on this node.
    bool NodeHasError(int node_id) const;
    // First Error-level message on this node ("" when none).
    std::string NodeErrorMessage(int node_id) const;

    // Compile again although the graph did not change (Python started, so
    // Python nodes can now be built and counted).
    void Invalidate() { ++invalidations_; }

    static uint64_t HashGraph(const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links);

    std::chrono::milliseconds debounce{400};
    // The open project's folder: the parameter count builds a layer that
    // reads project-relative files (an Embedding's saved vectors).
    std::string project_root;

private:
    struct Result {
        uint64_t revision = 0;
        TrainingConfiguration config;
        std::map<size_t, long long> layer_parameters;
        std::vector<weight_match::LayerSlot> weight_slots;
        ModelMemoryEstimate memory;
        std::vector<layer_capture::Request> requests;
        bool parameters_counted = false;
        // Counting was asked for (it may still have failed). A compile made
        // while training ran is redone once training ends, so its count
        // appears without an edit.
        bool parameters_requested = false;
    };

    void Collect();

    uint64_t seen_revision_ = 0;
    uint64_t invalidations_ = 0;
    bool seen_any_ = false;
    bool canvas_empty_ = false;
    Clock::time_point last_change_{};
    uint64_t requested_revision_ = 0;  // revision the running worker compiles
    std::future<std::shared_ptr<Result>> pending_;
    std::shared_ptr<Result> result_;
    uint64_t result_serial_ = 0;
};

}  // namespace cyxwiz
