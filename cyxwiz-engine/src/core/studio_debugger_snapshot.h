#pragma once

// The data one Studio Debugger run produces (or a saved run restores). It is
// plain data so the presentation model and tests can use it without ImGui.

#include "crash_run_recorder.h"
#include "debug_executor.h"
#include "debug_recommendation_engine.h"
#include "debug_run_store.h"
#include "debug_session.h"
#include "engine_config.h"
#include "layer_capture_plan.h"
#include "smoke_run_executor.h"
#include "training_trace_collector.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <utility>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

enum class StudioDebuggerRunMode {
    FullWorkflow = 0,
    Preflight,
    LocalDebug,
    SmokeRun,
    RuntimeTrace
};

// Overall result of a run. One vocabulary for the whole debugger (tofix96:
// distinct passed / failed / unsupported / not_started; plus stopped).
enum class StudioDebuggerOutcome {
    NotStarted = 0,
    Running,
    Passed,
    NeedsAttention,
    Failed,
    Stopped,
    Unsupported,
    Partial
};

enum class StudioDebuggerStepState {
    Pending = 0,
    Running,
    Passed,
    Warning,
    Failed,
    Skipped,
    Unsupported,
    Stopped
};

// One step of a run (Compile, Preflight, Smoke Run, Local Debug, ...).
// `required` steps decide the outcome; an optional step never overrides a
// required failure and a later step never erases an earlier one.
struct StudioDebuggerStep {
    std::string id;
    std::string name;
    std::string detail;
    StudioDebuggerStepState state = StudioDebuggerStepState::Pending;
    bool required = true;
    double seconds = 0.0;
};

// Hooks a run reports through: the current step with overall progress
// (0..1) and the step list, and a cooperative stop checked between steps.
struct StudioDebuggerRunControl {
    std::function<void(const std::vector<StudioDebuggerStep>& steps,
                       const std::string& running_step,
                       float progress)> on_progress;
    std::function<bool()> should_stop;
};

// Inputs captured on the UI thread when a run starts.
// A canvas group: the layer list's sections (TOFIX178 6.2e).
struct StudioDebuggerNodeGroup {
    std::string name;
    std::vector<int> node_ids;
};

struct StudioDebuggerRunInputs {
    std::map<int, std::pair<float, float>> node_positions;
    // Project root for the prepared-data cache shared with Train.
    std::filesystem::path project_root;
    // Re-prepare the data instead of reusing the cache (one run).
    bool rebuild_prepared_data = false;
    int smoke_target = 100;
    bool check_pipeline = false;
    // The debugger's layer capture settings when the run started (TOFIX178
    // 6.2d); empty = the user's defaults.
    std::optional<core::StudioDebuggerConfig> capture_settings;
    layer_capture::Selection capture_selection;
    std::vector<StudioDebuggerNodeGroup> node_groups;
};

// What Local Debug's input was, item by item, for the layer views' sample
// line and prediction (TOFIX178 6.2e). Saved with the run.
struct StudioDebuggerSampleFacts {
    std::vector<std::string> item_names;   // "cat.10599.jpg"; empty when items have no name
    std::vector<int> labels;               // per item; -1 when not a class
    std::vector<std::string> class_names;  // in label order; empty when unknown
    std::string output_rule;               // layer_view::OutputRuleKey; empty when unknown
};

namespace debug_prep { struct History; }
struct StudioDebuggerSnapshot {
    bool success = false;
    bool has_debug_result = false;
    std::string run_id;

    StudioDebuggerRunMode mode = StudioDebuggerRunMode::FullWorkflow;
    StudioDebuggerOutcome outcome = StudioDebuggerOutcome::NotStarted;
    std::vector<StudioDebuggerStep> steps;
    double duration_seconds = 0.0;
    // Graph data domain from the compiled config (Tabular, Text, Image, ...).
    std::string graph_domain;
    // Training evidence belongs to an earlier, finished training run rather
    // than to this debugger run (tofix96 provenance).
    bool training_trace_historical = false;

    uint64_t graph_hash = 0;
    std::string studio_graph;
    size_t node_count = 0;
    size_t link_count = 0;

    std::string graph_summary;
    std::string preflight_summary;
    std::string sample_summary = "Synthetic sample 0 (POC)";
    StudioDebuggerSampleFacts sample_facts;
    std::shared_ptr<debug_prep::History> preparation;
    std::vector<StudioDebuggerNodeGroup> node_groups;  // the canvas groups when the run started
    std::string failure_summary;

    DebugPreflightResult preflight;
    std::vector<ValidationIssue> issues;
    std::vector<DebugTraceRecord> traces;
    std::vector<StudioEventRecord> studio_events;
    DebugResult debug_result;
    SmokeRunResult smoke_result;
    CrashRunSummary last_run;
    TrainingTraceSummary training_trace;
    DebugRunExecutionSummary execution;
    std::vector<DebugRecommendation> recommendations;
    std::vector<DebugRunStoreSummary> run_history;
};

} // namespace cyxwiz
