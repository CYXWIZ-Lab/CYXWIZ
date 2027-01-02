// Studio Debugger presentation model contract (TOFIX128): outcome rules,
// step plans, the status vocabulary, the status line, graph layout and the
// run summary round trip. Scenario data mirrors the owner's machine
// (GTX 1050 Ti, sentiment Tabular graph, 7 nodes).

#include "../src/core/studio_debugger_presentation.h"
#include "../src/core/studio_recording.h"
#include "../src/core/training_difference.h"
#include "../src/core/backward_history.h"
#include "../src/core/layer_capture_store.h"
#include "../src/core/saved_run_revision.h"
#include "../src/core/debug_run_paths.h"
#include <chrono>
#include <cyxwiz/loss.h>
#include "../src/core/validation_trace_presentation.h"
#include "../src/core/classification_argmax.h"
#include <arrayfire.h>
#include "../src/core/studio_optimizer_presentation.h"
#include "../src/gui/panels/studio_evaluation_notice.h"
#include "../src/core/studio_live_debug.h"
#include "../src/core/model_builder.h"
#include <limits>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++g_failures;
    }
}

StudioDebuggerStep MakeStep(const char* id, StudioDebuggerStepState state, bool required = true) {
    StudioDebuggerStep step;
    step.id = id;
    step.name = id;
    step.state = state;
    step.required = required;
    return step;
}

void TestModeAndStateKeysRoundTrip() {
    for (auto mode : {StudioDebuggerRunMode::FullWorkflow, StudioDebuggerRunMode::Preflight,
                      StudioDebuggerRunMode::LocalDebug, StudioDebuggerRunMode::SmokeRun,
                      StudioDebuggerRunMode::RuntimeTrace}) {
        StudioDebuggerRunMode parsed = StudioDebuggerRunMode::FullWorkflow;
        Check(ParseStudioDebuggerRunModeKey(StudioDebuggerRunModeKey(mode), parsed) && parsed == mode,
              std::string("mode key round trip: ") + StudioDebuggerRunModeLabel(mode));
    }
    for (auto outcome : {StudioDebuggerOutcome::NotStarted, StudioDebuggerOutcome::Running,
                         StudioDebuggerOutcome::Passed, StudioDebuggerOutcome::NeedsAttention,
                         StudioDebuggerOutcome::Failed, StudioDebuggerOutcome::Stopped,
                         StudioDebuggerOutcome::Unsupported, StudioDebuggerOutcome::Partial}) {
        StudioDebuggerOutcome parsed = StudioDebuggerOutcome::NotStarted;
        Check(ParseStudioDebuggerOutcomeKey(StudioDebuggerOutcomeKey(outcome), parsed) && parsed == outcome,
              std::string("outcome key round trip: ") + StudioDebuggerOutcomeLabel(outcome));
    }
    for (auto state : {StudioDebuggerStepState::Pending, StudioDebuggerStepState::Running,
                       StudioDebuggerStepState::Passed, StudioDebuggerStepState::Warning,
                       StudioDebuggerStepState::Failed, StudioDebuggerStepState::Skipped,
                       StudioDebuggerStepState::Unsupported, StudioDebuggerStepState::Stopped}) {
        StudioDebuggerStepState parsed = StudioDebuggerStepState::Pending;
        Check(ParseStudioDebuggerStepStateKey(StudioDebuggerStepStateKey(state), parsed) && parsed == state,
              std::string("step key round trip: ") + StudioDebuggerStepStateLabel(state));
    }
    StudioDebuggerRunMode mode;
    Check(!ParseStudioDebuggerRunModeKey("bogus", mode), "unknown mode key is rejected");
}

void TestSmokeCapabilityBeforeDispatch() {
    Check(EvaluateSmokeCapability(StudioDebuggerDomainLabel(PreprocessingDomain::Text)).supported,
          "compiled text domain supports Smoke Run");
    Check(std::string(StudioDebuggerDomainLabel(PreprocessingDomain::Tabular)) == "Tabular",
          "tabular domain label");
    const auto text = EvaluateSmokeCapability("Text");
    Check(text.supported, "text graphs support Smoke Run");
    const auto tabular = EvaluateSmokeCapability("Tabular");
    Check(tabular.supported && EvaluateSmokeCapability("Audio").supported, "table and audio enabled");
    TrainingConfiguration graph;
    graph.preprocessing_domain = PreprocessingDomain::Image;
    graph.batch_size = 64;
    const auto image = CompiledSmokeCapability(graph);
    Check(image.supported && image.image_pipeline && image.batch_size == 32, "image Train batches bounded");
    graph.losses.resize(2);
    const auto heads = CompiledSmokeCapability(graph);
    Check(!heads.supported && !heads.local_refusal.empty() && heads.image_pipeline, "pipeline independent of head count");
    graph.losses.clear();
    graph.preprocessing_domain = PreprocessingDomain::Tabular;
    graph.loss_type = gui::NodeType::CoxLoss;
    const auto risk = CompiledSmokeCapability(graph);
    Check(risk.supported && risk.local_refusal.empty() && risk.alternative.find("Local Debug") != std::string::npos,
          "a local comparison is available even when Smoke cannot cover the risk set");
    graph.loss_type = gui::NodeType::MSELoss;
    graph.sequence_batch.enabled = true;
    const auto tokens = CompiledSmokeCapability(graph);
    Check(tokens.supported && !tokens.local_refusal.empty(), "only Smoke has a real token reader");
    const auto workflow = PlanStudioDebuggerSteps(StudioDebuggerRunMode::FullWorkflow, tokens, false);
    Check(workflow.at(3).state == StudioDebuggerStepState::Unsupported && !workflow.at(3).required &&
          workflow.at(3).detail == tokens.local_refusal, "Full Workflow skips synthetic sequence labels");
    const auto local = PlanStudioDebuggerSteps(StudioDebuggerRunMode::LocalDebug, tokens, false);
    Check(local.back().state == StudioDebuggerStepState::Unsupported && local.back().required,
          "standalone Local cannot claim a token check");
    graph.loss_type = gui::NodeType::PreferencePairLoss;
    Check(!CompiledSmokeCapability(graph).supported, "a chosen answer alone cannot verify preference loss");
    graph.loss_type = gui::NodeType::MSELoss;
    graph.sequence_batch.enabled = false;
    graph.is_time_series = true;
    Check(CompiledSmokeCapability(graph).supported, "forecast reader checks chronological membership");
    Check(!EvaluateSmokeCapability("").supported, "unknown domain is not supported");
    TrainingTraceSummary summary;
    summary.available = true;
    Check(RuntimeCoverage(summary, false, false).state == StudioDebuggerStepState::Warning, "metrics alone are partial");
    summary.recent_events.resize(1);
    Check(RuntimeCoverage(summary, false, false).state == StudioDebuggerStepState::Passed, "live events");
    Check(RuntimeCoverage(summary, true, false).state == StudioDebuggerStepState::Warning, "historical events");
}

void TestStepPlans() {
    Check(EvaluateSmokeCapability("Time series").supported, "windowed data can be checked");
    const auto windows = EvaluateSmokeCapability("Unknown");
    Check(PlanStudioDebuggerSteps(StudioDebuggerRunMode::Preflight, windows).size() == 2, "configuration only");
    const auto image = EvaluateSmokeCapability("Image");
    const auto check = PlanStudioDebuggerSteps(StudioDebuggerRunMode::Preflight, image, true);
    Check(check.size() == 3 && check.back().id == "pipeline" && check.back().required, "one-batch preflight");
    const auto full = PlanStudioDebuggerSteps(StudioDebuggerRunMode::FullWorkflow, windows);
    Check(full.size() == 5, "Full Workflow has five steps");
    bool smoke_found = false;
    for (const auto& step : full) {
        if (step.id == "smoke") {
            smoke_found = true;
            Check(step.state == StudioDebuggerStepState::Unsupported, "unknown domain pre-marked unsupported");
            Check(!step.required, "unsupported smoke step is optional in Full Workflow");
        }
        if (step.id == "runtime") Check(!step.required, "runtime evidence is optional in Full Workflow");
    }
    Check(smoke_found, "Full Workflow plans a smoke step");

    const auto smoke_only = PlanStudioDebuggerSteps(StudioDebuggerRunMode::SmokeRun, windows);
    Check(smoke_only.back().id == "smoke" && smoke_only.back().required,
          "Smoke Run mode keeps smoke required");
    Check(AggregateStudioDebuggerOutcome(smoke_only, false, false) == StudioDebuggerOutcome::Unsupported,
          "Smoke Run with no known source is Unsupported before running");

    const auto runtime = PlanStudioDebuggerSteps(StudioDebuggerRunMode::RuntimeTrace, windows);
    Check(runtime.size() == 1 && runtime[0].required, "Runtime Trace requires runtime evidence");
}

void TestOutcomeAggregation() {
    using S = StudioDebuggerStepState;
    Check(AggregateStudioDebuggerOutcome({}, false, false) == StudioDebuggerOutcome::NotStarted,
          "no steps -> Not started");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Pending)}, false, false) ==
              StudioDebuggerOutcome::NotStarted,
          "pending only -> Not started");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Passed)}, false, false) ==
              StudioDebuggerOutcome::Passed,
          "all passed -> Passed");
    // tofix96: a later passing step never erases an earlier required failure.
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Failed), MakeStep("b", S::Passed)}, false, false) ==
              StudioDebuggerOutcome::Failed,
          "required failure wins over later pass");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Failed, false)}, false, false) ==
              StudioDebuggerOutcome::NeedsAttention,
          "optional failure -> Needs attention");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Unsupported, false)}, false, false) ==
              StudioDebuggerOutcome::Partial,
          "optional unsupported step limits coverage");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Warning)}, false, false) ==
              StudioDebuggerOutcome::NeedsAttention,
          "warning step -> Needs attention");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed)}, false, true) ==
              StudioDebuggerOutcome::NeedsAttention,
          "external warnings -> Needs attention");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Stopped)}, false, false) ==
              StudioDebuggerOutcome::Stopped,
          "stopped step -> Stopped");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Pending)}, true, false) ==
              StudioDebuggerOutcome::Stopped,
          "stop flag -> Stopped");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Failed), MakeStep("b", S::Stopped)}, true, false) ==
              StudioDebuggerOutcome::Failed,
          "failure before stop stays Failed");
    Check(AggregateStudioDebuggerOutcome({MakeStep("a", S::Passed), MakeStep("b", S::Running)}, false, false) ==
              StudioDebuggerOutcome::Running,
          "running step -> Running");
}

void TestTraceStatusVocabulary() {
    Check(TraceStatusTone("ok") == DebuggerTone::Success, "ok is success");
    Check(TraceStatusTone("NaN") == DebuggerTone::Danger, "NaN is danger (case-insensitive)");
    Check(TraceStatusTone("shape_mismatch") == DebuggerTone::Warning, "shape mismatch is warning");
    Check(TraceStatusLabel("shape_mismatch") == "shape mismatch", "label replaces underscores");
    Check(TraceStatusLabel("nan") == "NaN", "nan label");
    Check(WorstTraceStatus({"ok", "shape_mismatch", "ok"}) == "shape_mismatch", "worst picks warning over ok");
    Check(WorstTraceStatus({"warning", "failed"}) == "failed", "worst picks failure");
    Check(WorstTraceStatus({}).empty(), "worst of nothing is empty");
}

void TestTrainingProvenance() {
    TrainingTraceSummary trace;
    trace.available = true;
    trace.run_id = "train-1790797";
    trace.status = "running";
    Check(IsTrainingTraceLive(trace, true), "running trace with active training is live");
    Check(!IsTrainingTraceLive(trace, false), "no active training -> historical");
    trace.status = "completed";
    Check(!IsTrainingTraceLive(trace, true), "completed trace is historical");
    trace.status = "Cancelled";
    Check(!IsTrainingTraceLive(trace, true), "cancelled trace is historical");
    trace.status = "running";
    trace.run_id.clear();
    Check(!IsTrainingTraceLive(trace, true), "trace without run id is not live");
    Check(!IsTrainingTraceLive(TrainingTraceSummary{}, true), "unavailable trace is not live");
}

void TestTrainingTraceCompletion() {
    TrainingTraceSummary running;
    running.available = true;
    running.run_id = "training-current";
    running.status = "running";
    for (const std::string status : {"completed", "failed", "cancelled", "early_stopped"}) {
        StudioDebuggerSnapshot snapshot;
        snapshot.run_id = "debug-current";
        snapshot.outcome = StudioDebuggerOutcome::Passed;
        snapshot.steps = {MakeStep("compile", StudioDebuggerStepState::Passed)};
        Check(UpdateStudioDebuggerTrainingTrace(snapshot, "debug-current", running, true),
              "current debugger accepts live training");
        auto terminal = running;
        terminal.status = status;
        terminal.latest_stage = "TrainingFinished";
        terminal.synchronization_event_count = 17;
        Check(!IsTrainingTraceLive(terminal, true), "terminal status is never live: " + status);
        Check(UpdateStudioDebuggerTrainingTrace(snapshot, "debug-current", terminal, false),
              "terminal trace arrives after manager is inactive: " + status);
        Check(snapshot.training_trace.status == status && snapshot.training_trace_historical &&
                  snapshot.training_trace.latest_stage == "TrainingFinished" &&
                  snapshot.execution.status == status && snapshot.execution.synchronization_event_count == 17,
              "trace and execution summary advance together: " + status);
        Check(snapshot.outcome == StudioDebuggerOutcome::Passed && snapshot.steps.size() == 1 &&
                  snapshot.steps.front().state == StudioDebuggerStepState::Passed && !snapshot.execution.correlated,
              "training completion does not change debugger outcome or invent correlation");
    }

    StudioDebuggerSnapshot parked;
    parked.run_id = "debug-current";
    parked.mode = StudioDebuggerRunMode::RuntimeTrace;
    Check(UpdateStudioDebuggerTrainingTrace(parked, "debug-current", running, true), "parked current run attaches");
    Check(UpdateStudioDebuggerTrainingTrace(parked, "debug-current", running, false),
          "inactive manager can precede terminal collector update");
    auto terminal = running;
    terminal.status = "completed";
    Check(UpdateStudioDebuggerTrainingTrace(parked, "debug-current", terminal, false) &&
              parked.execution.status == "completed" && parked.execution.correlated,
          "parked terminal update remains possible after historical marking and keeps correlation");
    auto unrelated = terminal;
    unrelated.run_id = "another-training-run";
    Check(!UpdateStudioDebuggerTrainingTrace(parked, "debug-current", unrelated, false) &&
              parked.execution.training_run_id == running.run_id,
          "unrelated terminal evidence cannot replace the attached run");
    Check(!UpdateStudioDebuggerTrainingTrace(parked, "debug-current", TrainingTraceSummary{}, true),
          "unavailable evidence cannot replace the attached run");
    auto saved = parked;
    saved.run_id = "saved-debug-run";
    for (const std::string current : {"", "debug-current"}) {
        Check(!UpdateStudioDebuggerTrainingTrace(saved, current, running, true) &&
                  saved.training_trace.status == "completed" && saved.execution.status == "completed",
              "saved history stays unchanged with or without a current debugger run");
    }
    StudioDebuggerSnapshot empty;
    Check(!UpdateStudioDebuggerTrainingTrace(empty, "", terminal, false),
          "empty debugger does not attach unrelated historical evidence");
    Check(UpdateStudioDebuggerTrainingTrace(empty, "", running, true),
          "empty debugger still displays current live training");
    auto fresh = running;
    fresh.recent_events.resize(3);
    const auto* events = fresh.recent_events.data();
    Check(UpdateStudioDebuggerTrainingTrace(empty, "", std::move(fresh), true) &&
              empty.training_trace.recent_events.data() == events &&
              empty.execution.training_run_id == running.run_id,
          "the current session takes ownership of refreshed events without another history copy");
}

StudioDebuggerSnapshot OwnerMachineSnapshot() {
    StudioDebuggerSnapshot snapshot;
    snapshot.run_id = "debug-20261001-101500";
    snapshot.mode = StudioDebuggerRunMode::FullWorkflow;
    snapshot.graph_domain = "Tabular";
    snapshot.node_count = 7;
    snapshot.link_count = 6;
    snapshot.duration_seconds = 18.4;
    snapshot.steps = PlanStudioDebuggerSteps(snapshot.mode, EvaluateSmokeCapability(snapshot.graph_domain));
    for (auto& step : snapshot.steps) {
        if (step.state == StudioDebuggerStepState::Pending) step.state = StudioDebuggerStepState::Passed;
    }
    ValidationIssue warning;
    warning.level = IssueLevel::Warning;
    warning.node_id = 3;
    warning.message = "Dense 64 receives 8000 sparse features";
    snapshot.issues.push_back(warning);
    snapshot.outcome = AggregateStudioDebuggerOutcome(snapshot.steps, false, !snapshot.issues.empty());

    for (int node = 1; node <= 7; ++node) {
        DebugTraceRecord trace;
        trace.run_id = snapshot.run_id;
        trace.node_id = node;
        trace.status = node == 3 ? "shape_mismatch" : "ok";
        snapshot.traces.push_back(trace);
    }
    DebugRecommendation fix;
    fix.node_id = 3;
    fix.title = "Keep TF-IDF output sparse";
    snapshot.recommendations.push_back(fix);

    snapshot.execution.available = true;
    snapshot.execution.effective_backend = "cuda";
    snapshot.execution.effective_device_name = "NVIDIA GeForce GTX 1050 Ti";
    snapshot.execution.residency_verdict = "device_resident";
    return snapshot;
}

void TestStatusLine() {
    const auto snapshot = OwnerMachineSnapshot();
    Check(snapshot.outcome == StudioDebuggerOutcome::NeedsAttention, "owner scenario needs attention");

    const auto line = BuildStudioDebuggerStatusLine(snapshot, true, false, "", 0.0f);
    Check(line.label == "Needs attention", "status label");
    Check(line.tone == DebuggerTone::Warning, "status tone");
    Check(line.summary == "Full Workflow finished in 18.4 s", "status summary: " + line.summary);
    Check(line.counts.traces == 7 && line.counts.warnings == 1 && line.counts.errors == 0 &&
              line.counts.fixes == 1,
          "status counts");

    StudioDebuggerSnapshot clean;
    clean.outcome = StudioDebuggerOutcome::Passed;
    DebugRecommendation summary;
    summary.category = "Summary";
    summary.title = "No immediate debugger recommendations";
    clean.recommendations.push_back(summary);
    Check(BuildStudioDebuggerStatusLine(clean, true, false, "", 0.0f).counts.fixes == 0 &&
              clean.recommendations.size() == 1, "clean-run guidance is retained without a false fix");
    clean.recommendations.push_back(snapshot.recommendations.front());
    Check(CountStudioDebuggerFixes(clean) == 1, "node advice still counts alongside a summary");
    clean.recommendations.front().severity = DebugRecommendationSeverity::Warning;
    Check(CountStudioDebuggerFixes(clean) == 2, "global warnings still count");
    Check(line.backend == "CUDA · NVIDIA GeForce GTX 1050 Ti", "backend: " + line.backend);
    Check(line.provenance == "device resident", "provenance: " + line.provenance);

    const auto running = BuildStudioDebuggerStatusLine(snapshot, true, true, "Local Debug", 0.62f);
    Check(running.outcome == StudioDebuggerOutcome::Running, "running outcome");
    Check(running.summary == "Local Debug · 62%", "running summary: " + running.summary);
    Check(running.backend.empty(), "no backend while running");

    const auto empty = BuildStudioDebuggerStatusLine(StudioDebuggerSnapshot{}, false, false, "", 0.0f);
    Check(empty.outcome == StudioDebuggerOutcome::NotStarted, "no session -> Not started");

    // tofix96: historical training evidence never claims this run's backend.
    auto historical = snapshot;
    historical.training_trace_historical = true;
    historical.training_trace.available = true;
    historical.training_trace.run_id = "train-1790797";
    const auto hist_line = BuildStudioDebuggerStatusLine(historical, true, false, "", 0.0f);
    Check(hist_line.backend.empty(), "historical evidence has no live backend");
    Check(hist_line.provenance.find("historical") != std::string::npos &&
              hist_line.provenance.find("train-1790797") != std::string::npos,
          "historical provenance names the training run");

    auto failed = snapshot;
    failed.outcome = StudioDebuggerOutcome::Failed;
    failed.failure_summary = "Preflight blocked: no loss node";
    const auto fail_line = BuildStudioDebuggerStatusLine(failed, true, false, "", 0.0f);
    Check(fail_line.summary.find("no loss node") != std::string::npos, "failure summary is shown");
}

void TestGraphLayout() {
    // Layered: Dataset -> TF-IDF -> Dense -> Dense -> Output, plus a side
    // branch Dataset -> Labels -> Loss <- Output.
    std::vector<DebuggerGraphNodeInput> nodes = {
        {1, "Dataset"}, {2, "TF-IDF"}, {3, "Dense 64"}, {4, "Dense 32"},
        {5, "Output"}, {6, "Labels"}, {7, "Loss"}};
    std::vector<DebuggerGraphLinkInput> links = {
        {1, 2}, {2, 3}, {3, 4}, {4, 5}, {1, 6}, {5, 7}, {6, 7}};
    const auto layered = LayoutDebuggerGraph(nodes, links, 120.0f, 40.0f, 30.0f, 16.0f);
    Check(!layered.from_canvas, "no positions -> layered layout");
    Check(layered.nodes.size() == 7, "all nodes placed");
    auto find = [&](const DebuggerGraphLayout& layout, int id) {
        for (const auto& box : layout.nodes) if (box.id == id) return box;
        return DebuggerGraphNodeBox{};
    };
    Check(find(layered, 1).x == 0.0f, "source in first column");
    Check(find(layered, 7).x == 5 * 150.0f, "loss after output (longest path)");
    Check(find(layered, 6).x == 150.0f && find(layered, 6).y == 56.0f, "labels share column 1, second row");
    Check(layered.width == 6 * 120.0f + 5 * 30.0f, "layered width");
    Check(layered.height == 2 * 40.0f + 16.0f, "layered height");

    // A cycle must not recurse forever.
    const auto cyclic = LayoutDebuggerGraph({{1, "A"}, {2, "B"}}, {{1, 2}, {2, 1}}, 100, 30, 20, 10);
    Check(cyclic.nodes.size() == 2, "cyclic graph laid out");

    // Canvas positions keep the relative arrangement.
    std::vector<DebuggerGraphNodeInput> placed = {
        {1, "Dataset", true, 100.0f, 300.0f}, {2, "Dense", true, 500.0f, 300.0f},
        {3, "Loss", true, 500.0f, 560.0f}};
    const auto canvas = LayoutDebuggerGraph(placed, {{1, 2}, {2, 3}}, 120.0f, 40.0f, 30.0f, 16.0f);
    Check(canvas.from_canvas, "all positions -> canvas layout");
    Check(find(canvas, 1).x == 0.0f && find(canvas, 1).y == 0.0f, "canvas layout starts at origin");
    Check(find(canvas, 2).x > find(canvas, 1).x && find(canvas, 2).y == find(canvas, 1).y,
          "canvas keeps left-to-right order");
    Check(find(canvas, 3).y > find(canvas, 2).y && find(canvas, 3).x == find(canvas, 2).x,
          "canvas keeps top-to-bottom order");

    // One unplaced node falls back to layered.
    placed.push_back({4, "New"});
    Check(!LayoutDebuggerGraph(placed, {}, 120, 40, 30, 16).from_canvas, "partial positions -> layered");
    Check(LayoutDebuggerGraph({}, {}, 120, 40, 30, 16).nodes.empty(), "empty graph");
}

void TestNodeAggregation() {
    const auto status = AggregateDebuggerNodeStatus(OwnerMachineSnapshot());
    Check(status.size() == 7, "every traced node aggregated");
    const auto& dense = status.at(3);
    Check(dense.worst_status == "shape_mismatch", "dense worst status: " + dense.worst_status);
    Check(dense.trace_count == 1 && dense.issue_count == 1 && dense.recommendation_count == 1,
          "dense counts");
    Check(status.at(1).worst_status == "ok", "dataset ok");
}

void TestRunSummaryRoundTrip() {
    auto original = OwnerMachineSnapshot();
    original.training_trace_historical = true;
    original.steps[2].detail = "Train samples";
    original.smoke_result.requested_samples = 77;
    original.smoke_result.train_samples = 336;
    const auto trace = BuildStudioDebuggerRunSummaryTrace(original);
    Check(trace.phase == "RunSummary" && trace.role == DebugTraceRole::StudioEvent, "summary trace identity");
    Check(trace.status == "needs_attention", "summary trace status");

    StudioDebuggerSnapshot restored;
    restored.failure_summary = "Full Workflow · Partial coverage";
    restored.traces.push_back(trace);
    Check(ApplyStudioDebuggerRunSummaryTrace(restored), "summary trace applied");
    Check(restored.mode == original.mode, "mode restored");
    Check(restored.outcome == original.outcome, "outcome restored");
    Check(restored.failure_summary.empty(), "a saved list caption is not a failure message");
    auto failed = original;
    failed.failure_summary = "Sample could not be prepared";
    StudioDebuggerSnapshot failure;
    failure.traces.push_back(BuildStudioDebuggerRunSummaryTrace(failed));
    Check(ApplyStudioDebuggerRunSummaryTrace(failure) && failure.failure_summary == failed.failure_summary,
          "restore a recorded failure reason");
    Check(restored.smoke_result.requested_samples == 77 && restored.smoke_result.train_samples == 336,
          "saved Train count and target preserved");
    Check(restored.graph_domain == "Tabular", "domain restored");
    Check(restored.duration_seconds == 18.4, "duration restored");
    Check(restored.training_trace_historical, "provenance restored");
    Check(restored.node_count == 7 && restored.link_count == 6, "counts restored");
    Check(restored.steps.size() == original.steps.size(), "steps restored");
    for (size_t i = 0; i < restored.steps.size() && i < original.steps.size(); ++i) {
        Check(restored.steps[i].id == original.steps[i].id &&
                  restored.steps[i].state == original.steps[i].state &&
                  restored.steps[i].required == original.steps[i].required &&
                  restored.steps[i].detail == original.steps[i].detail,
              "step restored: " + original.steps[i].id);
    }

    // Card and Overview details come back with a saved run.
    auto detailed = OwnerMachineSnapshot();
    detailed.graph_summary = "Layers: 7";
    detailed.sample_summary = "Studio Debugger mode: FullWorkflow | sample 0";
    detailed.preflight.ready = true;
    detailed.preflight.summary = "Preflight ready";
    detailed.preflight.issues.push_back({IssueLevel::Warning, 1, "Sentiment CSV",
                                         "No pre-train data inspection node found.", "CW-C-0001"});
    detailed.smoke_result.supported = true;
    detailed.smoke_result.success = true;
    detailed.smoke_result.samples_seen = 128;
    detailed.smoke_result.batches_seen = 4;
    detailed.smoke_result.average_loss = 1.94859f;
    detailed.smoke_result.images.emplace_back().source = "private-image.jpg";
    detailed.has_debug_result = true;
    detailed.debug_result.input_description = "Train sample 17";
    detailed.debug_result.params_with_grad = 5;
    detailed.debug_result.params_missing_grad = 1;
    detailed.debug_result.success = true;
    detailed.debug_result.reached = DebugStage::Complete;
    detailed.debug_result.forward_total_ms = 1.5f;
    detailed.debug_result.backward_total_ms = 1.3f;
    StudioDebuggerSnapshot reloaded;
    reloaded.traces.push_back(BuildStudioDebuggerRunSummaryTrace(detailed));
    Check(ApplyStudioDebuggerRunSummaryTrace(reloaded), "detailed summary applied");
    Check(reloaded.graph_summary == "Layers: 7", "graph summary restored");
    Check(reloaded.debug_result.input_description == "Train sample 17" &&
          reloaded.debug_result.params_with_grad == 5 && reloaded.debug_result.params_missing_grad == 1,
          "local step input and gradient coverage survive reopening");
    Check(reloaded.smoke_result.images.empty() && reloaded.traces.front().payload.dump().find("private-image.jpg") == std::string::npos,
          "saved run does not retain image paths from the live gallery");
    Check(reloaded.sample_summary == detailed.sample_summary, "sample summary restored");
    Check(reloaded.preflight.ready && reloaded.preflight.summary == "Preflight ready" &&
              reloaded.preflight.issues.size() == 1 &&
              reloaded.preflight.issues[0].error_code == "CW-C-0001",
          "preflight restored");
    Check(reloaded.smoke_result.supported && reloaded.smoke_result.success &&
              reloaded.smoke_result.samples_seen == 128 && reloaded.smoke_result.batches_seen == 4,
          "smoke numbers restored");
    Check(reloaded.has_debug_result && reloaded.debug_result.reached == DebugStage::Complete &&
              reloaded.debug_result.forward_total_ms == 1.5f,
          "local debug timings restored");
    Check(!std::isfinite(reloaded.debug_result.loss_value), "unknown loss stays unknown (not 0)");

    StudioDebuggerSnapshot legacy;
    Check(!ApplyStudioDebuggerRunSummaryTrace(legacy), "run without summary trace reports false");
}

} // namespace

static void TestHistoricalGraph() {
    StudioRecording graph{"project", 42,
                          {{7, 1, "Conv", {{1, 16, 0}}}, {8, 2, "Pool", {{0, 17, 0}, {0, 19, 0}}}},
                          {{7, 16, 8, 17, 0}}};
    const auto saved = StudioRecording::Decode(graph.Encode());
    graph.nodes.front().x = 42;
    Check(MatchStudioGraph(saved, graph, 8).allowed, "layout alone preserves a link");
    Check(!MatchStudioGraph(saved, graph, 9).allowed, "unknown node");
    Check(!MatchStudioGraph(StudioRecording::Decode("invalid"), graph, 8).allowed, "legacy reference only");
    auto edit = graph;
    edit.project = "another";
    Check(!MatchStudioGraph(saved, edit, 8).allowed, "same IDs in a different project");
    edit = graph;
    ++edit.revision;
    Check(!MatchStudioGraph(saved, edit, 8).allowed, "parameter edit");
    edit = graph;
    edit.edges.front()[3] = 19;
    auto result = MatchStudioGraph(saved, edit, 8);
    Check(!result.allowed && result.changed.size() == 2 && result.route_checked, "same nodes rewired");
    edit.edges.front()[3] = 999;
    Check(!MatchStudioGraph(saved, edit, 8).route_checked, "invalid pin");
    edit = graph;
    edit.nodes.push_back(graph.nodes.front());
    Check(!MatchStudioGraph(saved, edit, 8).allowed, "duplicate ID");

    LiveMarker marker{graph, {{8, 1, false, {0}}}};
    auto mixed = marker;
    mixed.watches.push_back({8, 1, true, {1, 0.25f}});
    mixed.watches.front().rule.enabled = false;
    Check(!mixed.Observes(false) && mixed.Observes(true), "mute is local to one pass");
    Check(mixed.watches.back().rule.Breach() && !marker.watches.front().rule.Breach(),
          "a call pause and a numerical breach have distinct presentation");
    StudioLiveDebug missing(marker);
    missing.Bind("unmapped", {});
    Check(!missing.Armed(), "unmapped marker cannot block");
    auto multiple = marker;
    multiple.watches.push_back({13, 3, false, {2}});
    StudioLiveDebug extra(multiple);
    extra.Bind("additional", {{3, 0, 13, "Additional"}});
    Check(extra.Armed() && !extra.Read().coverage.empty(),
          "a missing binding reports incomplete coverage without disabling the bound watch");
    mixed.watches.front().rule.enabled = true;
    StudioLiveDebug skipped(mixed);
    skipped.Bind("skipped", {{1, 0, 8, "Pool"}});
    skipped.BeginBatch(0, 1, false);
    skipped.EndPass();
    Check(skipped.Watching(true), "skipped forward call leaves the backward watch active");
    skipped.EndPass(true);
    const auto absent = skipped.Read();
    Check(!skipped.Armed() && !absent.paused && absent.calls.empty() &&
              absent.message.find("bypassed") != std::string::npos,
          "no call in either direction reports a bypass without fabricating a tensor or blocking");
    StudioLiveDebug stale(multiple);
    stale.Bind("different", {{3, 0, 14, "Other"}});
    Check(!stale.Armed(), "compiled index alone cannot bind a different node");
    StudioLiveDebug live(marker);
    live.Bind("run", {{1, 0, 8, "Pool"}});
    Check(live.Armed(), "module zero can stop");
    live.Release(true);
    live.EndPass();
    Check(!live.Armed(), "no pending step when forward bypasses the marker");
    live.RequestSample();
    Check(!live.TakeRequest(), "no capture outside pause");
    live.Boundary(true, true);
    live.RequestSample();
    Check(live.TakeRequest() && !live.TakeRequest(), "one evaluation per request");
    live.FinishSample("cancelled");
    live.Finish();
    Check(!live.Read().paused && !live.Read().can_capture, "stop releases the boundary");
}

static void TestEvaluationDetails() {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(640, 900);
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    const std::string trace = "Prediction failed.\nCUDA_ERROR_INVALID_CONTEXT(201)\n"
                              "ArrayFire Exception\n#0 compileModule\n#1 reorder\n#2 Forward";
    auto draw = [&](bool expand) {
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(260, 780));
        ImGui::Begin("Inspector");
        if (expand) {
            ImGui::PushID("Prediction");
            ImGui::PushID(trace.c_str());
            ImGui::GetStateStorage()->SetInt(ImGui::GetID("Details"), 1);
            ImGui::PopID();
            ImGui::PopID();
        }
        const float top = ImGui::GetCursorPosY();
        RenderEvaluationNotice("Prediction", trace);
        const float used = ImGui::GetCursorPosY() - top;
        ImGui::End();
        ImGui::EndFrame();
        return used;
    };
    const float collapsed = draw(false);
    const float expanded = draw(true);
    Check(collapsed > 0 && expanded > collapsed + 50, "technical details open only on request in a narrow Inspector");
    ImGui::DestroyContext();
}

// Exercise both class-index paths through the real device reduction.
void TestLossTrace() {
    const float tied[]={2.f,0.f,2.f,3.f,1.f,3.f};
    int32_t chosen[2]={};
    FirstArgmaxRows(af::array(2,3,tied)).host(chosen);
    Check(chosen[0]==0 && chosen[1]==1,"retained decisions break ties like the epoch metric");
    struct Probe final : LossTrace {
        int calls=0;
        void OnRowReduction(const Loss* owner,const char*,const af::array& rows,const af::array& weights,
                            const af::array& mask,const af::array* denominator,
                            const af::array& reduced) noexcept override {
            OnCrossEntropy(owner,rows,weights,mask,denominator,reduced,0.f);
        }
        float terms[3]{}, mass[3]{}, valid[3]{}, divisor=0, scalar=0, smooth=0;
        void OnCrossEntropy(const Loss*,const af::array& rows,const af::array& weights,
                            const af::array& mask,const af::array* denominator,
                            const af::array& reduced,float smoothing) noexcept override try {
            if (rows.elements()!=3 || weights.elements()!=3 || mask.elements()!=3) return;
            rows.host(terms);
            weights.host(mass);
            mask.host(valid);
            divisor=denominator?denominator->scalar<float>():1.f;
            scalar=reduced.scalar<float>();
            smooth=smoothing;
            ++calls;
        } catch (...) {}
    } probe;
    const float data[6]={};
    const int32_t ids[3]={0,-100,1};
    const Tensor logits({3,2},data,DataType::Float32), labels({3},ids,DataType::Int32);
    for (bool weighted:{false,true}) for (auto mode:{Reduction::Mean,Reduction::Sum,Reduction::None}) {
        CrossEntropyLoss loss(mode,-100,weighted?std::vector<float>{2,3}:std::vector<float>{},weighted?.2f:0.f);
        probe.calls=0;
        auto* prior=ExchangeLossTrace(&probe);
        auto actual=loss.Forward(logits,labels);
        ExchangeLossTrace(prior);
        if (mode==Reduction::None) {
            Check(!probe.calls,"no scalar contribution for unreduced loss");
            continue;
        }
        const auto baseline=loss.Forward(logits,labels);
        const float denom=mode==Reduction::Mean?(weighted?5.f:2.f):1.f;
        Check(probe.calls==1 && probe.divisor==denom && probe.valid[1]==0 && probe.terms[1]==0 &&
              probe.mass[0]==(weighted?2.f:1.f) && probe.smooth==(weighted?.2f:0.f) &&
              std::abs(probe.terms[0]-(weighted?2.1f:1.f)*std::log(2.f))<1e-5f &&
              std::abs((probe.terms[0]+probe.terms[2])/denom-probe.scalar)<1e-5f &&
              actual.ReadData<float>()[0]==baseline.ReadData<float>()[0],
              "mean and sum preserve smoothing, ignored rows, class weights and the original loss");
    }
    const float values[]={.1f,.2f,.3f,.4f,.5f,.6f};
    const float zeros[6]={};
    const int32_t lens[]={2,0,1};
    const Tensor predicted({3,2},values,DataType::Float32), target({3,2},zeros,DataType::Float32);
    const auto lengths=std::make_shared<SequenceLengths>(Tensor({3},lens,DataType::Int32),2);
    for (auto mode:{Reduction::Mean,Reduction::Sum,Reduction::None}) {
        const auto verify=[&](Loss& loss,const Tensor& y,float first,float mass,bool ignored) {
            probe.calls=0;
            const auto baseline=loss.Forward(predicted,y);
            auto* prior=ExchangeLossTrace(&probe);
            const auto observed=loss.Forward(predicted,y);
            ExchangeLossTrace(prior);
            const auto* a=baseline.ReadData<float>();
            const auto* b=observed.ReadData<float>();
            Check(baseline.Shape()==observed.Shape() && std::equal(a,a+baseline.NumElements(),b),
                  "trace preserves "+loss.GetName());
            if (mode==Reduction::None) {
                Check(!probe.calls,"no invented scalar for "+loss.GetName());
                return;
            }
            const auto denom=mode==Reduction::Mean?mass:1.f;
            Check(probe.calls==1 && probe.divisor==denom &&
                  std::abs(probe.terms[0]-first)<1.e-5f &&
                  (!ignored || (probe.valid[1]==0 && probe.terms[1]==0)) &&
                  std::abs((probe.terms[0]+probe.terms[1]+probe.terms[2])/denom-probe.scalar)<1.e-5f,
                  "observed row order, valid count and reduction for "+loss.GetName());
        };
        MSELoss mse(mode);
        L1Loss l1(mode);
        HuberLoss huber(2.f,mode);
        SmoothL1Loss smooth(2.f,mode);
        BCELoss bce(mode);
        BCEWithLogitsLoss logits_loss(mode);
        NLLLoss nll(mode,-100);
        for (bool mask:{false,true}) {
            for (RegressionLoss* loss:std::vector<RegressionLoss*>{&mse,&l1,&smooth,&huber})
                loss->SetSequenceLengths(mask?lengths:nullptr);
            const float mass=mask?3.f:6.f;
            verify(mse,target,.05f,mass,mask);
            verify(l1,target,.3f,mass,mask);
            verify(smooth,target,.0125f,mass,mask);
            verify(huber,target,.025f,mass,mask);
        }
        verify(bce,target,-std::log(.9f*.8f),6,false);
        verify(logits_loss,target,std::log1p(std::exp(.1f))+std::log1p(std::exp(.2f)),6,false);
        verify(nll,labels,-.1f,2,true);
    }
}

void TestValidationList() {
    namespace bh=backward_history;
    namespace vt=validation_trace;
    bh::Validation v;
    v.processed=3;
    v.heads.push_back({9,19,"Main",.3f,1.f,.5f,3.,false});
    auto& b=v.prefix.emplace_back();
    b.batch=1;
    b.rows={5,9,5};
    auto& in=b.inputs.emplace_back();
    in.targets={1,1,0};
    in.predictions={1,0,0};
    in.reduction.node=9;
    in.reduction.pin=19;
    in.reduction.terms={2,2,2};
    in.reduction.valid={1,1,1};
    in.reduction.denominator=6;
    in.pass_weight=3;
    vt::Cursor c;
    c.node=9; c.pin=19; c.row=5; c.occurrence=1;
    vt::List list(v,vt::HeadIndex(v,c),c);
    Check(list.selected==2 && list.Next()==1 && list.complete && std::abs(list.sum-.3)<1.e-6,
          "duplicate occurrence and separate batch and epoch weights");
    c.filtered=true;
    Check(!list.Visible(c),"filter clears hidden values");
    list.items[1].Select(c);
    Check(vt::List(v,0,c).Next()==SIZE_MAX,"sole mismatch disabled");
    v.processed=4;
    c.row=50;
    Check(!vt::List(v,0,c).complete && vt::List(v,0,c).selected==SIZE_MAX,"missing retained row");
    c.pin=20;
    Check(vt::HeadIndex(v,c)==SIZE_MAX,"pin mismatch is not silently remapped");
}

int main() {
    TestValidationList();
    TestLossTrace();
    namespace diff = cyxwiz::training_difference;
    diff::Request q;
    q.absolute = 0.25;
    q.relative = 0.125;
    Check(!diff::Measure(2, 2.5, q).outside && diff::Measure(2, 2.501, q).outside, "strict tolerance boundary");
    Check(diff::Measure(0, 0, q).relative == 0 && std::isinf(diff::Measure(0, 1, q).relative), "zero reference");
    Check(diff::Measure(1, 1.4, q).outside && !diff::Measure(1.4, 1, q).outside, "swap changes reference");
    Check(diff::Measure(NAN, NAN, q).outside && diff::Measure(INFINITY, INFINITY, q).outside, "nonfinite observations");
    Check(diff::Coordinate({8, 8, 8}, 267) == "[4, 1, 3]", "row-major coordinate");
    diff::Report report;
    report.rows.resize(3);
    report.rows[0].hits = {0, 32};
    report.rows[1].gap = "Missing";
    report.rows[2].hits = {337};
    Check(report.Next({0, 31}, false).offset == 32 && report.Next({0, 32}, false).row == 2 &&
          report.Next({2, 337}, true).offset == 32 && report.Next({0, 0}, true).row == -1 &&
          report.Next({2, 337}, false).row == -1, "navigate across gaps without wrapping");
    {
        namespace fs = std::filesystem;
        const auto path = fs::temp_directory_path() /
            ("studio-compare-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!fs::create_directory(path)) return EXIT_FAILURE;
        ScopedDebugRunRootOverrideForTesting store(path);
        {
            TrainingRunRecord legacy;
            legacy.run_id = "untyped";
            legacy.epochs = {{1, 1.25f, 0.f, .99f, 0.f}};
            legacy.trace.available = true;
            legacy.trace.assigned = {1, 1, 1};
            legacy.trace.groups = {"Whole classes", 3, 3, 1, 0, {0, 0, 0}, {}, {{3, 0, 0}}};
            legacy.trace.windows = {3, 4, 1, 0, {{0, 4, 5, 0}, {1, 6, 7, 0}, {2, 8, 9, 0}}};
            const auto before = SavedRunRevision::Current();
            Check(!SaveTrainingRunRecord(TrainingRunRecord{}) && SavedRunRevision::Current() == before,
                  "failed writes leave saved runs current");
            Check(SaveTrainingRunRecord(legacy), "save untyped metrics");
            const auto first = SavedRunRevision::Current();
            Check(first != before, "a hidden debugger can detect a completed run");
            Check(SaveTrainingRunRecord(legacy) && SavedRunRevision::Current() != first,
                  "an update to the same run invalidates an older scan");
            const auto latest = SavedRunRevision::Current();
            const auto old = LoadTrainingRunRecord(legacy.run_id);
            Check(latest == SavedRunRevision::Current(), "reading history does not cause a rescan");
            Check(old && old->trace.available && !old->trace.groups.Valid() && !old->trace.windows.total &&
                  !old->trace.pairs.Available(), "contradictory assignments drop only optional evidence");
            Check(old && old->Metric() == RunMetric::Unknown && !old->epochs.front().train_metric &&
                  !old->epochs.front().val_metric && old->epochs.front().val_loss == .99f,
                  "ambiguous untyped zero keeps loss without inventing a score");
        }
        q = {"reference", "candidate", path};
        StudioRecording graph;
        graph.project = StudioProjectKey(path);
        graph.revision = 42;
        graph.nodes = {{7, 1, "Shared"}};
        auto save = [&](const std::string& id, float input, bool omit, bool gradients = true) {
            TrainingRunRecord run;
            run.run_id = id;
            run.studio_graph = graph.Encode();
            run.epochs = {{1}, {2}};
            run.scores.kind = RunMetric::Concordance;
            run.epochs[0].train_metric = 0.f;
            run.epochs[0].log_line = "Epoch one";
            run.epochs[1].val_loss = .05f;
            run.epochs[1].val_no_pairs = true;
            run.scores.best = ReportScore(run.scores.kind, 1, .1f, 0, 0, 0, .731f, "detail");
            run.label_values = {1};
            run.label_shape = {1};
            run.trace.available = true;
            run.trace.dataset = "source-key";
            run.trace.source_nodes = {1, 5, 9};
            run.trace.evaluation_source = 5;
            run.trace.source_parts = {{0, 0}, {}, {2, -1}};
            run.trace.evaluation_parts = {1};
            run.trace.evaluation_rows = {0};
            run.trace.indexed = 12;
            run.trace.before_split = 1;
            run.trace.after_split = 1;
            run.trace.excluded_before = {11};
            run.trace.excluded_after = {7};
            run.trace.assigned = {1, 1, 1};
            run.trace.pairs.validation.kind = sample_trace::PairCheck::IdentifierClear;
            run.trace.pairs.test.kind = sample_trace::PairCheck::ExactLimit;
            run.trace.groups = {"Manifest groups", 3, 3, 2, 1, {1, 0, 0}, {.5, .25, .25}, {{1, 1, 0}, {0, 0, 1}}};
            run.trace.windows = {3, 4, 1, 0, {{0, 4, 6, 0}, {1, 5, 7, 1}, {2, 8, 10, 2}}};
            Check(SaveTrainingRunRecord(run), "save numerical difference run");
            const auto summary = LoadTrainingRunRecord(id, CaptureRead::History);
            Check(summary && summary->epochs.size() == run.epochs.size() &&
                  summary->studio_graph == run.studio_graph && summary->scores.best.value == .731f &&
                  summary->trace.dataset.empty() && summary->label_values.empty(),
                  "history keeps identity and scores without restoring samples or traces");
            const auto restored = LoadTrainingRunRecord(id);
            Check(restored && restored->Metric() == RunMetric::Concordance &&
                  restored->scores.best.value == .731f && restored->epochs[0].train_metric == 0.f &&
                  restored->epochs[0].log_line == "Epoch one" && !restored->epochs[0].val_loss &&
                  restored->epochs[1].val_no_pairs && !restored->epochs[1].val_metric &&
                  restored->epochs[1].val_loss == .05f, "epoch metric presence and original messages survive restart");
            Check(restored && restored->trace.dataset == run.trace.dataset &&
                  restored->trace.source_nodes == run.trace.source_nodes &&
                  restored->trace.source_parts == run.trace.source_parts &&
                  restored->trace.evaluation_source == 5 && restored->trace.indexed == 12 &&
                  restored->trace.excluded_before == run.trace.excluded_before &&
                  restored->trace.excluded_after == run.trace.excluded_after,
                  "preserve split sources and exclusions across restart");
            Check(restored && restored->trace.groups.Complete() && restored->trace.groups.shared == 1 &&
                  restored->trace.windows.Complete() && sample_trace::WindowPairs(restored->trace.windows).size() == 1 &&
                  sample_trace::PairVerified(restored->trace.pairs.validation) &&
                  restored->trace.pairs.test.kind == sample_trace::PairCheck::ExactLimit,
                  "role checks, anonymous groups and target overlaps survive restart");
            for (int epoch : {1, 2}) {
                std::vector<CapturedLayer> layers;
                for (size_t call : {0, 1, 2}) {
                    if (omit && call == 1 && epoch == 1) continue;
                    auto& layer = layers.emplace_back();
                    layer.node_id = 7;
                    layer.node_name = "Shared";
                    layer.invocation = call;
                    auto x = Tensor::Ones({1, 2}), y = Tensor::Zeros({1, 2});
                    x.MutableData<float>()[0] = input;
                    if (id == q.b && epoch == 2 && call == 2) y.MutableData<float>()[1] = .25f;
                    layer.tensors.push_back({CapturedTensorRole::Input, "input", x});
                    layer.tensors.push_back({CapturedTensorRole::Output, "output", y});
                    // Same module, different holding invocation. Order and call number
                    // must not be used as the identity of a parameter gradient.
                    if (gradients && call == (id == q.a ? 0u : 2u)) {
                        layer.tensors.push_back({CapturedTensorRole::Gradient, "weight", y});
                        if (!omit || epoch == 2)
                            layer.tensors.push_back({CapturedTensorRole::Gradient, "bias", x});
                    }
                }
                LayerCaptureOptions options;
                options.gradients = gradients;
                const auto before_capture = SavedRunRevision::Current();
                Check(SaveLayerCapture(LayerCapture(options, std::move(layers), 0, 0), id, EpochCaptureLabel(epoch)),
                      "save repeated layer calls");
                Check(before_capture != SavedRunRevision::Current(), "published capture updates the run list");
            }
        };
        save(q.a, 1, false);
        save(q.b, 1, true);
        {
            const auto labels = ListLayerCaptureInfo(q.a, CaptureRead::History);
            const auto full = ListLayerCaptureInfo(q.a);
            Check(labels.size() == 2 && full.size() == labels.size(), "history lists every epoch");
            for (size_t i = 0; i < full.size(); ++i)
                Check(labels[i].label == full[i].label && labels[i].epoch == full[i].epoch &&
                      labels[i].bytes == 0 && full[i].bytes > 0, "only opened captures measure disk usage");
        }
        {
            namespace bh = cyxwiz::backward_history;
            auto pins = q;
            pins.kind = diff::Kind::History;
            Check(diff::Compare(pins).blocked, "older runs never invent backward order");
            bh::Pass a;
            a.run = q.a;
            a.batch = a.epoch = 1;
            a.rows = {9, 4};
            a.weights = {1};
            bh::Event e;
            e.node = 7;
            e.shape = {2, 80};
            e.count = 160;
            e.values.assign(128, .5f);
            a.events.push_back(e);
            e.input = true;
            a.events.push_back(e);
            bh::Save(a);
            const auto standalone = diff::Compare(pins);
            Check(standalone.observed_only, "B without history permits A inspection only");
            Check(standalone.rows.at(0).output == "Output slot 1" && standalone.rows.at(1).output == "Input slot 1",
                  "legacy slot zero must never look like a directed canvas pin");
            const auto legacy = bh::Load(a.run, 1);
            Check(legacy && !legacy->columns && legacy->scores.empty(), "old pin capture has no inferred scores");
            Check(legacy->losses.empty() && legacy->transforms.empty(),"older batches have no inferred details");
            bh::RowLoss term{7,9,true,2.f,.25f,.1f,{.5f,0.f},{2.f,0.f},{1.f,0.f}};
            a.losses={term};
            a.transforms={{"Crop","8 x 8","4 x 4",{"x 1","x 2"}}};
            bh::Save(a);
            const auto detail=bh::Load(a.run,1);
            Check(detail && detail->transforms.at(0).decisions.at(1)=="x 2" &&
                  bh::Contribution(detail->losses.at(0),0,.5f)==.125 &&
                  bh::Contribution(detail->losses.at(0),1,1.f)==0.,
                  "slot decisions, weighted mean and ignored rows survive replay");
            term.denominator=0;
            Check(!bh::Contribution(term,0,1.f),"undefined mean remains unavailable");
            bh::Pass fork;
            e.source=7;
            e.output=9;
            e.values={.1f};
            fork.events={e,e};
            e.input=false;
            e.pin=9;
            e.values={.2f};
            fork.events.push_back(e);
            Check(bh::CheckBranch(fork,2,0,{0,1})->matches && !bh::CheckBranch(fork,2,1,{0,1}),
                  "branch checks require every term at the selected offset");
            fork.events[2].values[0]=.3f;
            Check(!bh::CheckBranch(fork,2,0,{0,1})->matches,"mismatched sum fails");
            fork.truncated=true;
            Check(!bh::CheckBranch(fork,2,0,{0,1}),"truncated pass has no branch verdict");
            a.events[0].pin = 12;
            a.events[1].pin = 11;
            a.columns = 2;
            a.scores = {-1.f, 2.f, 3.f, 4.f};
            a.targets = {1.f, 0.f};
            bh::Save(a);
            const auto saved = bh::Load(a.run, 1);
            Check(saved && saved->columns == 2 && saved->scores == a.scores && saved->targets == a.targets &&
                  saved->rows == a.rows, "opt-in class targets stay aligned with row order");
            auto b = a;
            b.run = q.b;
            std::swap(b.events[0], b.events[1]);
            b.events[0].values[9] = .75f;
            bh::Save(b);
            auto paired = diff::Compare(pins);
            Check(paired.rows.at(0).output == "OUT 12" && paired.rows.at(1).output == "IN 11",
                  "backward history uses the live directed pin IDs even for the first slot");
            Check(paired.reordered && !paired.blocked && paired.partial == 2 && paired.hits == 1 &&
                  paired.first.row == 1 && paired.first.offset == 9 && paired.rows[1].other_order == 1,
                  "order differs but identity and partial coverage survive");
            b.events.pop_back();
            bh::Save(b);
            Check(diff::Compare(pins).gaps == 1, "unmatched pin is a gap");
            std::swap(b.rows[0], b.rows[1]);
            bh::Save(b);
            Check(diff::Compare(pins).blocked, "ordered training batch identity is required");
        }
        auto result = diff::Compare(q);
        Check(result.uncertain && !result.blocked && result.values == 10 && result.gaps == 1 &&
              result.hits == 1 && result.first.row == 5 && result.first.offset == 1,
              "missing repeated call stays a gap before first difference");
        q.epoch = 2;
        q.absolute = .25;
        result = diff::Compare(q);
        Check(result.values == 6 && !result.gaps && !result.hits, "epoch filter and exact threshold");
        q.kind = diff::Kind::Gradients;
        result = diff::Compare(q);
        Check(result.values == 4 && result.gaps == 0 && !result.hits, "gradient threshold equality passes");
        q.absolute = 0;
        q.epoch = 0;
        result = diff::Compare(q);
        Check(result.modules.size() == 2 && result.gradient_tensors == 4 && result.paired_gradients == 3 &&
              result.modules[0].paired == 1 && result.modules[1].paired == 2 && result.modules[1].target == 3 &&
              result.rows[0].output == "bias" && result.rows[0].gap == "Missing in B" &&
              result.values == 6 && result.gaps == 1 && result.hits == 1 &&
              result.first.row == 3 && result.first.offset == 1 && result.rows[3].call == 0,
              "gradient identities, scan order, coverage and first observation across repeated calls");
        std::swap(q.a, q.b);
        result = diff::Compare(q);
        Check(result.gaps == 1 && result.rows.front().gap == "Missing in A", "gradient gap follows reference swap");
        std::swap(q.a, q.b);
        save(q.b, 1, false, false);
        result = diff::Compare(q);
        Check(result.values == 0 && result.gaps == 2 && result.modules.empty() &&
              result.rows.front().gap.find("unavailable in B") != std::string::npos, "gradient capture off is unavailable");
        q.kind = diff::Kind::Outputs;
        Check(diff::Compare(q).values == 12, "disabled gradients leave outputs intact");
        q.kind = diff::Kind::Gradients;
        save(q.b, 2, false);
        Check(diff::Compare(q).blocked, "gradient evaluation batch mismatch");
        q.kind = diff::Kind::Outputs;
        Check(diff::Compare(q).blocked, "mismatched first input blocks comparison");
        ++graph.revision;
        save(q.b, 1, false);
        Check(diff::Compare(q).blocked, "edited graph blocks comparison");
        q.kind = diff::Kind::Gradients;
        Check(diff::Compare(q).blocked, "edited graph blocks gradient comparison");
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TestEvaluationDetails();
    const auto notice = EvaluationSummary("Conv2DLayer::Forward failed\nCUDA_ERROR_INVALID_CONTEXT(201)\n#0 file.cpp");
    Check(notice.find("CUDA") != std::string::npos && notice.find("file.cpp") == std::string::npos &&
          notice.find("201") == std::string::npos, "CUDA errors keep traces and error codes in Details");
    Check(!EvaluationSummary("Prediction failed.\nbackend exception").empty() &&
          !EvaluationSummary("ArrayFire error 998").empty(), "technical failures get a concise summary");
    Check(EvaluationSummary("the run did not keep the model's input").empty(),
          "capture advice remains visible");
    const auto dense = studio_optimizer::ParseParameter("layer4.weight");
    const auto conv = studio_optimizer::ParseParameter("layer0.weights");
    Check(dense && dense->ReplayKey() == "parameter/weight" &&
          dense->Matches(4, 10, 10, "weight", {128,128}, {128,128}) &&
          !dense->Matches(5, 10, 10, "weight", {128,128}, {128,128}) &&
          !dense->Matches(4, 9, 10, "weight", {128,128}, {128,128}) &&
          !dense->Matches(4, 10, 10, "bias", {128}, {128}) &&
          !dense->Matches(4, 10, 10, "weight", {64,256}, {128,128}),
          "optimizer follows only the exact module, owner, parameter and axes");
    Check(conv && conv->ReplayKey() == "parameter/weight" &&
          conv->Matches(0, 6, 6, "weights", {3,3,1,8}, {3,3,1,8}),
          "convolution keeps the original tensor name while using the replay alias");
    Check(!studio_optimizer::ParseParameter("layer4.") && !studio_optimizer::ParseParameter("layer4x.weight") &&
          !studio_optimizer::ParseParameter("layer-1.bias"), "reject malformed checkpoint keys");
    TestHistoricalGraph();
    TrainingTraceSummary summary;
    summary.run_id = "training";
    summary.latest_epoch = 6;
    TrainingTraceEvent batch;
    batch.epoch = 6;
    batch.batch = batch.total_batches = 45;
    summary.recent_events = {batch, TrainingTraceEvent{}};
    Check(DebuggerBatchLabel(summary) == "Last recorded batch 45/45", "keep batch separate from evaluation");
    summary.latest_epoch = 7;
    Check(DebuggerBatchLabel(summary) == "No batch recorded", "do not reuse another epoch");
    summary.latest_batch = 7;
    summary.latest_total_batches = 45;
    Check(DebuggerBatchLabel(summary) == "Batch 7/45", "use current batch when present");
    const auto narrow = PlanDebuggerPanes(650, 547, true, true);
    Check(narrow.compact && narrow.outline == 0 && narrow.inspector == 0, "compact workspace");
    const auto mock = PlanDebuggerPanes(931, 360, true, true);
    Check(mock.compact && !mock.inspector && !mock.outline, "931px workspace gets full width");
    Check(PlanDebuggerPanes(1060, 360, true, true).compact &&
          PlanDebuggerPanes(1061, 360, true, true).inspector == 360, "inspector breakpoint");
    Check(!PlanDebuggerPanes(1310, 360, true, true).outline &&
          PlanDebuggerPanes(1311, 360, true, true).outline > 0, "outline breakpoint");
    Check(DebuggerMapColumns(870, 8) == 4 && DebuggerMapColumns(500, 8) == 2 &&
          DebuggerMapColumns(118, 8) == 1 && DebuggerMapColumns(1500, 1) == 1, "labelled channel tiles");
    const auto stats = SummarizeReplayValues({-2.f, 0.f, 5.f, std::numeric_limits<float>::infinity()});
    Check(stats.finite == 3 && stats.minimum == -2 && stats.maximum == 5 && stats.zeros == 1 &&
          stats.mean == 1 && !SummarizeReplayValues({}).finite, "finite tensor statistics");
    Check(std::string(ReplayOperationHint("Pool")).find("regions") != std::string::npos &&
          std::string(ReplayOperationHint("Custom")).find("Offsets") != std::string::npos, "operation help");
    const auto wide = PlanDebuggerPanes(1720, 547, true, true);
    Check(wide.outline > 0 && wide.inspector == 547, "restore custom inspector width");
    Check(PlanDebuggerPanes(1100, 620, false, false).inspector == 0, "manual hiding");
    Check(ReplayStep(1, 1, 7) == 2 && ReplayStep(1, -1, 7) == 0, "ReLU to Pool and Conv");
    Check(ReplayStep(0, -1, 7) == -1 && ReplayStep(6, 1, 7) == -1 && ReplayStep(0, 1, 0) == -1,
          "do not cross capture boundaries");
    Check(NearestReplayEpoch({1, 2, 3, 4, 5, 6}, 0.4f) == 3 &&
          NearestReplayEpoch({1, 2, 6}, 0.6f) == 6 && NearestReplayEpoch({}, 0.f) == -1,
          "seek sparse metric curves");
    TestModeAndStateKeysRoundTrip();
    TestSmokeCapabilityBeforeDispatch();
    TestStepPlans();
    TestOutcomeAggregation();
    TestTraceStatusVocabulary();
    TestTrainingProvenance();
    TestTrainingTraceCompletion();
    TestStatusLine();
    TestGraphLayout();
    TestNodeAggregation();
    TestRunSummaryRoundTrip();
    if (g_failures != 0) {
        std::cerr << g_failures << " studio debugger presentation check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "studio debugger presentation contract passed\n";
    return EXIT_SUCCESS;
}
