#include "studio_debugger_presentation.h"
#include "loss_node_types.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <set>

namespace cyxwiz {
namespace {

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

std::string FormatSeconds(double seconds) {
    char buffer[32];
    if (seconds < 60.0) {
        std::snprintf(buffer, sizeof(buffer), "%.1f s", seconds);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%d min %d s",
                      static_cast<int>(seconds) / 60, static_cast<int>(seconds) % 60);
    }
    return buffer;
}

StudioDebuggerStep Step(const char* id, const char* name, bool required = true) {
    StudioDebuggerStep step;
    step.id = id;
    step.name = name;
    step.required = required;
    return step;
}

std::string UpperFirstBackend(const std::string& backend) {
    const std::string lower = Lower(backend);
    if (lower.find("cuda") != std::string::npos) return "CUDA";
    if (lower.find("opencl") != std::string::npos) return "OpenCL";
    if (lower.find("oneapi") != std::string::npos) return "oneAPI";
    if (lower.find("cpu") != std::string::npos) return "CPU";
    return backend;
}

} // namespace

const char* StudioDebuggerRunModeLabel(StudioDebuggerRunMode mode) {
    switch (mode) {
        case StudioDebuggerRunMode::FullWorkflow: return "Full Workflow";
        case StudioDebuggerRunMode::Preflight: return "Preflight";
        case StudioDebuggerRunMode::LocalDebug: return "Local Debug";
        case StudioDebuggerRunMode::SmokeRun: return "Smoke Run";
        case StudioDebuggerRunMode::RuntimeTrace: return "Runtime Trace";
    }
    return "Full Workflow";
}

const char* StudioDebuggerRunModeKey(StudioDebuggerRunMode mode) {
    switch (mode) {
        case StudioDebuggerRunMode::FullWorkflow: return "full_workflow";
        case StudioDebuggerRunMode::Preflight: return "preflight";
        case StudioDebuggerRunMode::LocalDebug: return "local_debug";
        case StudioDebuggerRunMode::SmokeRun: return "smoke_run";
        case StudioDebuggerRunMode::RuntimeTrace: return "runtime_trace";
    }
    return "full_workflow";
}

bool ParseStudioDebuggerRunModeKey(const std::string& key, StudioDebuggerRunMode& mode) {
    for (auto candidate : {StudioDebuggerRunMode::FullWorkflow, StudioDebuggerRunMode::Preflight,
                           StudioDebuggerRunMode::LocalDebug, StudioDebuggerRunMode::SmokeRun,
                           StudioDebuggerRunMode::RuntimeTrace}) {
        if (key == StudioDebuggerRunModeKey(candidate)) {
            mode = candidate;
            return true;
        }
    }
    return false;
}

const char* StudioDebuggerOutcomeLabel(StudioDebuggerOutcome outcome) {
    switch (outcome) {
        case StudioDebuggerOutcome::NotStarted: return "Not started";
        case StudioDebuggerOutcome::Running: return "Running";
        case StudioDebuggerOutcome::Passed: return "Passed";
        case StudioDebuggerOutcome::Partial: return "Partial coverage";
        case StudioDebuggerOutcome::NeedsAttention: return "Needs attention";
        case StudioDebuggerOutcome::Failed: return "Failed";
        case StudioDebuggerOutcome::Stopped: return "Stopped";
        case StudioDebuggerOutcome::Unsupported: return "Unsupported";
    }
    return "Not started";
}

const char* StudioDebuggerOutcomeKey(StudioDebuggerOutcome outcome) {
    switch (outcome) {
        case StudioDebuggerOutcome::NotStarted: return "not_started";
        case StudioDebuggerOutcome::Running: return "running";
        case StudioDebuggerOutcome::Passed: return "passed";
        case StudioDebuggerOutcome::Partial: return "partial";
        case StudioDebuggerOutcome::NeedsAttention: return "needs_attention";
        case StudioDebuggerOutcome::Failed: return "failed";
        case StudioDebuggerOutcome::Stopped: return "stopped";
        case StudioDebuggerOutcome::Unsupported: return "unsupported";
    }
    return "not_started";
}

bool ParseStudioDebuggerOutcomeKey(const std::string& key, StudioDebuggerOutcome& outcome) {
    for (auto candidate : {StudioDebuggerOutcome::NotStarted, StudioDebuggerOutcome::Running,
                           StudioDebuggerOutcome::Passed, StudioDebuggerOutcome::NeedsAttention,
                           StudioDebuggerOutcome::Failed, StudioDebuggerOutcome::Stopped,
                           StudioDebuggerOutcome::Unsupported, StudioDebuggerOutcome::Partial}) {
        if (key == StudioDebuggerOutcomeKey(candidate)) {
            outcome = candidate;
            return true;
        }
    }
    return false;
}

DebuggerTone StudioDebuggerOutcomeTone(StudioDebuggerOutcome outcome) {
    switch (outcome) {
        case StudioDebuggerOutcome::Passed: return DebuggerTone::Success;
        case StudioDebuggerOutcome::Partial: return DebuggerTone::Warning;
        case StudioDebuggerOutcome::NeedsAttention: return DebuggerTone::Warning;
        case StudioDebuggerOutcome::Failed: return DebuggerTone::Danger;
        case StudioDebuggerOutcome::Running: return DebuggerTone::Info;
        case StudioDebuggerOutcome::Stopped: return DebuggerTone::Warning;
        case StudioDebuggerOutcome::Unsupported: return DebuggerTone::Muted;
        case StudioDebuggerOutcome::NotStarted: return DebuggerTone::Muted;
    }
    return DebuggerTone::Muted;
}

const char* StudioDebuggerStepStateLabel(StudioDebuggerStepState state) {
    switch (state) {
        case StudioDebuggerStepState::Pending: return "Waiting";
        case StudioDebuggerStepState::Running: return "Running";
        case StudioDebuggerStepState::Passed: return "Passed";
        case StudioDebuggerStepState::Warning: return "Needs attention";
        case StudioDebuggerStepState::Failed: return "Failed";
        case StudioDebuggerStepState::Skipped: return "Skipped";
        case StudioDebuggerStepState::Unsupported: return "Unsupported";
        case StudioDebuggerStepState::Stopped: return "Stopped";
    }
    return "Waiting";
}

const char* StudioDebuggerStepStateKey(StudioDebuggerStepState state) {
    switch (state) {
        case StudioDebuggerStepState::Pending: return "pending";
        case StudioDebuggerStepState::Running: return "running";
        case StudioDebuggerStepState::Passed: return "passed";
        case StudioDebuggerStepState::Warning: return "warning";
        case StudioDebuggerStepState::Failed: return "failed";
        case StudioDebuggerStepState::Skipped: return "skipped";
        case StudioDebuggerStepState::Unsupported: return "unsupported";
        case StudioDebuggerStepState::Stopped: return "stopped";
    }
    return "pending";
}

bool ParseStudioDebuggerStepStateKey(const std::string& key, StudioDebuggerStepState& state) {
    for (auto candidate : {StudioDebuggerStepState::Pending, StudioDebuggerStepState::Running,
                           StudioDebuggerStepState::Passed, StudioDebuggerStepState::Warning,
                           StudioDebuggerStepState::Failed, StudioDebuggerStepState::Skipped,
                           StudioDebuggerStepState::Unsupported, StudioDebuggerStepState::Stopped}) {
        if (key == StudioDebuggerStepStateKey(candidate)) {
            state = candidate;
            return true;
        }
    }
    return false;
}

DebuggerTone StudioDebuggerStepStateTone(StudioDebuggerStepState state) {
    switch (state) {
        case StudioDebuggerStepState::Passed: return DebuggerTone::Success;
        case StudioDebuggerStepState::Warning: return DebuggerTone::Warning;
        case StudioDebuggerStepState::Failed: return DebuggerTone::Danger;
        case StudioDebuggerStepState::Running: return DebuggerTone::Info;
        case StudioDebuggerStepState::Stopped: return DebuggerTone::Warning;
        case StudioDebuggerStepState::Pending:
        case StudioDebuggerStepState::Skipped:
        case StudioDebuggerStepState::Unsupported:
            return DebuggerTone::Muted;
    }
    return DebuggerTone::Muted;
}

const char* StudioDebuggerDomainLabel(PreprocessingDomain domain) {
    switch (domain) {
        case PreprocessingDomain::Tabular: return "Tabular";
        case PreprocessingDomain::Image: return "Image";
        case PreprocessingDomain::Audio: return "Audio";
        case PreprocessingDomain::Text: return "Text";
        case PreprocessingDomain::TimeSeries: return "Time series";
        case PreprocessingDomain::General: return "General";
    }
    return "Unknown";
}

SmokeCapability EvaluateSmokeCapability(const std::string& graph_domain) {
    SmokeCapability capability;
    const std::string domain = Lower(graph_domain);
    capability.image_pipeline = domain == "image";
    capability.supported = capability.image_pipeline || domain == "text" || domain == "audio" ||
                           domain == "tabular" || domain == "time series";
    if (!capability.supported) {
        capability.reason = "Smoke Run needs a supported training source.";
        capability.alternative = "Use Preflight to check the graph or Local Debug to inspect one step.";
    }
    return capability;
}

SmokeCapability CompiledSmokeCapability(const TrainingConfiguration& config) {
    auto result = EvaluateSmokeCapability(StudioDebuggerDomainLabel(
        config.is_time_series ? PreprocessingDomain::TimeSeries : config.preprocessing_domain));
    result.batch_size = std::clamp(config.batch_size, 1, 32);
    if (config.losses.size() > 1)
        result.local_refusal = "Local Debug inspects one loss. Use Preflight to check all connected heads.";
    else if (config.loss_type == gui::NodeType::PreferencePairLoss)
        result.local_refusal = "Local Debug cannot supply both answers and a frozen reference model. Use Train.";
    else if (config.sequence_batch.enabled)
        result.local_refusal = "Local Debug cannot select a masked sequence. Use Smoke Run to inspect real tokens and targets.";
    if (config.sequence_batch.enabled && !result.supported) {
        // The compiled sequence reader owns tokens, lengths and masked targets.
        result.supported = true;
        result.reason.clear();
        result.alternative.clear();
    }
    const auto refuse = [&](const std::string& why) {
        if (!result.reason.empty()) result.reason += " ";
        result.reason += why;
    };
    if (config.loss_type == gui::NodeType::PreferencePairLoss)
        refuse("A preference update needs both answers, their masks and a frozen reference model.");
    if (config.sequence_batch.enabled && (config.HasFields() || config.losses.size() > 1 ||
        config.is_time_series || config.metric_sampling != MetricSampling::None))
        refuse("Token batches require one token objective and one aligned source.");
    if (config.HasFields() && config.preprocessing_domain != PreprocessingDomain::Audio)
        refuse("Named inputs need a reader that binds every part to the same source row.");
    if (LossComparesRows(config.loss_type)) {
        result.alternative = "Use Local Debug for same-split peers or Train for a larger risk set.";
        if (config.sequence_batch.enabled || config.HasFields() || config.losses.size() > 1 ||
            config.metric_sampling != MetricSampling::None || config.balance_classes ||
            config.preprocessing_domain != PreprocessingDomain::Tabular || config.is_time_series)
            refuse("Cox requires one complete, unresampled Train cohort.");
    }
    if (config.losses.size() > 1) {
        const auto& plan = config.graph_plan;
        if (!plan.available || plan.heads.size() != config.losses.size()) {
            refuse("The compiled graph does not bind every loss head.");
        } else for (size_t i = 0; i < plan.heads.size(); ++i) {
            const auto& head = plan.heads[i];
            const auto& loss = config.losses[i];
            const auto bound = [&](int pin) {
                return pin >= 0 && std::count_if(plan.edges.begin(), plan.edges.end(), [&](const auto& edge) {
                    return edge.to_node_id == head.loss_node_id && edge.to_pin_id == pin;
                }) == 1;
            };
            if (loss.node_id != head.loss_node_id || head.prediction_pin_id != loss.prediction_pin_id ||
                !bound(head.prediction_pin_id) || !bound(head.label_target_pin_id))
                refuse("Check the prediction and target links for loss #" + std::to_string(loss.node_id) + ".");
        }
    }
    if (!result.reason.empty()) {
        result.supported = false;
        if (result.alternative.empty()) result.alternative = "Use Preflight to check the graph, then Train.";
    }
    return result;
}

StudioDebuggerStep RuntimeCoverage(const TrainingTraceSummary& trace, bool historical, bool heartbeat) {
    auto step = Step("runtime", "Runtime evidence");
    const bool observed = trace.available && (!trace.recent_events.empty() || !trace.loader_events.empty() ||
        !trace.stage_timings.empty() || trace.transfer_event_count || trace.synchronization_event_count ||
        trace.arrayfire_host_sync_count || trace.provider_dispatch_count || trace.host_upload_count);
    step.state = observed && !historical ? StudioDebuggerStepState::Passed : StudioDebuggerStepState::Warning;
    if (observed) step.detail = std::string(historical ? "Historical events only · " : "Live events · ") + trace.run_id;
    else if (trace.available) step.detail = "Training summary only. No runtime events were recorded.";
    else step.detail = heartbeat ? "Crash heartbeat only. No training events." : "No runtime evidence available.";
    return step;
}

std::string DebuggerRunScope(const StudioDebuggerSnapshot& session) {
    std::string label = StudioDebuggerRunModeLabel(session.mode);
    if (session.mode == StudioDebuggerRunMode::Preflight) {
        const bool pipeline = std::any_of(session.steps.begin(), session.steps.end(),
            [](const auto& step) { return step.id == "pipeline"; });
        label += pipeline ? " + Data Pipeline Check" : " · Configuration";
    } else if (session.mode == StudioDebuggerRunMode::SmokeRun || session.mode == StudioDebuggerRunMode::FullWorkflow) {
        label += " · Target " + std::to_string(session.smoke_result.requested_samples);
    }
    return label;
}

std::vector<StudioDebuggerStep> PlanStudioDebuggerSteps(
    StudioDebuggerRunMode mode, const SmokeCapability& smoke, bool pipeline) {
    std::vector<StudioDebuggerStep> steps;
    const auto add_local = [&](bool required) {
        auto step = Step("local_debug", "Local Debug", required || smoke.local_refusal.empty());
        if (!smoke.local_refusal.empty()) {
            step.state = StudioDebuggerStepState::Unsupported;
            step.detail = smoke.local_refusal;
        }
        steps.push_back(std::move(step));
    };
    const auto add_smoke = [&](bool required_when_supported) {
        StudioDebuggerStep step = Step("smoke", "Smoke Run", required_when_supported);
        if (!smoke.supported) {
            step.state = StudioDebuggerStepState::Unsupported;
            step.detail = smoke.reason;
        }
        steps.push_back(step);
    };
    switch (mode) {
        case StudioDebuggerRunMode::FullWorkflow:
            steps.push_back(Step("compile", "Compile"));
            steps.push_back(Step("preflight", "Preflight"));
            // In Full Workflow an unsupported Smoke Run is skipped, not failed.
            add_smoke(smoke.supported);
            if (!smoke.supported) steps.back().required = false;
            add_local(false);
            steps.push_back(Step("runtime", "Runtime evidence", false));
            break;
        case StudioDebuggerRunMode::Preflight:
            steps.push_back(Step("compile", "Compile"));
            steps.push_back(Step("preflight", "Preflight"));
            if (pipeline) steps.push_back(Step("pipeline", "Data Pipeline Check"));
            break;
        case StudioDebuggerRunMode::LocalDebug:
            steps.push_back(Step("compile", "Compile"));
            steps.push_back(Step("preflight", "Preflight"));
            add_local(true);
            break;
        case StudioDebuggerRunMode::SmokeRun:
            steps.push_back(Step("compile", "Compile"));
            steps.push_back(Step("preflight", "Preflight"));
            add_smoke(true);
            break;
        case StudioDebuggerRunMode::RuntimeTrace:
            steps.push_back(Step("runtime", "Runtime evidence"));
            break;
    }
    return steps;
}

StudioDebuggerOutcome AggregateStudioDebuggerOutcome(
    const std::vector<StudioDebuggerStep>& steps, bool stopped, bool has_warnings) {
    bool partial = false;
    bool any_run = false;
    bool any_required_failed = false;
    bool any_warning = has_warnings;
    bool any_required_passed = false;
    bool required_unsupported = false;
    bool any_running = false;
    for (const auto& step : steps) {
        if ((!step.required && (step.state == StudioDebuggerStepState::Unsupported ||
                                step.state == StudioDebuggerStepState::Skipped)) ||
            (step.id == "runtime" && step.state == StudioDebuggerStepState::Warning)) partial = true;
        switch (step.state) {
            case StudioDebuggerStepState::Running:
                any_running = true;
                break;
            case StudioDebuggerStepState::Passed:
                any_run = true;
                if (step.required) any_required_passed = true;
                break;
            case StudioDebuggerStepState::Warning:
                any_run = true;
                any_warning = true;
                if (step.required) any_required_passed = true;
                break;
            case StudioDebuggerStepState::Failed:
                any_run = true;
                if (step.required) any_required_failed = true;
                else any_warning = true;
                break;
            case StudioDebuggerStepState::Unsupported:
                if (step.required) required_unsupported = true;
                break;
            case StudioDebuggerStepState::Stopped:
                stopped = true;
                break;
            case StudioDebuggerStepState::Pending:
            case StudioDebuggerStepState::Skipped:
                break;
        }
    }
    if (any_required_failed) return StudioDebuggerOutcome::Failed;
    if (stopped) return StudioDebuggerOutcome::Stopped;
    if (any_running) return StudioDebuggerOutcome::Running;
    if (required_unsupported) return StudioDebuggerOutcome::Unsupported;
    if (!any_run) return StudioDebuggerOutcome::NotStarted;
    if (partial) return StudioDebuggerOutcome::Partial;
    if (any_warning) return StudioDebuggerOutcome::NeedsAttention;
    return any_required_passed ? StudioDebuggerOutcome::Passed : StudioDebuggerOutcome::NeedsAttention;
}

std::string DebuggerBatchLabel(const TrainingTraceSummary& trace) {
    if (trace.latest_batch > 0 && trace.latest_total_batches >= trace.latest_batch)
        return "Batch " + std::to_string(trace.latest_batch) + "/" + std::to_string(trace.latest_total_batches);
    for (auto it = trace.recent_events.rbegin(); it != trace.recent_events.rend(); ++it) {
        if (it->epoch != trace.latest_epoch || it->batch <= 0 || it->total_batches < it->batch ||
            (!it->run_id.empty() && it->run_id != trace.run_id)) continue;
        return "Last recorded batch " + std::to_string(it->batch) + "/" + std::to_string(it->total_batches);
    }
    return "No batch recorded";
}

bool IsTrainingTraceLive(const TrainingTraceSummary& trace, bool training_active) {
    if (!training_active || !trace.available || trace.run_id.empty()) return false;
    const std::string status = Lower(trace.status);
    return status != "completed" && status != "complete" && status != "cancelled" &&
           status != "canceled" && status != "failed" && status != "stopped" &&
           status != "crashed" && status != "error" && status != "early_stopped";
}

bool UpdateStudioDebuggerTrainingTrace(
    StudioDebuggerSnapshot& snapshot, const std::string& current_run_id,
    TrainingTraceSummary trace, bool training_active) {
    if ((!snapshot.run_id.empty() && snapshot.run_id != current_run_id) ||
        !trace.available || trace.run_id.empty()) {
        return false;
    }
    const bool live = IsTrainingTraceLive(trace, training_active);
    const bool same_training_run = snapshot.training_trace.available &&
        snapshot.training_trace.run_id == trace.run_id;
    if (!live && !same_training_run) return false;

    const bool explicitly_selected = snapshot.mode == StudioDebuggerRunMode::RuntimeTrace ||
        (snapshot.execution.correlated && snapshot.execution.training_run_id == trace.run_id);
    snapshot.execution = MakeDebugRunExecutionSummary(trace, explicitly_selected);
    snapshot.training_trace_historical = !live;
    snapshot.training_trace = std::move(trace);
    return true;
}

DebuggerTone TraceStatusTone(const std::string& raw) {
    const std::string status = Lower(raw);
    if (status == "ok" || status == "passed" || status == "ready" ||
        status == "captured" || status == "completed" || status == "success") {
        return DebuggerTone::Success;
    }
    if (status == "failed" || status == "nan" || status == "inf" || status == "error" ||
        status == "crashed") {
        return DebuggerTone::Danger;
    }
    if (status == "warning" || status == "zero" || status == "shape_mismatch" ||
        status == "blocked" || status == "missing_gradient" || status == "stopped") {
        return DebuggerTone::Warning;
    }
    if (status == "started" || status == "running") return DebuggerTone::Info;
    return DebuggerTone::Muted;
}

std::string TraceStatusLabel(const std::string& raw) {
    const std::string status = Lower(raw);
    if (status.empty()) return "unknown";
    if (status == "nan") return "NaN";
    if (status == "inf") return "Inf";
    std::string label = status;
    std::replace(label.begin(), label.end(), '_', ' ');
    return label;
}

int TraceStatusSeverity(const std::string& raw) {
    switch (TraceStatusTone(raw)) {
        case DebuggerTone::Danger: return 4;
        case DebuggerTone::Warning: return 3;
        case DebuggerTone::Info: return 2;
        case DebuggerTone::Success: return 1;
        case DebuggerTone::Muted:
        case DebuggerTone::Neutral:
            return 0;
    }
    return 0;
}

std::string WorstTraceStatus(const std::vector<std::string>& statuses) {
    std::string worst;
    int worst_rank = -1;
    for (const auto& status : statuses) {
        const int rank = TraceStatusSeverity(status);
        if (rank > worst_rank) {
            worst_rank = rank;
            worst = status;
        }
    }
    return worst;
}

size_t CountStudioDebuggerFixes(const StudioDebuggerSnapshot& snapshot) {
    // A clean run includes a global informational Summary, including in
    // older recordings. Keep its guidance visible without counting a fix.
    return std::count_if(snapshot.recommendations.begin(), snapshot.recommendations.end(),
                         [](const DebugRecommendation& rec) {
                             return rec.node_id >= 0 || rec.severity != DebugRecommendationSeverity::Info ||
                                    rec.category != "Summary";
                         });
}

StudioDebuggerCounts CountStudioDebuggerFindings(const StudioDebuggerSnapshot& snapshot) {
    StudioDebuggerCounts counts;
    counts.traces = snapshot.traces.size();
    counts.fixes = CountStudioDebuggerFixes(snapshot);
    for (const auto& issue : snapshot.issues) {
        if (issue.level == IssueLevel::Error) ++counts.errors;
        else if (issue.level == IssueLevel::Warning) ++counts.warnings;
    }
    return counts;
}

StudioDebuggerStatusLine BuildStudioDebuggerStatusLine(
    const StudioDebuggerSnapshot& snapshot, bool has_session, bool running,
    const std::string& running_step, float running_progress) {
    StudioDebuggerStatusLine line;
    if (running) {
        line.outcome = StudioDebuggerOutcome::Running;
        char progress[32];
        std::snprintf(progress, sizeof(progress), " · %d%%",
                      static_cast<int>(std::lround(std::clamp(running_progress, 0.0f, 1.0f) * 100.0f)));
        line.summary = (running_step.empty() ? std::string("Preparing") : running_step) + progress;
    } else if (!has_session) {
        line.outcome = StudioDebuggerOutcome::NotStarted;
        line.summary = "Choose a mode and press Run to check this graph before training.";
    } else {
        line.outcome = snapshot.outcome;
        std::string mode = StudioDebuggerRunModeLabel(snapshot.mode);
        switch (snapshot.outcome) {
            case StudioDebuggerOutcome::Stopped:
                line.summary = mode + " stopped";
                break;
            case StudioDebuggerOutcome::Unsupported:
                line.summary = mode + " is not available for this graph";
                break;
            case StudioDebuggerOutcome::NotStarted:
                line.summary = mode + " did not start";
                break;
            default:
                line.summary = mode + " finished";
                break;
        }
        if (snapshot.duration_seconds > 0.0) {
            line.summary += " in " + FormatSeconds(snapshot.duration_seconds);
        }
        if (!snapshot.failure_summary.empty() &&
            (snapshot.outcome == StudioDebuggerOutcome::Failed ||
             snapshot.outcome == StudioDebuggerOutcome::Unsupported ||
             snapshot.outcome == StudioDebuggerOutcome::NotStarted)) {
            line.summary += ": " + snapshot.failure_summary;
        }
    }
    line.label = StudioDebuggerOutcomeLabel(line.outcome);
    line.tone = StudioDebuggerOutcomeTone(line.outcome);
    if (has_session && !running) {
        line.counts = CountStudioDebuggerFindings(snapshot);
        const auto& execution = snapshot.execution;
        if (execution.available && !snapshot.training_trace_historical &&
            !execution.effective_backend.empty()) {
            line.backend = UpperFirstBackend(execution.effective_backend);
            if (!execution.effective_device_name.empty()) {
                line.backend += " · " + execution.effective_device_name;
            }
            std::string residency = execution.residency_verdict.empty()
                ? std::string("residency unobserved") : execution.residency_verdict;
            std::replace(residency.begin(), residency.end(), '_', ' ');
            line.provenance = residency;
        } else if (snapshot.training_trace_historical && snapshot.training_trace.available) {
            line.provenance = "Runtime shows historical training evidence (run " +
                              snapshot.training_trace.run_id + ")";
        }
    }
    return line;
}

DebuggerGraphLayout LayoutDebuggerGraph(
    const std::vector<DebuggerGraphNodeInput>& nodes,
    const std::vector<DebuggerGraphLinkInput>& links,
    float node_width, float node_height, float gap_x, float gap_y) {
    DebuggerGraphLayout layout;
    if (nodes.empty()) return layout;

    const bool all_positioned = std::all_of(
        nodes.begin(), nodes.end(), [](const auto& node) { return node.has_position; });
    if (all_positioned) {
        // Keep the canvas arrangement: shift to the origin and scale so the
        // closest pair of neighbours does not overlap at the box size used.
        float min_x = std::numeric_limits<float>::max();
        float min_y = std::numeric_limits<float>::max();
        float max_x = std::numeric_limits<float>::lowest();
        float max_y = std::numeric_limits<float>::lowest();
        for (const auto& node : nodes) {
            min_x = std::min(min_x, node.x);
            min_y = std::min(min_y, node.y);
            max_x = std::max(max_x, node.x);
            max_y = std::max(max_y, node.y);
        }
        // Canvas nodes are roughly 160 x 90 including labels; map that
        // spacing onto the debugger box size so boxes keep their relative
        // positions without overlapping.
        const float scale_x = (node_width + gap_x) / 200.0f;
        const float scale_y = (node_height + gap_y) / 130.0f;
        for (const auto& node : nodes) {
            layout.nodes.push_back({node.id, node.name, (node.x - min_x) * scale_x,
                                    (node.y - min_y) * scale_y});
        }
        layout.width = (max_x - min_x) * scale_x + node_width;
        layout.height = (max_y - min_y) * scale_y + node_height;
        layout.from_canvas = true;
        return layout;
    }

    // Layered layout: column = longest path from a source (cycle-safe).
    std::map<int, std::vector<int>> incoming;
    std::set<int> ids;
    for (const auto& node : nodes) ids.insert(node.id);
    for (const auto& link : links) {
        if (ids.count(link.from_node) && ids.count(link.to_node) && link.from_node != link.to_node) {
            incoming[link.to_node].push_back(link.from_node);
        }
    }
    std::map<int, int> depth;
    std::set<int> visiting;
    std::function<int(int)> depth_of = [&](int id) -> int {
        auto found = depth.find(id);
        if (found != depth.end()) return found->second;
        if (visiting.count(id)) return 0;  // cycle: break it here
        visiting.insert(id);
        int best = 0;
        for (int parent : incoming[id]) best = std::max(best, depth_of(parent) + 1);
        visiting.erase(id);
        depth[id] = best;
        return best;
    };
    std::map<int, int> rows_used;
    int max_depth = 0;
    int max_rows = 0;
    for (const auto& node : nodes) {
        const int column = depth_of(node.id);
        const int row = rows_used[column]++;
        max_depth = std::max(max_depth, column);
        max_rows = std::max(max_rows, row + 1);
        layout.nodes.push_back({node.id, node.name, column * (node_width + gap_x),
                                row * (node_height + gap_y)});
    }
    layout.width = (max_depth + 1) * node_width + max_depth * gap_x;
    layout.height = max_rows * node_height + std::max(0, max_rows - 1) * gap_y;
    return layout;
}

std::map<int, DebuggerNodeStatus> AggregateDebuggerNodeStatus(const StudioDebuggerSnapshot& snapshot) {
    std::map<int, DebuggerNodeStatus> result;
    std::map<int, std::vector<std::string>> statuses;
    for (const auto& trace : snapshot.traces) {
        if (trace.node_id < 0) continue;
        auto& entry = result[trace.node_id];
        ++entry.trace_count;
        entry.issue_count += trace.issues.size();
        statuses[trace.node_id].push_back(trace.status);
    }
    for (const auto& issue : snapshot.issues) {
        if (issue.node_id < 0) continue;
        auto& entry = result[issue.node_id];
        ++entry.issue_count;
        statuses[issue.node_id].push_back(issue.level == IssueLevel::Error ? "failed" : "warning");
    }
    for (const auto& recommendation : snapshot.recommendations) {
        if (recommendation.node_id >= 0) ++result[recommendation.node_id].recommendation_count;
    }
    for (auto& [id, entry] : result) {
        entry.worst_status = WorstTraceStatus(statuses[id]);
    }
    return result;
}

DebugTraceRecord BuildStudioDebuggerRunSummaryTrace(const StudioDebuggerSnapshot& snapshot) {
    DebugTraceRecord trace;
    trace.run_id = snapshot.run_id;
    trace.node_id = -1;
    trace.node_name = "Run summary";
    trace.node_type = "StudioDebugger";
    trace.phase = "RunSummary";
    trace.role = DebugTraceRole::StudioEvent;
    trace.status = StudioDebuggerOutcomeKey(snapshot.outcome);
    trace.payload["mode"] = StudioDebuggerRunModeKey(snapshot.mode);
    trace.payload["outcome"] = StudioDebuggerOutcomeKey(snapshot.outcome);
    trace.payload["duration_seconds"] = snapshot.duration_seconds;
    trace.payload["graph_domain"] = snapshot.graph_domain;
    trace.payload["node_count"] = snapshot.node_count;
    trace.payload["link_count"] = snapshot.link_count;
    trace.payload["training_trace_historical"] = snapshot.training_trace_historical;
    trace.payload["failure_summary"] = snapshot.failure_summary;
    nlohmann::json steps = nlohmann::json::array();
    for (const auto& step : snapshot.steps) {
        steps.push_back({{"id", step.id},
                         {"name", step.name},
                         {"detail", step.detail},
                         {"state", StudioDebuggerStepStateKey(step.state)},
                         {"required", step.required},
                         {"seconds", step.seconds}});
    }
    trace.payload["steps"] = steps;

    // What the summary cards and Overview show, so a saved run reads like a
    // fresh one.
    trace.payload["graph_summary"] = snapshot.graph_summary;
    trace.payload["sample_summary"] = snapshot.sample_summary;
    trace.payload["sample_facts"] = {{"item_names", snapshot.sample_facts.item_names},
                                     {"labels", snapshot.sample_facts.labels},
                                     {"class_names", snapshot.sample_facts.class_names},
                                     {"output_rule", snapshot.sample_facts.output_rule}};
    nlohmann::json groups = nlohmann::json::array();
    for (const auto& group : snapshot.node_groups) groups.push_back({{"name", group.name}, {"node_ids", group.node_ids}});
    trace.payload["node_groups"] = groups;
    nlohmann::json preflight = {{"ready", snapshot.preflight.ready},
                                {"summary", snapshot.preflight.summary}};
    nlohmann::json preflight_issues = nlohmann::json::array();
    for (const auto& issue : snapshot.preflight.issues) {
        preflight_issues.push_back({{"level", static_cast<int>(issue.level)},
                                    {"node_id", issue.node_id},
                                    {"node_name", issue.node_name},
                                    {"message", issue.message},
                                    {"error_code", issue.error_code}});
    }
    preflight["issues"] = preflight_issues;
    trace.payload["preflight"] = preflight;
    const auto& smoke = snapshot.smoke_result;
    trace.payload["smoke"] = {{"supported", smoke.supported},
                              {"success", smoke.success},
                              {"stopped", smoke.stopped},
                              {"summary", smoke.summary},
                              {"requested_samples", smoke.requested_samples},
                              {"train_samples", smoke.train_samples},
                              {"samples_seen", smoke.samples_seen},
                              {"batches_seen", smoke.batches_seen},
                              {"average_loss", smoke.average_loss},
                              {"last_accuracy", smoke.last_accuracy}};
    if (snapshot.has_debug_result) {
        const auto& debug = snapshot.debug_result;
        nlohmann::json local = {{"success", debug.success},
                                {"reached", static_cast<int>(debug.reached)},
                                {"failure_summary", debug.failure_summary},
                                {"forward_total_ms", debug.forward_total_ms},
                                {"backward_total_ms", debug.backward_total_ms},
                                {"optimizer_step_ms", debug.optimizer_step_ms},
                                {"input_description", debug.input_description},
                                {"params_with_grad", debug.params_with_grad},
                                {"params_missing_grad", debug.params_missing_grad},
                                {"loss_finite", debug.loss_finite}};
        if (std::isfinite(debug.loss_value)) {
            local["loss_value"] = debug.loss_value;
        }
        trace.payload["local_debug"] = local;
    }
    return trace;
}

bool ApplyStudioDebuggerRunSummaryTrace(StudioDebuggerSnapshot& snapshot) {
    for (auto it = snapshot.traces.rbegin(); it != snapshot.traces.rend(); ++it) {
        if (it->phase != "RunSummary" || !it->payload.is_object()) continue;
        const auto& payload = it->payload;
        StudioDebuggerRunMode mode;
        if (ParseStudioDebuggerRunModeKey(payload.value("mode", std::string{}), mode)) {
            snapshot.mode = mode;
        }
        StudioDebuggerOutcome outcome;
        if (ParseStudioDebuggerOutcomeKey(payload.value("outcome", std::string{}), outcome)) {
            snapshot.outcome = outcome;
        }
        snapshot.duration_seconds = payload.value("duration_seconds", 0.0);
        snapshot.graph_domain = payload.value("graph_domain", std::string{});
        snapshot.node_count = payload.value("node_count", snapshot.node_count);
        snapshot.link_count = payload.value("link_count", snapshot.link_count);
        snapshot.training_trace_historical = payload.value("training_trace_historical", false);
        // Older recordings only have a list caption. An explicit empty failure
        // in the run summary clears that fallback for partial coverage.
        if (const auto failure = payload.find("failure_summary"); failure != payload.end() && failure->is_string())
            failure->get_to(snapshot.failure_summary);
        if (snapshot.graph_summary.empty()) {
            snapshot.graph_summary = payload.value("graph_summary", std::string{});
        }
        if (payload.contains("sample_summary")) {
            snapshot.sample_summary = payload.value("sample_summary", snapshot.sample_summary);
        }
        if (payload.contains("sample_facts") && payload["sample_facts"].is_object()) {
            const auto& facts = payload["sample_facts"];
            snapshot.sample_facts.item_names = facts.value("item_names", std::vector<std::string>{});
            snapshot.sample_facts.labels = facts.value("labels", std::vector<int>{});
            snapshot.sample_facts.class_names = facts.value("class_names", std::vector<std::string>{});
            snapshot.sample_facts.output_rule = facts.value("output_rule", std::string{});
        }
        if (payload.contains("node_groups") && payload["node_groups"].is_array()) {
            snapshot.node_groups.clear();
            for (const auto& group : payload["node_groups"])
                snapshot.node_groups.push_back({group.value("name", std::string{}),
                                                group.value("node_ids", std::vector<int>{})});
        }
        if (payload.contains("preflight") && payload["preflight"].is_object()) {
            const auto& preflight = payload["preflight"];
            snapshot.preflight.ready = preflight.value("ready", false);
            snapshot.preflight.summary = preflight.value("summary", std::string{});
            snapshot.preflight_summary = snapshot.preflight.summary;
            snapshot.preflight.issues.clear();
            if (preflight.contains("issues") && preflight["issues"].is_array()) {
                for (const auto& item : preflight["issues"]) {
                    ValidationIssue issue;
                    issue.level = static_cast<IssueLevel>(item.value("level", 0));
                    issue.node_id = item.value("node_id", -1);
                    issue.node_name = item.value("node_name", std::string{});
                    issue.message = item.value("message", std::string{});
                    issue.error_code = item.value("error_code", std::string{});
                    snapshot.preflight.issues.push_back(issue);
                }
            }
        }
        if (payload.contains("smoke") && payload["smoke"].is_object()) {
            const auto& smoke = payload["smoke"];
            snapshot.smoke_result.supported = smoke.value("supported", false);
            snapshot.smoke_result.success = smoke.value("success", false);
            snapshot.smoke_result.stopped = smoke.value("stopped", false);
            snapshot.smoke_result.summary = smoke.value("summary", std::string{});
            snapshot.smoke_result.requested_samples = smoke.value("requested_samples", 100);
            snapshot.smoke_result.train_samples = smoke.value("train_samples", size_t{0});
            snapshot.smoke_result.samples_seen = smoke.value("samples_seen", 0);
            snapshot.smoke_result.batches_seen = smoke.value("batches_seen", 0);
            snapshot.smoke_result.average_loss = smoke.value("average_loss", 0.0f);
            snapshot.smoke_result.last_accuracy = smoke.value("last_accuracy", 0.0f);
        }
        if (payload.contains("local_debug") && payload["local_debug"].is_object()) {
            const auto& local = payload["local_debug"];
            snapshot.has_debug_result = true;
            snapshot.debug_result.success = local.value("success", false);
            snapshot.debug_result.reached = static_cast<DebugStage>(local.value("reached", 0));
            snapshot.debug_result.failure_summary = local.value("failure_summary", std::string{});
            snapshot.debug_result.forward_total_ms = local.value("forward_total_ms", 0.0f);
            snapshot.debug_result.backward_total_ms = local.value("backward_total_ms", 0.0f);
            snapshot.debug_result.optimizer_step_ms = local.value("optimizer_step_ms", 0.0f);
            snapshot.debug_result.input_description = local.value("input_description", snapshot.sample_summary);
            snapshot.debug_result.params_with_grad = local.value("params_with_grad", size_t{0});
            snapshot.debug_result.params_missing_grad = local.value("params_missing_grad", size_t{0});
            snapshot.debug_result.loss_finite = local.value("loss_finite", false);
            if (local.contains("loss_value")) {
                snapshot.debug_result.loss_value = local.value("loss_value", 0.0f);
            }
        }
        snapshot.steps.clear();
        if (payload.contains("steps") && payload["steps"].is_array()) {
            for (const auto& item : payload["steps"]) {
                StudioDebuggerStep step;
                step.id = item.value("id", std::string{});
                step.name = item.value("name", std::string{});
                step.detail = item.value("detail", std::string{});
                StudioDebuggerStepState state;
                if (ParseStudioDebuggerStepStateKey(item.value("state", std::string{}), state)) {
                    step.state = state;
                }
                step.required = item.value("required", true);
                step.seconds = item.value("seconds", 0.0);
                snapshot.steps.push_back(step);
            }
        }
        return true;
    }
    return false;
}

DebuggerPanes PlanDebuggerPanes(float width, float preferred, bool show_outline, bool show_inspector) {
    DebuggerPanes panes;
    if (show_outline && width > 1310.f)
        panes.outline = std::clamp(width * 0.145f, 176.0f, 232.0f);
    const float room = width - panes.outline;
    panes.compact = width <= 1060.f;
    if (show_inspector && !panes.compact)
        panes.inspector = std::clamp(preferred, 280.0f, std::min(640.0f, room - 470.0f));
    return panes;
}

int DebuggerMapColumns(float width, size_t channels) {
    // Keep the channel and its mean legible, including side-by-side comparisons.
    const int fit = std::max(1, static_cast<int>((width + 10.f) / 158.f));
    int columns = 1;
    while (columns < 8 && columns * 2 <= fit && static_cast<size_t>(columns) * 2 <= channels) columns *= 2;
    return columns;
}

ReplayStatistics SummarizeReplayValues(const std::vector<float>& values) {
    ReplayStatistics stats;
    for (float v : values) {
        if (!std::isfinite(v)) continue;
        stats.minimum = stats.finite ? std::min(stats.minimum, v) : v;
        stats.maximum = stats.finite ? std::max(stats.maximum, v) : v;
        stats.mean += v;
        stats.zeros += v == 0.f;
        ++stats.finite;
    }
    if (stats.finite) stats.mean /= stats.finite;
    return stats;
}

const char* ReplayOperationHint(const std::string& name) {
    // Captures carry display names, not the operator configuration. Never infer
    // a stride, kernel, pooling mode or a mapping between different shapes.
    const auto label = Lower(name);
    if (label == "relu") return "ReLU keeps positive values and sets negative values to zero.";
    if (label == "pool" || label.find("pooling") != std::string::npos)
        return "Pooling summarizes regions of each channel. Compare the input and output resolutions.";
    if (label == "flatten") return "Flatten packs the sample into a vector for the following layer.";
    if (label == "dense" || label == "linear")
        return "Each output combines input features using learned weights. Select a saved parameter to inspect it.";
    if (label == "conv" || label == "conv2d")
        return "Convolution applies learned filters across the input. Each output channel shows one response map.";
    return "Explore the saved tensors for this call. Offsets refer to the selected tensor.";
}

int ReplayStep(int current, int direction, int count) {
    if (current < 0 || current >= count || (direction != 1 && direction != -1)) return -1;
    const int next = current + direction;
    return next >= 0 && next < count ? next : -1;
}

int NearestReplayEpoch(const std::vector<int>& epochs, float fraction) {
    if (epochs.empty()) return -1;
    const double target = epochs.front() + std::clamp(fraction, 0.f, 1.f) * (epochs.back() - epochs.front());
    const auto pos = std::lower_bound(epochs.begin(), epochs.end(), target);
    if (pos == epochs.end()) return epochs.back();
    if (pos != epochs.begin() && target - pos[-1] < *pos - target) return pos[-1];
    return *pos;
}

} // namespace cyxwiz
