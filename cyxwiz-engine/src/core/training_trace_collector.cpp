#include "training_trace_collector.h"
#include "training_run_scores_json.h"
#include <cyxwiz/neural_provider_dispatch.h>
#include "atomic_json_file.h"
#include "debug_run_paths.h"
#include "probe_diagnostics.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "execution_device_context.h"
#include "process_memory_snapshot.h"
#include "trace_stamp.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/memory_manager.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <arrayfire.h>

namespace cyxwiz {

namespace {

std::filesystem::path TraceDir() {
    if (auto* probe = ScopedProbeDiagnostics::Current()) return probe->root;
    return GetDebugRunRoot();
}

std::filesystem::path CurrentTracePath() {
    return TraceDir() / "current_training_trace.json";
}

void PopulateMemorySnapshot(TrainingTraceEvent& event) {
    event.cpu_allocated_bytes = static_cast<uint64_t>(MemoryManager::GetAllocatedBytes());
    event.cpu_peak_bytes = static_cast<uint64_t>(MemoryManager::GetPeakBytes());

    if (!event.process_memory_detected) {
        const auto process = DetectProcessMemorySnapshot();
        event.process_memory_detected = process.detected;
        event.process_resident_memory_bytes = process.resident_bytes;
        event.process_private_memory_bytes = process.private_bytes;
        event.process_private_memory_name = process.private_metric_name;
        event.process_memory_source = process.source;
    }

    // Read on this (the computing) thread; the Monitor window reads the
    // remembered answer from its own thread.
    const DeviceMemoryHeld held = ReadDeviceMemoryHeld();
    if (held.known) {
        event.af_allocated_bytes = held.allocated_bytes;
        event.af_alloc_buffers = held.buffers;
        event.af_locked_bytes = held.in_use_bytes;
        event.af_lock_buffers = held.buffers_in_use;
    }
}

void PopulateStageExecutionContext(TrainingTraceEvent& event) {
    const auto* context = CurrentExecutionDeviceContext();
    if (!context) {
        return;
    }

    event.stage_backend = context->effective_backend;
    event.stage_device_id = context->effective_device_id;
    event.stage_device_name = context->device_name;
    event.execution_platform = context->platform;
    event.execution_context_id = context->route_identity;
    event.physical_fingerprint = context->physical_fingerprint;
    event.identity_confidence =
        DeviceIdentityConfidenceName(context->identity_confidence);
    event.requested_qualification_evidence_available =
        context->requested_qualification.evidence_available;
    event.requested_route_qualified =
        context->requested_qualification.qualified;
    event.requested_qualification_matrix_id =
        context->requested_qualification.matrix_id;
    event.requested_qualification_message =
        context->requested_qualification.message;
    event.effective_qualification_evidence_available =
        context->effective_qualification.evidence_available;
    event.effective_route_qualified =
        context->effective_qualification.qualified;
    event.effective_qualification_matrix_id =
        context->effective_qualification.matrix_id;
    event.effective_qualification_message =
        context->effective_qualification.message;
    event.capability_generation = context->capability_generation;
    event.activation_succeeded = context->activation_succeeded;
    event.execution_validated = context->execution_validated;
    event.selection_fallback_applied =
        context->selection_fallback_applied;
    event.preflight_stage = context->preflight_stage;
    event.preflight_error_code = context->preflight_error_code;
}

std::string TransferSummaryKey(const std::string& mode,
                               const std::string& reason) {
    const std::string safe_mode = mode.empty() ? "unknown" : mode;
    const std::string safe_reason = reason.empty() ? "unknown" : reason;
    return safe_mode + "/" + safe_reason;
}

std::string ReasonSummaryKey(const std::string& reason) {
    return reason.empty() ? "unknown" : reason;
}

std::string FormatReasonCounts(const std::map<std::string, uint64_t>& counts) {
    if (counts.empty()) {
        return "";
    }

    std::ostringstream out;
    bool first = true;
    for (const auto& [reason, count] : counts) {
        if (!first) {
            out << "; ";
        }
        out << reason << "=" << count;
        first = false;
    }
    return out.str();
}

std::string FormatShape(const std::vector<size_t>& shape) {
    if (shape.empty()) {
        return "scalar";
    }
    std::ostringstream out;
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index > 0) {
            out << 'x';
        }
        out << shape[index];
    }
    return out.str();
}

std::string HostSyncGroupKey(const TrainingTraceHostSyncGroup& group) {
    return group.category + "\n" + group.reason + "\n" +
           group.operation + "\n" +
           FormatShape(group.shape) + "\n" + group.dtype + "\n" +
           group.layout;
}

void AddHostSyncGroup(
    std::map<std::string, TrainingTraceHostSyncGroup>& groups,
    TrainingTraceHostSyncGroup group) {
    const std::string key = HostSyncGroupKey(group);
    auto [it, inserted] = groups.emplace(key, group);
    if (!inserted) {
        it->second.event_count += group.event_count;
        it->second.bytes += group.bytes;
    }
}

std::vector<TrainingTraceHostSyncGroup> HostSyncGroupValues(
    const std::map<std::string, TrainingTraceHostSyncGroup>& groups) {
    std::vector<TrainingTraceHostSyncGroup> values;
    values.reserve(groups.size());
    for (const auto& [key, group] : groups) {
        (void)key;
        values.push_back(group);
    }
    return values;
}

std::string FormatHostSyncGroups(
    const std::vector<TrainingTraceHostSyncGroup>& groups) {
    std::ostringstream out;
    bool first = true;
    for (const auto& group : groups) {
        if (!first) {
            out << "; ";
        }
        out << (group.category.empty() ? "unknown" : group.category)
            << '/' << (group.reason.empty() ? "unknown" : group.reason)
            << '/' << (group.operation.empty() ? "unknown" : group.operation)
            << '/' << FormatShape(group.shape)
            << '/' << (group.dtype.empty() ? "unknown" : group.dtype)
            << '/' << (group.layout.empty() ? "unknown" : group.layout)
            << "=" << group.event_count << " events," << group.bytes
            << " bytes";
        first = false;
    }
    return out.str();
}

nlohmann::json HostSyncGroupToJson(
    const TrainingTraceHostSyncGroup& group) {
    return {
        {"category", group.category},
        {"reason", group.reason},
        {"operation", group.operation},
        {"shape", group.shape},
        {"dtype", group.dtype},
        {"layout", group.layout},
        {"event_count", group.event_count},
        {"bytes", group.bytes}
    };
}

TrainingTraceHostSyncGroup HostSyncGroupFromJson(
    const nlohmann::json& j) {
    TrainingTraceHostSyncGroup group;
    group.category = j.value("category", "unknown");
    group.reason = j.value("reason", "");
    group.operation = j.value("operation", "");
    group.shape = j.value("shape", std::vector<size_t>{});
    group.dtype = j.value("dtype", "");
    group.layout = j.value("layout", "");
    group.event_count = j.value("event_count", uint64_t{0});
    group.bytes = j.value("bytes", uint64_t{0});
    return group;
}

nlohmann::json EventToJson(const TrainingTraceEvent& event) {
    nlohmann::json result = {
        {"sequence", event.sequence},
        {"timestamp", event.timestamp},
        {"run_id", event.run_id},
        {"stage", event.stage},
        {"thread_id", event.thread_id},
        {"epoch", event.epoch},
        {"batch", event.batch},
        {"total_batches", event.total_batches},
        {"loss", event.loss},
        {"validation_loss", event.validation_loss},
        {"duration_ms", event.duration_ms},
        {"run_ms", event.run_ms},
        {"cpu_allocated_bytes", event.cpu_allocated_bytes},
        {"cpu_peak_bytes", event.cpu_peak_bytes},
        {"af_allocated_bytes", event.af_allocated_bytes},
        {"af_locked_bytes", event.af_locked_bytes},
        {"af_alloc_buffers", event.af_alloc_buffers},
        {"af_lock_buffers", event.af_lock_buffers},
        {"status", event.status},
        {"message", event.message},
        {"metric_scope", event.metric_scope},
        {"checkpoint_path", event.checkpoint_path},
        {"is_best_checkpoint", event.is_best_checkpoint},
        {"terminal_reason", event.terminal_reason},
        {"task_id", event.task_id},
        {"task_name", event.task_name},
        {"task_stage", event.task_stage},
        {"task_progress", event.task_progress},
        {"node_id", event.node_id},
        {"node_name", event.node_name},
        {"estimated_memory_bytes", event.estimated_memory_bytes},
        {"available_memory_bytes", event.available_memory_bytes},
        {"safe_memory_budget_bytes", event.safe_memory_budget_bytes},
        {"memory_risk_level", event.memory_risk_level},
        {"process_memory_detected", event.process_memory_detected},
        {"process_resident_memory_bytes", event.process_resident_memory_bytes},
        {"process_private_memory_bytes", event.process_private_memory_bytes},
        {"process_resident_growth_bytes", event.process_resident_growth_bytes},
        {"process_private_memory_name", event.process_private_memory_name},
        {"process_memory_source", event.process_memory_source},
        {"processed_items", event.processed_items},
        {"total_items", event.total_items},
        {"pin_memory_requested", event.pin_memory_requested},
        {"transfer_mode", event.transfer_mode},
        {"transfer_reason", event.transfer_reason},
        {"transfer_backend", event.transfer_backend},
        {"transfer_batch_size", event.transfer_batch_size},
        {"compute_backend", event.compute_backend},
        {"stage_backend", event.stage_backend},
        {"stage_device_id", event.stage_device_id},
        {"stage_device_name", event.stage_device_name},
        {"requested_backend", event.requested_backend},
        {"requested_device_id", event.requested_device_id},
        {"effective_backend", event.effective_backend},
        {"effective_device_id", event.effective_device_id},
        {"effective_device_name", event.effective_device_name},
        {"execution_platform", event.execution_platform},
        {"execution_context_id", event.execution_context_id},
        {"physical_fingerprint", event.physical_fingerprint},
        {"identity_confidence", event.identity_confidence},
        {"requested_qualification_evidence_available",
         event.requested_qualification_evidence_available},
        {"requested_route_qualified", event.requested_route_qualified},
        {"requested_qualification_matrix_id",
         event.requested_qualification_matrix_id},
        {"requested_qualification_message",
         event.requested_qualification_message},
        {"effective_qualification_evidence_available",
         event.effective_qualification_evidence_available},
        {"effective_route_qualified", event.effective_route_qualified},
        {"effective_qualification_matrix_id",
         event.effective_qualification_matrix_id},
        {"effective_qualification_message",
         event.effective_qualification_message},
        {"capability_generation", event.capability_generation},
        {"activation_succeeded", event.activation_succeeded},
        {"execution_validated", event.execution_validated},
        {"selection_fallback_applied", event.selection_fallback_applied},
        {"preflight_stage", event.preflight_stage},
        {"preflight_error_code", event.preflight_error_code},
        {"execution_policy", event.execution_policy},
        {"arrayfire_host_sync_bytes", event.arrayfire_host_sync_bytes},
        {"arrayfire_host_sync_reason", event.arrayfire_host_sync_reason},
        {"arrayfire_host_sync_category", event.arrayfire_host_sync_category},
        {"arrayfire_host_sync_operation", event.arrayfire_host_sync_operation},
        {"arrayfire_host_sync_shape", event.arrayfire_host_sync_shape},
        {"arrayfire_host_sync_dtype", event.arrayfire_host_sync_dtype},
        {"arrayfire_host_sync_layout", event.arrayfire_host_sync_layout},
        {"placement_fingerprint", event.placement_fingerprint},
        {"placement_entry_count", event.placement_entry_count},
        {"placement_summary", event.placement_summary}
    };
    if (event.loader) {
        const auto& v = *event.loader;
        result["loader"] = {
            {"node", v.node},
            {"requested", v.requested},
            {"prefetch", v.prefetch},
            {"allowed", v.allowed},
            {"helpers", v.helpers},
            {"columns", v.columns},
            {"parquet", v.parquet},
            {"resident", v.resident},
            {"prepared", v.prepared},
            {"capacity", v.capacity},
            {"ready", v.ready},
            {"wait_ms", v.wait_ms},
            {"producer_ms", v.producer_ms},
            {"conversion_ms", v.conversion_ms}
        };
    }
    if (IsAccuracy(event.accuracy)) result["accuracy"] = event.accuracy;
    if (IsAccuracy(event.validation_accuracy)) result["validation_accuracy"] = event.validation_accuracy;
    if (event.reading) result["reading"] = *event.reading;
    if (event.training_task) result["training_task"] = true;
    return result;
}

TrainingTraceEvent EventFromJson(const nlohmann::json& j) {
    TrainingTraceEvent event;
    event.sequence = j.value("sequence", uint64_t{0});
    if (j.contains("loader") && j.at("loader").is_object()) {
        auto& v = event.loader.emplace();
        const auto& data = j.at("loader");
        v.node = data.value("node", v.node);
        v.requested = data.value("requested", v.requested);
        v.prefetch = data.value("prefetch", v.prefetch);
        v.allowed = data.value("allowed", v.allowed);
        v.helpers = data.value("helpers", v.helpers);
        v.columns = data.value("columns", v.columns);
        v.parquet = data.value("parquet", v.parquet);
        v.resident = data.value("resident", v.resident);
        v.prepared = data.value("prepared", v.prepared);
        v.capacity = data.value("capacity", v.capacity);
        v.ready = data.value("ready", v.ready);
        v.wait_ms = data.value("wait_ms", v.wait_ms);
        v.producer_ms = data.value("producer_ms", v.producer_ms);
        v.conversion_ms = data.value("conversion_ms", v.conversion_ms);
    }
    event.timestamp = j.value("timestamp", "");
    event.run_id = j.value("run_id", "");
    event.stage = j.value("stage", "");
    event.thread_id = j.value("thread_id", "");
    event.epoch = j.value("epoch", 0);
    event.batch = j.value("batch", 0);
    event.total_batches = j.value("total_batches", 0);
    event.loss = j.value("loss", 0.0f);
    event.accuracy = j.value("accuracy", kNoAccuracy);
    event.validation_loss = j.value("validation_loss", 0.0f);
    event.validation_accuracy = j.value("validation_accuracy", kNoAccuracy);
    event.duration_ms = j.value("duration_ms", 0.0f);
    event.run_ms = j.value("run_ms", -1.0);
    event.cpu_allocated_bytes = j.value("cpu_allocated_bytes", uint64_t{0});
    event.cpu_peak_bytes = j.value("cpu_peak_bytes", uint64_t{0});
    event.af_allocated_bytes = j.value("af_allocated_bytes", uint64_t{0});
    event.af_locked_bytes = j.value("af_locked_bytes", uint64_t{0});
    event.af_alloc_buffers = j.value("af_alloc_buffers", uint64_t{0});
    event.af_lock_buffers = j.value("af_lock_buffers", uint64_t{0});
    event.status = j.value("status", "ok");
    event.message = j.value("message", "");
    event.metric_scope = j.value("metric_scope", "");
    event.training_task = j.value("training_task", false);
    if (j.contains("reading")) event.reading = std::make_shared<RunScore>(j.at("reading").get<RunScore>());
    event.checkpoint_path = j.value("checkpoint_path", "");
    event.is_best_checkpoint = j.value("is_best_checkpoint", false);
    event.terminal_reason = j.value("terminal_reason", "");
    event.task_id = j.value("task_id", uint64_t{0});
    event.task_name = j.value("task_name", "");
    event.task_stage = j.value("task_stage", "");
    event.task_progress = j.value("task_progress", 0.0f);
    event.node_id = j.value("node_id", -1);
    event.node_name = j.value("node_name", "");
    event.estimated_memory_bytes = j.value("estimated_memory_bytes", uint64_t{0});
    event.available_memory_bytes = j.value("available_memory_bytes", uint64_t{0});
    event.safe_memory_budget_bytes = j.value("safe_memory_budget_bytes", uint64_t{0});
    event.memory_risk_level = j.value("memory_risk_level", "");
    event.process_memory_detected = j.value("process_memory_detected", false);
    event.process_resident_memory_bytes =
        j.value("process_resident_memory_bytes", uint64_t{0});
    event.process_private_memory_bytes =
        j.value("process_private_memory_bytes", uint64_t{0});
    event.process_resident_growth_bytes =
        j.value("process_resident_growth_bytes", uint64_t{0});
    event.process_private_memory_name =
        j.value("process_private_memory_name", "");
    event.process_memory_source = j.value("process_memory_source", "");
    event.processed_items = j.value("processed_items", uint64_t{0});
    event.total_items = j.value("total_items", uint64_t{0});
    event.pin_memory_requested = j.value("pin_memory_requested", false);
    event.transfer_mode = j.value("transfer_mode", "");
    event.transfer_reason = j.value("transfer_reason", "");
    event.transfer_backend = j.value("transfer_backend", "");
    event.transfer_batch_size = j.value("transfer_batch_size", 0);
    event.compute_backend = j.value("compute_backend", "");
    event.stage_backend = j.value("stage_backend", "");
    event.stage_device_id = j.value("stage_device_id", 0);
    event.stage_device_name = j.value("stage_device_name", "");
    event.requested_backend = j.value("requested_backend", "");
    event.requested_device_id = j.value("requested_device_id", 0);
    event.effective_backend = j.value("effective_backend", "");
    event.effective_device_id = j.value("effective_device_id", 0);
    event.effective_device_name = j.value("effective_device_name", "");
    event.execution_platform = j.value("execution_platform", "");
    event.execution_context_id = j.value("execution_context_id", "");
    event.physical_fingerprint = j.value("physical_fingerprint", "");
    event.identity_confidence = j.value("identity_confidence", "");
    event.requested_qualification_evidence_available =
        j.value("requested_qualification_evidence_available", false);
    event.requested_route_qualified =
        j.value("requested_route_qualified", false);
    event.requested_qualification_matrix_id =
        j.value("requested_qualification_matrix_id", "");
    event.requested_qualification_message =
        j.value("requested_qualification_message", "");
    event.effective_qualification_evidence_available =
        j.value("effective_qualification_evidence_available", false);
    event.effective_route_qualified =
        j.value("effective_route_qualified", false);
    event.effective_qualification_matrix_id =
        j.value("effective_qualification_matrix_id", "");
    event.effective_qualification_message =
        j.value("effective_qualification_message", "");
    event.capability_generation =
        j.value("capability_generation", uint64_t{0});
    event.activation_succeeded =
        j.value("activation_succeeded", false);
    event.execution_validated = j.value("execution_validated", false);
    event.selection_fallback_applied =
        j.value("selection_fallback_applied", false);
    event.preflight_stage = j.value("preflight_stage", "");
    event.preflight_error_code = j.value("preflight_error_code", 0);
    event.execution_policy = j.value("execution_policy", "");
    event.arrayfire_host_sync_bytes =
        j.value("arrayfire_host_sync_bytes", uint64_t{0});
    event.arrayfire_host_sync_reason =
        j.value("arrayfire_host_sync_reason", "");
    event.arrayfire_host_sync_category =
        j.value("arrayfire_host_sync_category", "");
    event.arrayfire_host_sync_operation =
        j.value("arrayfire_host_sync_operation", "");
    event.arrayfire_host_sync_shape =
        j.value("arrayfire_host_sync_shape", std::vector<size_t>{});
    event.arrayfire_host_sync_dtype =
        j.value("arrayfire_host_sync_dtype", "");
    event.arrayfire_host_sync_layout =
        j.value("arrayfire_host_sync_layout", "");
    event.placement_fingerprint = j.value("placement_fingerprint", "");
    event.placement_entry_count =
        j.value("placement_entry_count", uint64_t{0});
    event.placement_summary = j.value("placement_summary", "");
    return event;
}

bool IsTerminalStatus(const std::string& status) {
    return status == "completed" ||
           status == "early_stopped" ||
           status == "cancelled" ||
           status == "failed";
}

bool IsSuccessfulTerminalStatus(const std::string& status) {
    return status == "completed" || status == "early_stopped";
}

bool IsFailureStatus(const std::string& status) {
    return status == "warning" || status == "error" || status == "failed";
}

void PopulateLatestResult(TrainingTraceSummary& summary) {
    const auto& train = summary.scores.train;
    const auto& events = summary.recent_events;
    const auto latest = std::find_if(events.rbegin(), events.rend(), [](const auto& e) {
        return e.metric_scope != "background";
    });
    if (latest != events.rend()) {
        summary.latest_stage = latest->stage;
        summary.latest_timestamp = latest->timestamp;
        summary.latest_epoch = latest->epoch;
        summary.latest_batch = latest->batch;
        summary.latest_total_batches = latest->total_batches;
        summary.latest_loss = latest->loss;
        summary.latest_accuracy = latest->accuracy;
    }
    if (train.epoch) {
        summary.latest_epoch = std::max(train.epoch, summary.latest_epoch);
        summary.latest_loss = train.loss;
        summary.latest_accuracy = ScoreIsPercent(summary.scores.kind) ? train.value.value_or(kNoAccuracy) : kNoAccuracy;
    }
}

void PopulateRunLevelTraceSummary(TrainingTraceSummary& summary) {
    bool saw_context_bind = !summary.execution_context_id.empty();
    bool saw_placement_plan = !summary.placement_fingerprint.empty();
    const bool derive_transfer_counts =
        summary.transfer_event_count == 0 &&
        summary.transfer_known_bytes == 0;
    const bool derive_synchronization_counts =
        summary.synchronization_event_count == 0 &&
        summary.synchronization_known_bytes == 0;
    const bool derive_output_boundary_count =
        summary.declared_output_boundary_count == 0;
    const bool derive_host_sync =
        summary.arrayfire_host_sync_count == 0 &&
        summary.arrayfire_host_sync_bytes == 0;
    uint64_t derived_transfer_event_count = 0;
    uint64_t derived_transfer_known_bytes = 0;
    uint64_t derived_synchronization_event_count = 0;
    uint64_t derived_synchronization_known_bytes = 0;
    uint64_t derived_output_boundary_count = 0;
    uint64_t derived_host_sync_count = 0;
    uint64_t derived_host_sync_bytes = 0;
    std::map<std::string, uint64_t> derived_transfer_reasons;
    std::map<std::string, uint64_t> derived_synchronization_reasons;
    std::map<std::string, TrainingTraceHostSyncGroup>
        derived_host_sync_groups;
    for (const auto& event : summary.recent_events) {
        if (!event.transfer_mode.empty()) {
            ++derived_transfer_event_count;
            derived_transfer_known_bytes += event.arrayfire_host_sync_bytes;
            ++derived_transfer_reasons[
                TransferSummaryKey(event.transfer_mode,
                                   event.transfer_reason)];
        }
        if (event.stage == "ArrayFire.HostSync" ||
            event.arrayfire_host_sync_bytes > 0) {
            ++derived_synchronization_event_count;
            derived_synchronization_known_bytes +=
                event.arrayfire_host_sync_bytes;
            ++derived_synchronization_reasons[
                ReasonSummaryKey(event.arrayfire_host_sync_reason.empty()
                                     ? event.transfer_reason
                                     : event.arrayfire_host_sync_reason)];
        }
        if (event.stage == "TrainingExecutor.OutputBoundary") {
            ++derived_output_boundary_count;
        }
        if (event.stage == "ArrayFire.HostSync" ||
            event.arrayfire_host_sync_bytes > 0) {
            ++derived_host_sync_count;
            derived_host_sync_bytes += event.arrayfire_host_sync_bytes;
            TrainingTraceHostSyncGroup group;
            group.category = event.arrayfire_host_sync_category.empty()
                ? "unknown"
                : event.arrayfire_host_sync_category;
            group.reason = event.arrayfire_host_sync_reason;
            group.operation = event.arrayfire_host_sync_operation;
            group.shape = event.arrayfire_host_sync_shape;
            group.dtype = event.arrayfire_host_sync_dtype;
            group.layout = event.arrayfire_host_sync_layout;
            group.event_count = 1;
            group.bytes = event.arrayfire_host_sync_bytes;
            AddHostSyncGroup(derived_host_sync_groups, std::move(group));
        }
        if (!saw_context_bind &&
            event.stage == "ExecutionDeviceContext.Bind") {
            saw_context_bind = true;
            summary.execution_platform = event.execution_platform;
            summary.requested_backend = event.requested_backend;
            summary.requested_device_id = event.requested_device_id;
            summary.effective_backend = event.effective_backend;
            summary.effective_device_id = event.effective_device_id;
            summary.effective_device_name = event.effective_device_name;
            summary.execution_context_id = event.execution_context_id;
            summary.physical_fingerprint = event.physical_fingerprint;
            summary.identity_confidence = event.identity_confidence;
            summary.requested_qualification_evidence_available =
                event.requested_qualification_evidence_available;
            summary.requested_route_qualified =
                event.requested_route_qualified;
            summary.requested_qualification_matrix_id =
                event.requested_qualification_matrix_id;
            summary.requested_qualification_message =
                event.requested_qualification_message;
            summary.effective_qualification_evidence_available =
                event.effective_qualification_evidence_available;
            summary.effective_route_qualified =
                event.effective_route_qualified;
            summary.effective_qualification_matrix_id =
                event.effective_qualification_matrix_id;
            summary.effective_qualification_message =
                event.effective_qualification_message;
            summary.activation_succeeded = event.activation_succeeded;
            summary.execution_validated = event.execution_validated;
            summary.selection_fallback_applied =
                event.selection_fallback_applied;
            summary.preflight_stage = event.preflight_stage;
            summary.preflight_error_code = event.preflight_error_code;
            summary.execution_policy = event.execution_policy;
        }
        if (!saw_placement_plan &&
            event.stage == "TrainingExecutor.PlacementPlan") {
            saw_placement_plan = true;
            summary.placement_fingerprint = event.placement_fingerprint;
            summary.placement_entry_count = event.placement_entry_count;
            summary.placement_summary = event.placement_summary;
        }
    }
    if (derive_transfer_counts) {
        summary.transfer_event_count = derived_transfer_event_count;
        summary.transfer_known_bytes = derived_transfer_known_bytes;
    }
    if (summary.transfer_summary.empty()) {
        summary.transfer_summary =
            FormatReasonCounts(derived_transfer_reasons);
    }
    if (derive_synchronization_counts) {
        summary.synchronization_event_count =
            derived_synchronization_event_count;
        summary.synchronization_known_bytes =
            derived_synchronization_known_bytes;
    }
    if (summary.synchronization_summary.empty()) {
        summary.synchronization_summary =
            FormatReasonCounts(derived_synchronization_reasons);
    }
    if (derive_output_boundary_count) {
        summary.declared_output_boundary_count =
            derived_output_boundary_count;
    }
    if (derive_host_sync) {
        summary.arrayfire_host_sync_count = derived_host_sync_count;
        summary.arrayfire_host_sync_bytes = derived_host_sync_bytes;
    }
    if (summary.arrayfire_host_sync_groups.empty()) {
        summary.arrayfire_host_sync_groups =
            HostSyncGroupValues(derived_host_sync_groups);
    }
    if (summary.arrayfire_host_sync_summary.empty()) {
        summary.arrayfire_host_sync_summary =
            FormatHostSyncGroups(summary.arrayfire_host_sync_groups);
    }

    if (!summary.available) {
        summary.residency_verdict = "unavailable";
        summary.residency_reason = "No training trace is available.";
        return;
    }
    if (!saw_context_bind) {
        summary.residency_verdict = "missing_execution_context";
        summary.residency_reason =
            "No execution device context bind event was recorded.";
        return;
    }
    if (!IsTerminalStatus(summary.status)) {
        summary.residency_verdict = "in_progress";
        summary.residency_reason =
            "Run has not reached a terminal state yet.";
        return;
    }
    if (!IsSuccessfulTerminalStatus(summary.status)) {
        summary.residency_verdict = "terminal_without_residency_pass";
        summary.residency_reason =
            "Run did not complete successfully.";
        return;
    }
    // Strict and Strict + path: both keep the run on its device
    if (RecordedExecutionPolicyIsStrict(summary.execution_policy) &&
        summary.execution_platform == "arrayfire") {
        summary.residency_verdict =
            "strict_arrayfire_declared_boundaries";
        summary.residency_reason =
            "Strict ArrayFire run completed on the selected device; declared "
            "host output boundaries are recorded separately.";
        return;
    }

    summary.residency_verdict = "compatibility_completed";
    summary.residency_reason =
        "Run completed under the compatibility policy, which may recover on "
        "ArrayFire's CPU backend.";
}

} // namespace

TrainingTraceCollector& TrainingTraceCollector::Instance() {
    if (auto* probe = ScopedProbeDiagnostics::Current()) return probe->trace;
    static TrainingTraceCollector collector;
    return collector;
}

double TrainingTraceCollector::RunMsLocked() const {
    const long long now = std::chrono::steady_clock::now().time_since_epoch().count();
    const long long started = run_started_ns_.load(std::memory_order_relaxed);
    using Ticks = std::chrono::steady_clock::duration;
    return std::chrono::duration<double, std::milli>(Ticks(now - started)).count();
}

long long TrainingTraceCollector::StartRun(const std::string& run_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const long long now = std::chrono::steady_clock::now().time_since_epoch().count();
    run_started_ns_.store(std::max(now, RunStartedNs() + 1), std::memory_order_relaxed);
    // The host-tensor peak shown with the run is this run's, not the highest
    // since the Engine started.
    if (!ScopedProbeDiagnostics::Current()) MemoryManager::ResetPeak();
    run_id_ = run_id;
    randomness_ = TrainingRandomness{};
    status_ = "running";
    events_.clear();
    loader_events_.clear();
    next_sequence_ = 0;
    scores_ = {};
    materialization_events_.clear();
    warnings_.clear();
    execution_context_event_ = TrainingTraceEvent{};
    has_execution_context_event_ = false;
    placement_plan_event_ = TrainingTraceEvent{};
    has_placement_plan_event_ = false;
    transfer_event_count_ = 0;
    transfer_known_bytes_ = 0;
    transfer_reason_counts_.clear();
    synchronization_event_count_ = 0;
    synchronization_known_bytes_ = 0;
    synchronization_reason_counts_.clear();
    arrayfire_host_sync_count_ = 0;
    arrayfire_host_sync_bytes_ = 0;
    arrayfire_host_sync_groups_.clear();
    host_upload_count_ = 0;
    host_upload_bytes_ = 0;
    host_upload_groups_.clear();
    provider_dispatch_count_ = 0;
    provider_groups_.clear();
    compute_path_summary_.clear();
    compute_path_off_expected_ = false;
    stage_timings_.clear();
    declared_output_boundary_count_ = 0;
    events_since_write_ = 0;
    MaybePersistLocked(true);
    return RunStartedNs();
}

void TrainingTraceCollector::ResetTimings() {
    std::lock_guard<std::mutex> lock(mutex_);
    stage_timings_.clear();
    ++revision_;
}

void TrainingTraceCollector::RecordNamedTiming(const std::string& name, float duration_ms) {
    if (!(duration_ms >= 0.0f)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) return;
    ++revision_;
    auto& timing = stage_timings_[name];
    timing.stage = name;
    ++timing.count;
    timing.total_ms += duration_ms;
    timing.max_ms = std::max(timing.max_ms, static_cast<double>(duration_ms));
}

void TrainingTraceCollector::RecordStageTiming(TrainingTraceStage stage, float duration_ms) {
    if (!(duration_ms > 0.0f)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) return;
    ++revision_;
    auto& timing = stage_timings_[CrashRunRecorder::StageName(stage)];
    timing.stage = CrashRunRecorder::StageName(stage);
    ++timing.count;
    timing.total_ms += duration_ms;
    timing.max_ms = std::max(timing.max_ms, static_cast<double>(duration_ms));
}

bool TrainingTraceCollector::ContinueRun(const std::string& run_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id.empty() || run_id_.empty() || status_ != "running") {
        return false;
    }

    run_id_ = run_id;
    for (auto& event : events_) {
        event.run_id = run_id_;
    }
    for (auto& event : loader_events_) event.run_id = run_id_;
    for (auto& event : materialization_events_) {
        event.run_id = run_id_;
    }
    if (has_execution_context_event_) {
        execution_context_event_.run_id = run_id_;
    }
    if (has_placement_plan_event_) {
        placement_plan_event_.run_id = run_id_;
    }
    MaybePersistLocked(true);
    return true;
}

void TrainingTraceCollector::RecordStage(TrainingTraceStage stage,
                                         int epoch,
                                         int batch,
                                         int total_batches,
                                         float loss,
                                         float accuracy,
                                         float duration_ms,
                                         const std::string& status,
                                         const std::string& message,
                                         const LoaderSample* loader) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = CrashRunRecorder::StageName(stage);
    event.thread_id = TraceThreadIdText();
    event.epoch = epoch;
    event.batch = batch;
    event.total_batches = total_batches;
    event.loss = loss;
    event.accuracy = accuracy;
    event.duration_ms = duration_ms;
    event.status = status;
    event.message = message;
    if (duration_ms > 0.0f) {
        auto& timing = stage_timings_[event.stage];
        timing.stage = event.stage;
        ++timing.count;
        timing.total_ms += duration_ms;
        timing.max_ms = std::max(timing.max_ms, static_cast<double>(duration_ms));
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    // A training stage names no node and no output boundary: the event goes
    // to the recent events only (moved: a batch records several).
    event.sequence = ++next_sequence_;
    if (stage == TrainingTraceStage::BatchCallback && scores_.kind != RunMetric::Unknown) {
        RunScore reading;
        reading.epoch = epoch;
        reading.loss = loss;
        reading.sequence = event.sequence;
        if (ScoreIsPercent(scores_.kind)) reading.value = accuracy;
        scores_.train = reading;
        scores_.batch_pending = true;
        scores_.validation_skipped = false;
        event.metric_scope = "batch";
        event.reading = std::make_shared<RunScore>(reading);
    }
    if (loader) {
        event.loader = *loader;
        loader_events_.push_back(event);
        if (loader_events_.size() > 64) loader_events_.pop_front();
    }
    events_.push_back(std::move(event));
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    if (status != "ok" && !message.empty()) {
        warnings_.push_back(message);
        if (warnings_.size() > 50) {
            warnings_.erase(warnings_.begin());
        }
    }

    MaybePersistLocked(IsFailureStatus(status));
}

void TrainingTraceCollector::RecordRuntimeWarning(const std::string& source,
                                                  const std::string& message) {
    RecordRuntimeEvent(source, message, "warning");
}

void TrainingTraceCollector::RecordRuntimeEvent(const std::string& stage,
                                                const std::string& message,
                                                const std::string& status) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    if (status != "ok") {
        std::string warning = stage;
        if (!warning.empty() && !message.empty()) {
            warning += ": ";
        }
        warning += message;
        warnings_.push_back(warning);
        if (warnings_.size() > 50) {
            warnings_.erase(warnings_.begin());
        }
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = stage.empty() ? "RuntimeEvent" : stage;
    event.thread_id = TraceThreadIdText();
    event.status = status.empty() ? "ok" : status;
    event.message = message;
    if (!events_.empty()) {
        const auto& latest = events_.back();
        event.epoch = latest.epoch;
        event.batch = latest.batch;
        event.total_batches = latest.total_batches;
        event.loss = latest.loss;
        event.accuracy = latest.accuracy;
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    // Counted here, not only from the recent events: a run declares its
    // loss readback once, at the start, and the event leaves the recent
    // window after a few dozen batches.
    if (event.stage == "TrainingExecutor.OutputBoundary") {
        ++declared_output_boundary_count_;
    }
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(IsFailureStatus(event.status));
}

void TrainingTraceCollector::RecordPinMemoryTransferStatus(
    const PinMemoryTransferStatus& status,
    const std::string& message,
    const std::string& severity) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    const std::string event_status = severity.empty() ? "ok" : severity;
    if (event_status != "ok") {
        std::string warning = "DataLoader.PinMemoryTransfer";
        if (!message.empty()) {
            warning += ": " + message;
        }
        warnings_.push_back(warning);
        if (warnings_.size() > 50) {
            warnings_.erase(warnings_.begin());
        }
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "DataLoader.PinMemoryTransfer";
    event.thread_id = TraceThreadIdText();
    event.status = event_status;
    event.message = message;
    event.node_id = status.node_id;
    event.node_name = status.node_name;
    event.pin_memory_requested = status.requested;
    event.transfer_mode = status.effective_mode;
    event.transfer_reason = status.reason_code;
    event.transfer_backend = status.backend;
    event.transfer_batch_size = status.batch_size;
    if (!events_.empty()) {
        const auto& latest = events_.back();
        event.epoch = latest.epoch;
        event.batch = latest.batch;
        event.total_batches = latest.total_batches;
        event.loss = latest.loss;
        event.accuracy = latest.accuracy;
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    ++transfer_event_count_;
    ++transfer_reason_counts_[
        TransferSummaryKey(event.transfer_mode, event.transfer_reason)];
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(IsFailureStatus(event.status));
}

void TrainingTraceCollector::RecordArrayFireHostSync(
    const ArrayFireHostSyncEvent& sync) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "ArrayFire.HostSync";
    event.thread_id = TraceThreadIdText();
    event.status = "ok";
    event.compute_backend = sync.selected_backend;
    event.transfer_mode = "arrayfire_to_host";
    event.transfer_reason = sync.reason_code;
    event.transfer_backend = sync.selected_backend;
    event.arrayfire_host_sync_bytes = sync.bytes;
    event.arrayfire_host_sync_reason = sync.reason_code;
    event.arrayfire_host_sync_category = sync.attribution_category.empty()
        ? "unknown"
        : sync.attribution_category;
    event.arrayfire_host_sync_operation = sync.attribution_operation;
    event.arrayfire_host_sync_shape = sync.tensor_shape;
    event.arrayfire_host_sync_dtype = sync.tensor_dtype;
    event.arrayfire_host_sync_layout = sync.tensor_layout;
    event.message = sync.operation_name.empty()
        ? "ArrayFire tensor data synchronized to host"
        : sync.operation_name + " synchronized ArrayFire tensor data to host";
    if (!sync.context.empty()) {
        event.message += ". Context: " + sync.context;
    }
    if (!events_.empty()) {
        const auto& latest = events_.back();
        event.epoch = latest.epoch;
        event.batch = latest.batch;
        event.total_batches = latest.total_batches;
        event.loss = latest.loss;
        event.accuracy = latest.accuracy;
        event.validation_loss = latest.validation_loss;
        event.validation_accuracy = latest.validation_accuracy;
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    ++transfer_event_count_;
    transfer_known_bytes_ += sync.bytes;
    ++transfer_reason_counts_[
        TransferSummaryKey(event.transfer_mode, event.transfer_reason)];
    ++synchronization_event_count_;
    synchronization_known_bytes_ += sync.bytes;
    ++synchronization_reason_counts_[
        ReasonSummaryKey(event.arrayfire_host_sync_reason)];
    ++arrayfire_host_sync_count_;
    arrayfire_host_sync_bytes_ += sync.bytes;
    TrainingTraceHostSyncGroup group;
    group.category = event.arrayfire_host_sync_category;
    group.reason = event.arrayfire_host_sync_reason;
    group.operation = event.arrayfire_host_sync_operation;
    group.shape = event.arrayfire_host_sync_shape;
    group.dtype = event.arrayfire_host_sync_dtype;
    group.layout = event.arrayfire_host_sync_layout;
    group.event_count = 1;
    group.bytes = sync.bytes;
    AddHostSyncGroup(arrayfire_host_sync_groups_, std::move(group));
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(false);
}

void TrainingTraceCollector::RecordHostUpload(
    const TrainingTraceHostSyncGroup& upload) {
    std::lock_guard<std::mutex> lock(mutex_);
    // A finished run keeps its id: a later Run Test must not add to it.
    if (run_id_.empty() || status_ != "running") {
        return;
    }
    // Counted, not logged as events: a batcher uploads every batch and the
    // recent-events window would hold nothing else.
    ++revision_;
    host_upload_count_ += upload.event_count;
    host_upload_bytes_ += upload.bytes;
    AddHostSyncGroup(host_upload_groups_, upload);
}

void TrainingTraceCollector::RecordProviderDispatch(
    const TrainingTraceHostSyncGroup& dispatch, const std::string& detail, ProviderDispatchNote note) {
    bool first_of_group = false;
    const bool not_served = dispatch.reason == NeuralDispatchOutcomeName(NeuralDispatchOutcome::NotServed);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // A finished run keeps its id: a later Run Test must not add to it.
        if (run_id_.empty() || status_ != "running") {
            return;
        }
        // Counted, not logged as events: a provider layer dispatches every batch
        // (an RL run, thousands a second), so one key and no copy for a known group.
        // An op no provider serves is reported once per run, not per call:
        // it is no dispatch a provider answered
        ++revision_;
        if (!not_served) provider_dispatch_count_ += dispatch.event_count;
        const std::string key = HostSyncGroupKey(dispatch);
        const auto known = provider_groups_.find(key);
        if (known != provider_groups_.end()) {
            known->second.event_count += dispatch.event_count;
            known->second.bytes += dispatch.bytes;
        } else {
            first_of_group = true;
            provider_groups_.emplace(key, dispatch);
        }
    }
    if (!first_of_group || note == ProviderDispatchNote::None) return;
    const std::string message = dispatch.operation + " " + dispatch.reason + " on " + dispatch.layout + ": " + detail;
    if (note == ProviderDispatchNote::Warning) {
        RecordRuntimeWarning("NeuralProvider." + dispatch.category, message);
    } else {
        // Not a warning: the run computes correctly on ArrayFire. It is in the
        // run's events so the path and what to do about it can be read there.
        RecordRuntimeEvent("NeuralProvider.NotServed", message, "ok");
    }
}

void TrainingTraceCollector::RecordTrainingRandomness(const TrainingRandomness& randomness) {
    std::lock_guard<std::mutex> lock(mutex_);
    randomness_ = randomness;
    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordExecutionDeviceContext(
    const ExecutionDeviceContext& context) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "ExecutionDeviceContext.Bind";
    event.thread_id = TraceThreadIdText();
    event.status = context.valid ? "ok" : "warning";
    event.message = context.Describe();
    event.compute_backend = context.effective_backend;
    event.requested_backend = context.requested_backend;
    event.requested_device_id = context.requested_device_id;
    event.effective_backend = context.effective_backend;
    event.effective_device_id = context.effective_device_id;
    event.effective_device_name = context.device_name;
    event.execution_platform = context.platform;
    event.execution_context_id = context.route_identity;
    event.physical_fingerprint = context.physical_fingerprint;
    event.identity_confidence =
        DeviceIdentityConfidenceName(context.identity_confidence);
    event.requested_qualification_evidence_available =
        context.requested_qualification.evidence_available;
    event.requested_route_qualified =
        context.requested_qualification.qualified;
    event.requested_qualification_matrix_id =
        context.requested_qualification.matrix_id;
    event.requested_qualification_message =
        context.requested_qualification.message;
    event.effective_qualification_evidence_available =
        context.effective_qualification.evidence_available;
    event.effective_route_qualified =
        context.effective_qualification.qualified;
    event.effective_qualification_matrix_id =
        context.effective_qualification.matrix_id;
    event.effective_qualification_message =
        context.effective_qualification.message;
    event.capability_generation = context.capability_generation;
    event.activation_succeeded = context.activation_succeeded;
    event.execution_validated = context.execution_validated;
    event.selection_fallback_applied = context.selection_fallback_applied;
    event.preflight_stage = context.preflight_stage;
    event.preflight_error_code = context.preflight_error_code;
    event.stage_backend = context.effective_backend;
    event.stage_device_id = context.effective_device_id;
    event.stage_device_name = context.device_name;
    event.execution_policy = context.ExecutionPolicyName();
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    execution_context_event_ = event;
    has_execution_context_event_ = true;
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    if (!context.valid) {
        warnings_.push_back(event.message);
        if (warnings_.size() > 50) {
            warnings_.erase(warnings_.begin());
        }
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordComputePathRecord(const std::string& stage, const std::string& line,
                                                     bool off_expected_path) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (run_id_.empty() || line.empty()) return;
        if (line == compute_path_summary_ && off_expected_path == compute_path_off_expected_) return;
        ++revision_;
        compute_path_summary_ = line;
        compute_path_off_expected_ = off_expected_path;
    }
    RecordRuntimeEvent(stage, line, off_expected_path ? "warning" : "ok");
}

void TrainingTraceCollector::RecordPlacementPlan(
    const std::string& fingerprint,
    uint64_t entry_count,
    const std::string& placement_summary,
    const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "TrainingExecutor.PlacementPlan";
    event.thread_id = TraceThreadIdText();
    event.status = "ok";
    event.message = message;
    event.placement_fingerprint = fingerprint;
    event.placement_entry_count = entry_count;
    event.placement_summary = placement_summary;
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    placement_plan_event_ = event;
    has_placement_plan_event_ = true;
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordTaskProgress(
    uint64_t task_id,
    const std::string& task_name,
    const std::string& task_stage,
    float progress,
    const std::string& message,
    const std::string& status,
    int node_id,
    const std::string& node_name,
    uint64_t estimated_memory_bytes,
    uint64_t processed_items,
    uint64_t total_items,
    const std::string& memory_risk_level,
    uint64_t available_memory_bytes,
    uint64_t safe_memory_budget_bytes,
    bool process_memory_detected,
    uint64_t process_resident_memory_bytes,
    uint64_t process_private_memory_bytes,
    uint64_t process_resident_growth_bytes,
    const std::string& process_private_memory_name,
    const std::string& process_memory_source,
    std::optional<long long> trace_start) {
    TrainingTraceEvent event;
    event.stage = task_stage.empty() ? "TaskProgress" : task_stage;
    event.status = status.empty() ? "running" : status;
    event.message = message;
    event.training_task = trace_start.has_value() || node_id >= 0;
    event.metric_scope = event.training_task ? "task" : "background";
    event.task_id = task_id;
    event.task_name = task_name;
    event.task_stage = task_stage;
    event.task_progress = std::clamp(progress, 0.0f, 1.0f);
    event.node_id = node_id;
    event.node_name = node_name;
    event.estimated_memory_bytes = estimated_memory_bytes;
    event.available_memory_bytes = available_memory_bytes;
    event.safe_memory_budget_bytes = safe_memory_budget_bytes;
    event.memory_risk_level = memory_risk_level;
    event.process_memory_detected = process_memory_detected;
    event.process_resident_memory_bytes = process_resident_memory_bytes;
    event.process_private_memory_bytes = process_private_memory_bytes;
    event.process_resident_growth_bytes = process_resident_growth_bytes;
    event.process_private_memory_name = process_private_memory_name;
    event.process_memory_source = process_memory_source;
    event.processed_items = processed_items;
    event.total_items = total_items;
    RecordTaskEvent(std::move(event), trace_start);
}

void TrainingTraceCollector::RecordTaskEvent(TrainingTraceEvent event,
                                              std::optional<long long> trace_start,
                                              bool ends_preparation) {
    std::lock_guard<std::mutex> lock(mutex_);
    // A delayed callback must not change a finished trace or the next run.
    // ContinueRun renames a preparation trace without changing its start.
    if (run_id_.empty() || status_ != "running" ||
        (trace_start && *trace_start != RunStartedNs())) return;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.thread_id = TraceThreadIdText();
    if (!events_.empty()) {
        const auto& latest = events_.back();
        event.epoch = latest.epoch;
        event.batch = latest.batch;
        event.total_batches = latest.total_batches;
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;

    // Only explicitly scoped run-level preparation may omit a node.
    if (event.node_id >= 0 || (trace_start && event.metric_scope == "materialization")) {
        materialization_events_.push_back(event);
        while (materialization_events_.size() > settings_.max_recent_events) {
            materialization_events_.pop_front();
        }
    }

    if (event.metric_scope != "background" && IsTrainingTaskAttentionStatus(event.status) &&
        !event.message.empty()) {
        warnings_.push_back(event.task_name + ": " + event.message);
        if (warnings_.size() > 50) {
            warnings_.erase(warnings_.begin());
        }
    }

    if (ends_preparation) status_ = event.status;
    const bool force = event.status != "running";
    events_.push_back(std::move(event));
    while (events_.size() > settings_.max_recent_events) events_.pop_front();
    MaybePersistLocked(force);
}

void TrainingTraceCollector::SetRunMetric(RunMetric kind) {
    std::lock_guard<std::mutex> lock(mutex_);
    scores_.kind = kind;
    ++revision_;
}

TrainingRunScores TrainingTraceCollector::Scores() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return scores_;
}

void TrainingTraceCollector::RecordEpochMetrics(RunScore train, RunScore validation, float duration_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) return;
    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.sequence = ++next_sequence_;
    event.thread_id = TraceThreadIdText();
    event.epoch = train.epoch;
    event.loss = train.loss;
    const bool measured = validation.epoch > 0;
    event.stage = "TrainingEpochCompleted";
    event.metric_scope = "train";
    event.duration_ms = duration_ms;
    train.sequence = event.sequence;
    scores_.train = train;
    scores_.batch_pending = false;
    scores_.validation_skipped = !measured;
    if (ScoreIsPercent(scores_.kind)) event.accuracy = train.value.value_or(kNoAccuracy);
    event.reading = std::make_shared<RunScore>(train);
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    events_.push_back(event);

    // The epoch clock covers both passes. Do not attribute it to validation alone.
    event.duration_ms = -1.f;
    event.stage = measured ? "ValidationCompleted" : "ValidationSkipped";
    event.metric_scope = "validation";
    event.sequence = ++next_sequence_;
    event.reading.reset();
    if (measured) {
        validation.sequence = event.sequence;
        scores_.validation = validation;
        event.validation_loss = validation.loss;
        if (ScoreIsPercent(scores_.kind)) event.validation_accuracy = validation.value.value_or(kNoAccuracy);
        event.reading = std::make_shared<RunScore>(validation);
    }
    events_.push_back(std::move(event));
    while (events_.size() > settings_.max_recent_events) events_.pop_front();
    MaybePersistLocked(measured);
}

void TrainingTraceCollector::RecordCheckpointSaved(
    int epoch,
    const std::string& checkpoint_path,
    float validation_loss,
    float validation_accuracy,
    bool is_best_checkpoint) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = is_best_checkpoint ? "BestCheckpointUpdated" : "CheckpointSaved";
    event.thread_id = TraceThreadIdText();
    event.epoch = epoch;
    event.validation_loss = validation_loss;
    event.validation_accuracy = validation_accuracy;
    event.metric_scope = "checkpoint";
    event.checkpoint_path = checkpoint_path;
    event.is_best_checkpoint = is_best_checkpoint;
    RunScore saved;
    if (scores_.validation.epoch == epoch) saved = scores_.validation;
    saved.epoch = epoch;
    saved.loss = validation_loss;
    saved.sequence = next_sequence_ + 1;
    if (ScoreIsPercent(scores_.kind)) saved.value = validation_accuracy;
    event.reading = std::make_shared<RunScore>(saved);
    if (is_best_checkpoint) {
        scores_.best = saved;
        scores_.best_path = checkpoint_path;
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordCheckpointRestored(
    int epoch,
    const std::string& checkpoint_path,
    float validation_loss,
    float validation_accuracy,
    std::optional<float> best_c_index,
    int64_t step) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "CheckpointRestored";
    event.thread_id = TraceThreadIdText();
    event.epoch = epoch;
    event.validation_loss = validation_loss;
    event.validation_accuracy = validation_accuracy;
    event.metric_scope = "active_model";
    RunScore active;
    if (scores_.best.epoch == epoch) active = scores_.best;
    active.epoch = epoch;
    active.loss = validation_loss;
    active.step = step;
    if (ScoreIsPercent(scores_.kind)) active.value = validation_accuracy;
    if (scores_.kind == RunMetric::Concordance && best_c_index && *best_c_index >= 0.f)
        active.value = best_c_index;
    // A resumed run can restore a checkpoint saved before this trace started.
    if (!scores_.best.epoch) {
        scores_.best = active;
        scores_.best_path = checkpoint_path;
    }
    active.sequence = next_sequence_ + 1;
    scores_.restored = active;
    event.reading = std::make_shared<RunScore>(active);
    event.checkpoint_path = checkpoint_path;
    event.is_best_checkpoint = true;
    event.message = "Active model restored from best validation checkpoint";
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordHeldOutTestMetrics(
    RunScore test,
    const std::string& active_model_provenance,
    const std::string& checkpoint_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) {
        return;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = "HeldOutTestCompleted";
    event.thread_id = TraceThreadIdText();
    event.epoch = test.epoch;
    event.loss = test.loss;
    if (ScoreIsPercent(scores_.kind)) event.accuracy = test.value.value_or(kNoAccuracy);
    test.sequence = next_sequence_ + 1;
    scores_.test = test;
    event.reading = std::make_shared<RunScore>(test);
    event.metric_scope = "test";
    event.checkpoint_path = checkpoint_path;
    event.message = "Held-out Test evaluated active model provenance: " +
        active_model_provenance;
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::RecordTerminalEvent(
    const std::string& terminal_status,
    const std::string& terminal_reason,
    int epoch,
    float loss,
    float accuracy,
    std::optional<long long> finish_if_active) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty()) return;
    if (finish_if_active) {
        // Setup can fail before an executor exists to publish the outcome.
        if (*finish_if_active != RunStartedNs() || status_ != "running") return;
        status_ = terminal_status;
    }

    TrainingTraceEvent event;
    event.timestamp = TraceUtcSecondStamp();
    event.run_ms = RunMsLocked();
    event.run_id = run_id_;
    event.stage = terminal_status == "early_stopped"
        ? "EarlyStopped"
        : "TrainingTerminal";
    event.thread_id = TraceThreadIdText();
    event.epoch = epoch;
    event.loss = loss;
    event.accuracy = accuracy;
    event.status = terminal_status.empty() ? "completed" : terminal_status;
    event.message = terminal_reason;
    event.terminal_reason = terminal_reason;
    if (scores_.train.epoch == epoch && epoch > 0) {
        event.metric_scope = scores_.batch_pending ? "batch" : "train";
        event.reading = std::make_shared<RunScore>(scores_.train);
    }
    PopulateStageExecutionContext(event);
    PopulateMemorySnapshot(event);
    event.sequence = ++next_sequence_;
    events_.push_back(event);
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }

    MaybePersistLocked(true);
}

void TrainingTraceCollector::FinishRun(const std::string& status) {
    std::lock_guard<std::mutex> lock(mutex_);
    status_ = status;
    MaybePersistLocked(true);
}

void TrainingTraceCollector::Configure(const TrainingTraceSettings& settings) {
    std::lock_guard<std::mutex> lock(mutex_);
    settings_ = settings;
    if (settings_.persist_every_n_events < 1) {
        settings_.persist_every_n_events = 1;
    }
    if (settings_.max_recent_events < 20) {
        settings_.max_recent_events = 20;
    }
    while (events_.size() > settings_.max_recent_events) {
        events_.pop_front();
    }
    while (materialization_events_.size() > settings_.max_recent_events) {
        materialization_events_.pop_front();
    }
    MaybePersistLocked(true);
}

TrainingTraceSettings TrainingTraceCollector::GetSettings() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return settings_;
}

bool TrainingTraceCollector::IsRunning() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !run_id_.empty() && status_ == "running";
}

std::optional<TrainingNodeProgress> TrainingTraceCollector::LatestNodeProgress() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_id_.empty() || status_ != "running") return std::nullopt;
    // The separately retained materialization history may contain older nodes
    // that have already aged out of the canvas's recent-event window.
    for (auto it = events_.rbegin(); it != events_.rend(); ++it) {
        if (it->node_id < 0) continue;
        return TrainingNodeProgress{it->node_id, it->task_name, it->task_stage.empty() ? it->stage : it->task_stage,
                                    it->message, it->task_progress, it->processed_items, it->total_items,
                                    it->estimated_memory_bytes};
    }
    return std::nullopt;
}

TrainingTraceSummary TrainingTraceCollector::Snapshot() const {
    TrainingTraceSummary summary;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        summary = SnapshotLocked();
    }
    PopulateRunLevelTraceSummary(summary);
    return summary;
}

std::optional<TrainingTraceSummary> TrainingTraceCollector::SnapshotIfChanged(uint64_t& cursor) const {
    std::optional<TrainingTraceSummary> summary;
    uint64_t observed;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cursor == revision_) return std::nullopt;
        observed = revision_;
        summary.emplace(SnapshotLocked());
    }
    PopulateRunLevelTraceSummary(*summary);
    cursor = observed;
    return summary;
}

TrainingTraceSummary TrainingTraceCollector::SnapshotLocked() const {
    TrainingTraceSummary summary;
    summary.available = !run_id_.empty();
    summary.run_id = run_id_;
    summary.scores = scores_;
    summary.randomness = randomness_;
    summary.status = status_;
    summary.warnings = warnings_;
    summary.loader_events.assign(loader_events_.begin(), loader_events_.end());
    summary.recent_events.assign(events_.begin(), events_.end());
    summary.materialization_events.assign(
        materialization_events_.begin(), materialization_events_.end());
    summary.transfer_event_count = transfer_event_count_;
    summary.transfer_known_bytes = transfer_known_bytes_;
    summary.transfer_summary = FormatReasonCounts(transfer_reason_counts_);
    summary.synchronization_event_count = synchronization_event_count_;
    summary.synchronization_known_bytes = synchronization_known_bytes_;
    summary.synchronization_summary =
        FormatReasonCounts(synchronization_reason_counts_);
    summary.arrayfire_host_sync_count = arrayfire_host_sync_count_;
    summary.arrayfire_host_sync_bytes = arrayfire_host_sync_bytes_;
    summary.arrayfire_host_sync_groups =
        HostSyncGroupValues(arrayfire_host_sync_groups_);
    summary.arrayfire_host_sync_summary =
        FormatHostSyncGroups(summary.arrayfire_host_sync_groups);
    summary.host_upload_count = host_upload_count_;
    summary.host_upload_bytes = host_upload_bytes_;
    summary.host_upload_groups = HostSyncGroupValues(host_upload_groups_);
    summary.host_upload_summary = FormatHostSyncGroups(summary.host_upload_groups);
    summary.provider_dispatch_count = provider_dispatch_count_;
    summary.provider_groups = HostSyncGroupValues(provider_groups_);
    summary.provider_summary = FormatHostSyncGroups(summary.provider_groups);
    for (const auto& [name, timing] : stage_timings_) summary.stage_timings.push_back(timing);
    if (has_placement_plan_event_) {
        summary.placement_fingerprint =
            placement_plan_event_.placement_fingerprint;
        summary.placement_entry_count =
            placement_plan_event_.placement_entry_count;
        summary.placement_summary = placement_plan_event_.placement_summary;
    }
    summary.compute_path_summary = compute_path_summary_;
    summary.compute_path_off_expected = compute_path_off_expected_;
    summary.declared_output_boundary_count =
        declared_output_boundary_count_;
    if (has_execution_context_event_) {
        summary.execution_platform =
            execution_context_event_.execution_platform;
        summary.requested_backend =
            execution_context_event_.requested_backend;
        summary.requested_device_id =
            execution_context_event_.requested_device_id;
        summary.effective_backend =
            execution_context_event_.effective_backend;
        summary.effective_device_id =
            execution_context_event_.effective_device_id;
        summary.effective_device_name =
            execution_context_event_.effective_device_name;
        summary.execution_context_id =
            execution_context_event_.execution_context_id;
        summary.physical_fingerprint =
            execution_context_event_.physical_fingerprint;
        summary.identity_confidence =
            execution_context_event_.identity_confidence;
        summary.requested_qualification_evidence_available =
            execution_context_event_.requested_qualification_evidence_available;
        summary.requested_route_qualified =
            execution_context_event_.requested_route_qualified;
        summary.requested_qualification_matrix_id =
            execution_context_event_.requested_qualification_matrix_id;
        summary.requested_qualification_message =
            execution_context_event_.requested_qualification_message;
        summary.effective_qualification_evidence_available =
            execution_context_event_.effective_qualification_evidence_available;
        summary.effective_route_qualified =
            execution_context_event_.effective_route_qualified;
        summary.effective_qualification_matrix_id =
            execution_context_event_.effective_qualification_matrix_id;
        summary.effective_qualification_message =
            execution_context_event_.effective_qualification_message;
        summary.activation_succeeded =
            execution_context_event_.activation_succeeded;
        summary.execution_validated =
            execution_context_event_.execution_validated;
        summary.selection_fallback_applied =
            execution_context_event_.selection_fallback_applied;
        summary.preflight_stage = execution_context_event_.preflight_stage;
        summary.preflight_error_code =
            execution_context_event_.preflight_error_code;
        summary.execution_policy = execution_context_event_.execution_policy;
    }
    PopulateLatestResult(summary);
    return summary;
}

namespace {

constexpr auto kPersistedTraceValidationInterval = std::chrono::seconds(1);

struct PersistedTraceCache {
    std::mutex mutex;
    std::filesystem::path path;
    std::optional<std::filesystem::file_time_type> write_time;
    uintmax_t file_size = 0;
    std::shared_ptr<const TrainingTraceSummary> summary;
    std::chrono::steady_clock::time_point next_validation{};
    bool initialized = false;
};

PersistedTraceCache& GetPersistedTraceCache() {
    static PersistedTraceCache cache;
    return cache;
}

void InvalidatePersistedTraceCache() {
    auto& cache = GetPersistedTraceCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.initialized = false;
    cache.next_validation = {};
}

// The trace file's document, from a SnapshotLocked() summary (the run-level
// fields are derived here, off the collector's lock). LoadLastTrace() reads
// it back.
nlohmann::json TraceFileDocument(TrainingTraceSummary summary) {
    // The recorded groups, before any derived from the events.
    nlohmann::json host_sync_groups = nlohmann::json::array();
    for (const auto& group : summary.arrayfire_host_sync_groups) {
        host_sync_groups.push_back(HostSyncGroupToJson(group));
    }
    PopulateRunLevelTraceSummary(summary);
    nlohmann::json events = nlohmann::json::array();
    for (const auto& event : summary.recent_events) {
        events.push_back(EventToJson(event));
    }
    nlohmann::json requests = nlohmann::json::array();
    for (const auto& event : summary.loader_events) requests.push_back(EventToJson(event));
    nlohmann::json materialization_events = nlohmann::json::array();
    for (const auto& event : summary.materialization_events) {
        materialization_events.push_back(EventToJson(event));
    }
    nlohmann::json upload_groups = nlohmann::json::array();
    for (const auto& group : summary.host_upload_groups) {
        upload_groups.push_back(HostSyncGroupToJson(group));
    }
    nlohmann::json provider_groups = nlohmann::json::array();
    for (const auto& group : summary.provider_groups) {
        provider_groups.push_back(HostSyncGroupToJson(group));
    }
    return {
        {"run_id", summary.run_id},
        {"randomness", summary.randomness},
        {"run_scores", summary.scores},
        {"status", summary.status},
        {"events", std::move(events)},
        {"loader_events", std::move(requests)},
        {"materialization_events", std::move(materialization_events)},
        {"warnings", summary.warnings},
        {"transfer_event_count", summary.transfer_event_count},
        {"transfer_known_bytes", summary.transfer_known_bytes},
        {"transfer_summary", summary.transfer_summary},
        {"synchronization_event_count", summary.synchronization_event_count},
        {"synchronization_known_bytes", summary.synchronization_known_bytes},
        {"synchronization_summary", summary.synchronization_summary},
        {"arrayfire_host_sync_count", summary.arrayfire_host_sync_count},
        {"arrayfire_host_sync_bytes", summary.arrayfire_host_sync_bytes},
        {"arrayfire_host_sync_groups", std::move(host_sync_groups)},
        {"arrayfire_host_sync_summary", summary.arrayfire_host_sync_summary},
        {"host_upload_count", summary.host_upload_count},
        {"host_upload_bytes", summary.host_upload_bytes},
        {"host_upload_groups", std::move(upload_groups)},
        {"host_upload_summary", summary.host_upload_summary},
        {"provider_dispatch_count", summary.provider_dispatch_count},
        {"provider_groups", std::move(provider_groups)},
        {"provider_summary", summary.provider_summary},
        {"execution_platform", summary.execution_platform},
        {"requested_backend", summary.requested_backend},
        {"requested_device_id", summary.requested_device_id},
        {"effective_backend", summary.effective_backend},
        {"effective_device_id", summary.effective_device_id},
        {"effective_device_name", summary.effective_device_name},
        {"execution_context_id", summary.execution_context_id},
        {"physical_fingerprint", summary.physical_fingerprint},
        {"identity_confidence", summary.identity_confidence},
        {"requested_qualification_evidence_available", summary.requested_qualification_evidence_available},
        {"requested_route_qualified", summary.requested_route_qualified},
        {"requested_qualification_matrix_id", summary.requested_qualification_matrix_id},
        {"requested_qualification_message", summary.requested_qualification_message},
        {"effective_qualification_evidence_available", summary.effective_qualification_evidence_available},
        {"effective_route_qualified", summary.effective_route_qualified},
        {"effective_qualification_matrix_id", summary.effective_qualification_matrix_id},
        {"effective_qualification_message", summary.effective_qualification_message},
        {"activation_succeeded", summary.activation_succeeded},
        {"execution_validated", summary.execution_validated},
        {"selection_fallback_applied", summary.selection_fallback_applied},
        {"preflight_stage", summary.preflight_stage},
        {"preflight_error_code", summary.preflight_error_code},
        {"execution_policy", summary.execution_policy},
        {"declared_output_boundary_count", summary.declared_output_boundary_count},
        {"placement_fingerprint", summary.placement_fingerprint},
        {"placement_entry_count", summary.placement_entry_count},
        {"placement_summary", summary.placement_summary},
        {"compute_path_summary", summary.compute_path_summary},
        {"compute_path_off_expected", summary.compute_path_off_expected},
        {"residency_verdict", summary.residency_verdict},
        {"residency_reason", summary.residency_reason}};
}

std::shared_ptr<const TrainingTraceSummary> LoadCachedLastTrace() {
    const auto path = CurrentTracePath();
    const auto now = std::chrono::steady_clock::now();
    auto& cache = GetPersistedTraceCache();
    std::lock_guard<std::mutex> lock(cache.mutex);

    if (cache.initialized && cache.path == path &&
        now < cache.next_validation) {
        return cache.summary;
    }

    std::error_code error;
    const auto write_time = std::filesystem::last_write_time(path, error);
    if (error) {
        cache.path = path;
        cache.write_time.reset();
        cache.file_size = 0;
        cache.summary.reset();
        cache.next_validation = now + kPersistedTraceValidationInterval;
        cache.initialized = true;
        return {};
    }

    const auto file_size = std::filesystem::file_size(path, error);
    if (error) {
        return {};
    }

    if (cache.initialized && cache.path == path &&
        cache.write_time.has_value() &&
        *cache.write_time == write_time && cache.file_size == file_size) {
        cache.next_validation = now + kPersistedTraceValidationInterval;
        return cache.summary;
    }

    auto summary = TrainingTraceCollector::LoadLastTrace();
    if (!summary.has_value()) {
        return {};
    }

    cache.path = path;
    cache.write_time = write_time;
    cache.file_size = file_size;
    cache.summary = std::make_shared<const TrainingTraceSummary>(std::move(*summary));
    cache.next_validation = now + kPersistedTraceValidationInterval;
    cache.initialized = true;
    return cache.summary;
}

template <typename Source>
TrainingDeviceTrace DeviceTrace(const std::string& run_id, const std::string& status,
                                const std::string& timestamp, const Source& device,
                                const Source& placement) {
    TrainingDeviceTrace view;
    view.available = !run_id.empty();
    view.run_id = run_id;
    view.status = status;
    view.latest_timestamp = timestamp;
    view.placement_fingerprint = placement.placement_fingerprint;
    view.placement_entry_count = placement.placement_entry_count;
    view.requested_backend = device.requested_backend;
    view.requested_device_id = device.requested_device_id;
    view.effective_backend = device.effective_backend;
    view.effective_device_id = device.effective_device_id;
    view.effective_device_name = device.effective_device_name;
    view.physical_fingerprint = device.physical_fingerprint;
    view.identity_confidence = device.identity_confidence;
    view.requested_qualification_evidence_available = device.requested_qualification_evidence_available;
    view.requested_route_qualified = device.requested_route_qualified;
    view.requested_qualification_matrix_id = device.requested_qualification_matrix_id;
    view.effective_qualification_evidence_available = device.effective_qualification_evidence_available;
    view.effective_route_qualified = device.effective_route_qualified;
    view.effective_qualification_matrix_id = device.effective_qualification_matrix_id;
    view.execution_validated = device.execution_validated;
    view.selection_fallback_applied = device.selection_fallback_applied;
    view.preflight_stage = device.preflight_stage;
    view.execution_policy = device.execution_policy;
    return view;
}

} // namespace

TrainingTraceSummary TrainingTraceCollector::LatestTrace() {
    auto live = Instance().Snapshot();
    if (live.available && !live.run_id.empty()) {
        return live;
    }
    if (auto persisted = LoadCachedLastTrace()) {
        return *persisted;
    }
    return live;
}

TrainingDeviceTrace TrainingTraceCollector::LatestDeviceTrace() {
    auto& live = Instance();
    {
        std::lock_guard<std::mutex> lock(live.mutex_);
        if (!live.run_id_.empty()) {
            // StartRun clears both records. They survive event history eviction.
            return DeviceTrace(live.run_id_, live.status_,
                               live.events_.empty() ? "" : live.events_.back().timestamp,
                               live.execution_context_event_, live.placement_plan_event_);
        }
    }
    if (auto saved = LoadCachedLastTrace()) {
        return DeviceTrace(saved->run_id, saved->status, saved->latest_timestamp, *saved, *saved);
    }
    return {};
}

std::optional<TrainingTraceSummary> TrainingTraceCollector::LoadLastTrace() {
    const auto path = CurrentTracePath();
    if (!std::filesystem::exists(path)) {
        return std::nullopt;
    }

    try {
        std::ifstream file(path);
        nlohmann::json j;
        file >> j;

        TrainingTraceSummary summary;
        summary.available = true;
        summary.run_id = j.value("run_id", "");
        summary.scores = j.value("run_scores", TrainingRunScores{});
        if (j.contains("randomness")) summary.randomness = j.at("randomness").get<TrainingRandomness>();
        summary.status = j.value("status", "");
        summary.warnings = j.value("warnings", std::vector<std::string>{});
        summary.transfer_event_count =
            j.value("transfer_event_count", uint64_t{0});
        summary.transfer_known_bytes =
            j.value("transfer_known_bytes", uint64_t{0});
        summary.transfer_summary = j.value("transfer_summary", "");
        summary.synchronization_event_count =
            j.value("synchronization_event_count", uint64_t{0});
        summary.synchronization_known_bytes =
            j.value("synchronization_known_bytes", uint64_t{0});
        summary.synchronization_summary =
            j.value("synchronization_summary", "");
        summary.arrayfire_host_sync_count =
            j.value("arrayfire_host_sync_count", uint64_t{0});
        summary.arrayfire_host_sync_bytes =
            j.value("arrayfire_host_sync_bytes", uint64_t{0});
        summary.arrayfire_host_sync_summary =
            j.value("arrayfire_host_sync_summary", "");
        if (j.contains("arrayfire_host_sync_groups") &&
            j["arrayfire_host_sync_groups"].is_array()) {
            for (const auto& item : j["arrayfire_host_sync_groups"]) {
                summary.arrayfire_host_sync_groups.push_back(
                    HostSyncGroupFromJson(item));
            }
        }
        summary.host_upload_count = j.value("host_upload_count", uint64_t{0});
        summary.host_upload_bytes = j.value("host_upload_bytes", uint64_t{0});
        summary.host_upload_summary = j.value("host_upload_summary", "");
        if (j.contains("host_upload_groups") && j["host_upload_groups"].is_array()) {
            for (const auto& item : j["host_upload_groups"]) {
                summary.host_upload_groups.push_back(HostSyncGroupFromJson(item));
            }
        }
        summary.provider_dispatch_count = j.value("provider_dispatch_count", uint64_t{0});
        summary.provider_summary = j.value("provider_summary", "");
        if (j.contains("provider_groups") && j["provider_groups"].is_array()) {
            for (const auto& item : j["provider_groups"]) {
                summary.provider_groups.push_back(HostSyncGroupFromJson(item));
            }
        }
        summary.placement_fingerprint =
            j.value("placement_fingerprint", "");
        summary.placement_entry_count =
            j.value("placement_entry_count", uint64_t{0});
        summary.placement_summary = j.value("placement_summary", "");
        summary.compute_path_summary = j.value("compute_path_summary", "");
        summary.compute_path_off_expected = j.value("compute_path_off_expected", false);
        summary.execution_platform = j.value("execution_platform", "");
        summary.requested_backend = j.value("requested_backend", "");
        summary.requested_device_id = j.value("requested_device_id", 0);
        summary.effective_backend = j.value("effective_backend", "");
        summary.effective_device_id = j.value("effective_device_id", 0);
        summary.effective_device_name = j.value("effective_device_name", "");
        summary.execution_context_id = j.value("execution_context_id", "");
        summary.physical_fingerprint = j.value("physical_fingerprint", "");
        summary.identity_confidence = j.value("identity_confidence", "");
        summary.requested_qualification_evidence_available =
            j.value("requested_qualification_evidence_available", false);
        summary.requested_route_qualified =
            j.value("requested_route_qualified", false);
        summary.requested_qualification_matrix_id =
            j.value("requested_qualification_matrix_id", "");
        summary.requested_qualification_message =
            j.value("requested_qualification_message", "");
        summary.effective_qualification_evidence_available =
            j.value("effective_qualification_evidence_available", false);
        summary.effective_route_qualified =
            j.value("effective_route_qualified", false);
        summary.effective_qualification_matrix_id =
            j.value("effective_qualification_matrix_id", "");
        summary.effective_qualification_message =
            j.value("effective_qualification_message", "");
        summary.activation_succeeded =
            j.value("activation_succeeded", false);
        summary.execution_validated =
            j.value("execution_validated", false);
        summary.selection_fallback_applied =
            j.value("selection_fallback_applied", false);
        summary.preflight_stage = j.value("preflight_stage", "");
        summary.preflight_error_code = j.value("preflight_error_code", 0);
        summary.execution_policy = j.value("execution_policy", "");
        summary.declared_output_boundary_count =
            j.value("declared_output_boundary_count", uint64_t{0});
        if (j.contains("events") && j["events"].is_array()) {
            for (const auto& item : j["events"]) {
                summary.recent_events.push_back(EventFromJson(item));
            }
        }
        training_trace_detail::RemoveLegacyNonAttentionTaskWarnings(summary);
        if (j.contains("loader_events") && j["loader_events"].is_array()) {
            for (const auto& item : j["loader_events"]) {
                summary.loader_events.push_back(EventFromJson(item));
                if (summary.loader_events.size() == 64) break;
            }
        }
        if (j.contains("materialization_events") &&
            j["materialization_events"].is_array()) {
            for (const auto& item : j["materialization_events"]) {
                summary.materialization_events.push_back(EventFromJson(item));
            }
        } else {
            for (const auto& event : summary.recent_events) {
                if (event.node_id >= 0 &&
                    (event.metric_scope == "task" || event.task_id != 0)) {
                    summary.materialization_events.push_back(event);
                }
            }
        }
        PopulateLatestResult(summary);
        PopulateRunLevelTraceSummary(summary);
        return summary;
    } catch (...) {
        return std::nullopt;
    }
}

// Writes the trace file. A routine write hands the writer thread a snapshot
// and returns: the thread builds the document and replaces the file. A newer
// snapshot replaces one still waiting, so at most one waits. A forced write
// is made on the caller's thread and is on disk when WriteNow returns.
// Snapshots are numbered in recording order and the file never goes back to
// an older one: a waiting snapshot older than a forced write is dropped, one
// being written finishes first, and one taken before a forced write but
// written after it is skipped.
//
// Locks: queue_mutex_ guards pending_, writing_, stopping_ and thread_;
// file_mutex_ guards written_sequence_ and the file (and its fixed temporary
// sibling). Neither is held while taking the other. The collector calls
// Post and WriteNow under its own mutex_; the writer thread never takes it.
class TrainingTraceCollector::FileWriter {
public:
    struct Capture {
        uint64_t sequence = 0;
        std::filesystem::path path;
        TrainingTraceSummary summary;  // SnapshotLocked()
    };

    FileWriter() = default;
    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;

    // Writes what is waiting, then stops the thread.
    ~FileWriter() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void Post(Capture snapshot) {
        bool handed_over = false;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            // Started at the first routine write: a process that only
            // forces writes, or persists none, runs no thread.
            if (!thread_.joinable()) {
                try {
                    thread_ = std::thread([this] { Run(); });
                } catch (...) {
                    // No thread to be had: written below, as a forced one.
                }
            }
            if (thread_.joinable()) {
                pending_ = std::move(snapshot);
                handed_over = true;
            }
        }
        if (handed_over) {
            queue_cv_.notify_all();
        } else {
            WriteNow(std::move(snapshot));
        }
    }

    void WriteNow(Capture snapshot) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (pending_ && pending_->sequence < snapshot.sequence) pending_.reset();
        }
        queue_cv_.notify_all();  // a Flush waiting on the dropped snapshot
        std::lock_guard<std::mutex> file_lock(file_mutex_);
        WriteFileLocked(std::move(snapshot));
    }

    void Flush() {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this] { return !pending_ && !writing_; });
    }

private:
    void Run() {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        for (;;) {
            queue_cv_.wait(lock, [this] { return stopping_ || pending_.has_value(); });
            if (!pending_) return;  // stopping, nothing left to write
            Capture snapshot = std::move(*pending_);
            pending_.reset();
            writing_ = true;
            lock.unlock();
            {
                std::lock_guard<std::mutex> file_lock(file_mutex_);
                WriteFileLocked(std::move(snapshot));
            }
            lock.lock();
            writing_ = false;
            queue_cv_.notify_all();
        }
    }

    // Under file_mutex_.
    void WriteFileLocked(Capture snapshot) {
        if (snapshot.sequence <= written_sequence_) return;
        // Counted when tried: a failed write is not retried with an older one.
        written_sequence_ = snapshot.sequence;
        try {
            std::filesystem::create_directories(snapshot.path.parent_path());
            if (WriteJsonFileAtomically(snapshot.path, TraceFileDocument(std::move(snapshot.summary)))) {
                InvalidatePersistedTraceCache();
            }
        } catch (...) {
            // Debug tracing must never break training.
        }
    }

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::optional<Capture> pending_;
    bool writing_ = false;
    bool stopping_ = false;
    std::thread thread_;
    std::mutex file_mutex_;
    uint64_t written_sequence_ = 0;
};

TrainingTraceCollector::TrainingTraceCollector() : writer_(std::make_unique<FileWriter>()) {
    // The writer invalidates this cache until the collector is destroyed:
    // made first, it is destroyed after the collector.
    GetPersistedTraceCache();
}

TrainingTraceCollector::~TrainingTraceCollector() = default;

void TrainingTraceCollector::FlushPersistedTrace() {
    writer_->Flush();
}

void TrainingTraceCollector::MaybePersistLocked(bool force) {
    // Even without disk persistence, live readers need committed changes.
    ++revision_;
    if (!settings_.persist_enabled) {
        return;
    }

    if (!force) {
        ++events_since_write_;
        const auto write_interval = static_cast<size_t>(
            std::max(1, settings_.persist_every_n_events));
        if (events_since_write_ < write_interval) {
            return;
        }
    }
    events_since_write_ = 0;

    // Only the copy is made here, on the recording thread; the document is
    // built and written by whoever writes the file.
    FileWriter::Capture snapshot{++write_sequence_, CurrentTracePath(), SnapshotLocked()};
    if (force) {
        writer_->WriteNow(std::move(snapshot));
    } else {
        writer_->Post(std::move(snapshot));
    }
}

void RecordNeuralDispatchForActiveTrace(const NeuralDispatchEvent& event) {
    using Note = TrainingTraceCollector::ProviderDispatchNote;
    TrainingTraceHostSyncGroup dispatch;
    dispatch.category = event.provider_id.empty() ? std::string("no provider") : event.provider_id;
    dispatch.reason = NeuralDispatchOutcomeName(event.outcome);
    dispatch.operation = event.layer + " " + event.op;
    dispatch.dtype = "float32";
    dispatch.layout = event.device;
    dispatch.event_count = 1;
    Note note = Note::Warning;
    if (event.outcome == NeuralDispatchOutcome::Ran) {
        note = Note::None;
    } else if (event.outcome == NeuralDispatchOutcome::NotServed) {
        // Nothing offered for the op on this device family (every op on the
        // CPU) is the designed path: counted, and said nowhere. A provider
        // that is missing and can be supplied is said once, as information.
        // A thread off the run's bound device is an Engine fault: a warning.
        const bool designed = event.reason == BackendFallbackReasonName(BackendFallbackReason::ProviderNotOffered);
        const bool mismatch = event.reason == BackendFallbackReasonName(BackendFallbackReason::TargetMismatch);
        note = mismatch ? Note::Warning : designed ? Note::None : Note::Information;
    }
    TrainingTraceCollector::Instance().RecordProviderDispatch(
        dispatch, event.reason.empty() ? event.detail : event.reason + ": " + event.detail, note);
}

} // namespace cyxwiz
