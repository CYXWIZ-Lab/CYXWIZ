#include "../../core/runtime_timeline_layout.h"
#include "studio_debugger_panel.h"
#include "../../core/debug_preparation.h"
#include "../../core/live_graph_compile.h"
#include "../../core/studio_recording.h"
#include "../../core/studio_compare_presentation.h"
#include "../../core/project_manager.h"
#include "studio_debugger_widgets.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/debug_loss_metric_explainer.h"
#include "../../core/debug_training_graph_diff.h"
#include "../../core/training_manager.h"
#include "../../core/training_activity.h"
#include "../../core/node_metadata_registry.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>

namespace cyxwiz {

namespace {

ImVec4 LevelColor(IssueLevel level) {
    switch (level) {
        case IssueLevel::Error:   return DebuggerDanger();
        case IssueLevel::Warning: return DebuggerWarning();
        case IssueLevel::Info:    return DebuggerInfo();
    }
    return DebuggerText();
}

ImVec4 RecommendationColor(DebugRecommendationSeverity severity) {
    switch (severity) {
        case DebugRecommendationSeverity::Critical:
            return DebuggerDanger();
        case DebugRecommendationSeverity::Warning:
            return DebuggerWarning();
        case DebugRecommendationSeverity::Info:
            return DebuggerInfo();
    }
    return DebuggerText();
}

const char* ClassifyTrainingWarning(const std::string& text) {
    std::string lower = text;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    if (lower.find("pin") != std::string::npos &&
        lower.find("memory") != std::string::npos) {
        return "Data transfer";
    }
    if (lower.find("fallback") != std::string::npos ||
        (lower.find("gpu") != std::string::npos &&
         lower.find("cpu") != std::string::npos)) {
        return "Device fallback";
    }
    if (lower.find("cuda") != std::string::npos ||
        lower.find("arrayfire") != std::string::npos ||
        lower.find("gpu") != std::string::npos) {
        return "GPU";
    }
    if (lower.find("memory") != std::string::npos ||
        lower.find("allocation") != std::string::npos ||
        lower.find("alloc") != std::string::npos) {
        return "Memory";
    }
    return "Warning";
}

int CountTraceStatus(const StudioDebuggerSnapshot& session, const std::string& status) {
    int count = 0;
    for (const auto& trace : session.traces) {
        if (trace.status == status) {
            ++count;
        }
    }
    return count;
}

int CountRecommendationSeverity(const StudioDebuggerSnapshot& session,
                                DebugRecommendationSeverity severity) {
    int count = 0;
    for (const auto& rec : session.recommendations) {
        if (rec.severity == severity) {
            ++count;
        }
    }
    return count;
}

const TrainingTraceEvent* FindLatestPinMemoryTransferEvent(
    const TrainingTraceSummary& trace) {
    for (auto it = trace.recent_events.rbegin();
         it != trace.recent_events.rend();
         ++it) {
        if (it->pin_memory_requested || !it->transfer_mode.empty()) {
            return &(*it);
        }
    }
    return nullptr;
}

bool IsPreprocessingTrace(const DebugTraceRecord& trace) {
    return trace.role == DebugTraceRole::RawInput ||
        trace.role == DebugTraceRole::PreprocessingOutput ||
        trace.role == DebugTraceRole::FeatureTensor ||
        trace.phase.find("Text") != std::string::npos ||
        trace.phase.find("Preprocessing") != std::string::npos;
}

bool IsGradientTrace(const DebugTraceRecord& trace) {
    return trace.role == DebugTraceRole::Gradient ||
        trace.phase.find("Backward") != std::string::npos ||
        trace.status == "zero" ||
        trace.status == "nan";
}

bool IsShapeTrace(const DebugTraceRecord& trace) {
    return !trace.input_shape.empty() ||
        !trace.output_shape.empty() ||
        trace.status == "shape_mismatch" ||
        trace.payload.contains("predicted_shape") ||
        trace.payload.contains("actual_shape");
}

bool IsValueTrace(const DebugTraceRecord& trace) {
    return trace.role == DebugTraceRole::Activation ||
        trace.role == DebugTraceRole::Prediction ||
        trace.role == DebugTraceRole::Target ||
        trace.role == DebugTraceRole::Loss ||
        trace.payload.contains("loss") ||
        trace.payload.contains("average_loss") ||
        trace.payload.contains("numeric_summary_available") ||
        trace.payload.contains("prediction_target_shape_check_available") ||
        trace.payload.contains("token_ids_preview");
}

bool IsRuntimeTrace(const DebugTraceRecord& trace) {
    return trace.duration_ms > 0.0f ||
        trace.phase == "TensorLifecycle" ||
        trace.phase.find("Backend") != std::string::npos ||
        trace.phase.find("SmokeRun") != std::string::npos ||
        trace.phase.find("Train") != std::string::npos ||
        trace.status == "failed" ||
        trace.status == "warning";
}

bool IsAttentionTrace(const DebugTraceRecord& trace) {
    const auto payload_count = [&trace](const char* key) {
        if (!trace.payload.contains(key) || !trace.payload.at(key).is_number()) {
            return 0.0;
        }
        return trace.payload.at(key).get<double>();
    };
    const bool payload_failed =
        trace.payload.contains("success") &&
        trace.payload.at("success").is_boolean() &&
        !trace.payload.at("success").get<bool>();

    return trace.status == "failed" ||
        trace.status == "warning" ||
        trace.status == "blocked" ||
        trace.status == "shape_mismatch" ||
        trace.status == "zero" ||
        trace.status == "nan" ||
        trace.role == DebugTraceRole::Warning ||
        trace.role == DebugTraceRole::Error ||
        !trace.issues.empty() ||
        payload_failed ||
        payload_count("warning_count") > 0.0 ||
        payload_count("error_count") > 0.0;
}

std::string FormatBytesCompact(uint64_t bytes) {
    const char* units[] = {"B", "KB", "MB", "GB"};
    double value = static_cast<double>(bytes);
    int unit = 0;
    while (value >= 1024.0 && unit < 3) {
        value /= 1024.0;
        ++unit;
    }

    std::ostringstream out;
    if (unit == 0) {
        out << bytes << units[unit];
    } else {
        out.setf(std::ios::fixed);
        out << std::setprecision(value >= 100.0 ? 0 : 1) << value << units[unit];
    }
    return out.str();
}

bool JsonHas(const nlohmann::json& payload, const char* key) {
    return payload.contains(key) && !payload.at(key).is_null();
}

std::string JsonString(const nlohmann::json& payload, const char* key,
                       const std::string& fallback = "") {
    if (!JsonHas(payload, key)) {
        return fallback;
    }
    const auto& value = payload.at(key);
    if (value.is_string()) {
        return value.get<std::string>();
    }
    return value.dump();
}

double JsonNumber(const nlohmann::json& payload, const char* key, double fallback = 0.0) {
    if (!JsonHas(payload, key) || !payload.at(key).is_number()) {
        return fallback;
    }
    return payload.at(key).get<double>();
}

bool JsonBool(const nlohmann::json& payload, const char* key, bool fallback = false) {
    if (!JsonHas(payload, key) || !payload.at(key).is_boolean()) {
        return fallback;
    }
    return payload.at(key).get<bool>();
}

std::string TraceOutcomeLabel(const DebugTraceRecord& trace) {
    if (JsonHas(trace.payload, "success") && trace.payload.at("success").is_boolean()) {
        return trace.payload.at("success").get<bool>() ? "Success" : "Needs attention";
    }
    if (IsAttentionTrace(trace)) {
        return "Needs attention";
    }
    if (trace.status == "ok" || trace.status == "passed" ||
        trace.status == "ready" || trace.status == "captured") {
        return "Captured";
    }
    return "Unknown";
}

ImVec4 TraceOutcomeColor(const DebugTraceRecord& trace) {
    const std::string outcome = TraceOutcomeLabel(trace);
    if (outcome == "Success" || outcome == "Captured") {
        return DebuggerSuccess();
    }
    if (outcome == "Needs attention") {
        return DebuggerWarning();
    }
    return DebuggerMuted();
}

std::string TraceSourceLabel(const DebugTraceRecord& trace) {
    const auto& payload = trace.payload;
    const std::string producer = JsonString(payload, "trace_producer");
    const std::string diagnostic_phase = JsonString(payload, "diagnostic_phase");

    if (producer == "DebugOperatorTraceProducer" ||
        JsonBool(payload, "operator_backed", false)) {
        return "operator-backed preprocessing trace";
    }
    if (trace.phase == "GraphSnapshot") {
        return "graph snapshot trace";
    }
    if (trace.phase == "Compile") {
        return "compile gate trace";
    }
    if (trace.phase == "Preflight") {
        return "preflight gate trace";
    }
    if (trace.phase.find("SmokeRun") != std::string::npos ||
        diagnostic_phase.find("SmokeRun") != std::string::npos) {
        return "Smoke Run real-data trace";
    }
    if (trace.phase.find("LocalDebug") != std::string::npos ||
        diagnostic_phase.find("LocalDebug") != std::string::npos) {
        return "synthetic Local Debug trace";
    }
    if (trace.phase.find("Text") != std::string::npos ||
        diagnostic_phase.find("text") != std::string::npos) {
        return "text preprocessing trace";
    }
    if (trace.phase.find("Backend") != std::string::npos ||
        diagnostic_phase.find("backend") != std::string::npos) {
        return "backend placement trace";
    }
    if (trace.phase.find("Memory") != std::string::npos ||
        diagnostic_phase.find("memory") != std::string::npos) {
        return "estimated memory trace";
    }
    if (trace.phase.find("Export") != std::string::npos ||
        diagnostic_phase.find("export") != std::string::npos) {
        return "export correlation trace";
    }
    if (trace.phase == "ArtifactConsistency" ||
        diagnostic_phase == "artifact_consistency") {
        return "artifact consistency trace";
    }
    if (trace.phase.find("Crash") != std::string::npos ||
        diagnostic_phase.find("crash") != std::string::npos) {
        return "crash import trace";
    }
    if (trace.role == DebugTraceRole::StudioEvent) {
        return "Studio event trace";
    }
    if (producer.empty()) {
        return "debug trace";
    }
    return producer;
}

std::string JsonArrayPreview(const nlohmann::json& payload, const char* key, size_t limit = 32) {
    if (!JsonHas(payload, key) || !payload.at(key).is_array()) {
        return "";
    }
    const auto& values = payload.at(key);
    std::string out;
    const size_t n = std::min(values.size(), limit);
    for (size_t i = 0; i < n; ++i) {
        if (i) {
            out += ", ";
        }
        if (values[i].is_string()) {
            out += values[i].get<std::string>();
        } else {
            out += values[i].dump();
        }
    }
    if (values.size() > limit) {
        out += ", ...";
    }
    return out;
}

std::string BatchColumnPreview(const nlohmann::json& payload,
                               const char* key,
                               size_t limit = 8) {
    if (!JsonHas(payload, key) || !payload.at(key).is_array()) {
        return "";
    }

    const auto& columns = payload.at(key);
    std::ostringstream out;
    const size_t count = std::min(columns.size(), limit);
    for (size_t i = 0; i < count; ++i) {
        if (i) out << ", ";
        const auto& column = columns[i];
        if (!column.is_object()) {
            out << column.dump();
            continue;
        }
        out << JsonString(column, "name", "(unnamed)");
    }
    return out.str();
}

std::string JsonObjectPreview(const nlohmann::json& payload,
                              const char* key,
                              size_t limit = 6) {
    if (!JsonHas(payload, key) || !payload.at(key).is_object()) {
        return {};
    }
    const auto& object = payload.at(key);
    std::ostringstream out;
    size_t count = 0;
    for (auto it = object.begin(); it != object.end() && count < limit;
         ++it, ++count) {
        if (count > 0) out << ", ";
        out << it.key() << "=";
        if (it.value().is_string()) {
            out << it.value().get_ref<const std::string&>();
        } else {
            out << it.value().dump();
        }
    }
    if (object.size() > limit) out << ", ...";
    return out.str();
}

void RenderBatchInspection(const DebugTraceRecord& trace,
                           bool include_separator = true) {
    const auto& payload = trace.payload;
    if (!JsonBool(payload, "batch_inspector", false)) {
        return;
    }

    if (include_separator) {
        ImGui::Separator();
    }
    ImGui::TextUnformatted("First batch details");
    ImGui::TextDisabled(
        "Debug-only evidence; normal training does not perform this inspection pass.");

    if (ImGui::BeginTable("BatchInspectionOverview", 2,
                          ImGuiTableFlags_BordersInnerH |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_SizingStretchProp)) {
        const auto row = [](const char* label, const std::string& value) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextDisabled("%s", label);
            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", value.c_str());
        };
        row("Dataset", JsonString(payload, "dataset_name", "(unknown)"));
        row("Batcher", JsonString(payload, "batcher_source", "(unknown)"));
        row("Rows", std::to_string(static_cast<size_t>(
            JsonNumber(payload, "actual_row_count"))) + " actual / " +
            std::to_string(static_cast<size_t>(
                JsonNumber(payload, "requested_batch_size"))) +
            " requested (limit " + std::to_string(static_cast<size_t>(
                JsonNumber(payload, "bounded_row_limit"))) + ")");
        row("Feature tensor", "[" +
            JsonArrayPreview(payload, "feature_tensor_shape") + "]  " +
            JsonString(payload, "feature_tensor_dtype", "unknown"));
        row("Label tensor", "[" +
            JsonArrayPreview(payload, "label_tensor_shape") + "]  " +
            JsonString(payload, "label_tensor_dtype", "unknown"));
        ImGui::EndTable();
    }

    if (JsonHas(payload, "dtype_conversions") &&
        payload.at("dtype_conversions").is_array() &&
        !payload.at("dtype_conversions").empty()) {
        ImGui::Spacing();
        ImGui::Text("Dtype conversion");
        if (ImGui::BeginTable("BatchInspectionDTypes", 3,
                              ImGuiTableFlags_BordersInnerV |
                              ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Role");
            ImGui::TableSetupColumn("Arrow source");
            ImGui::TableSetupColumn("Tensor");
            ImGui::TableHeadersRow();
            for (const auto& conversion : payload.at("dtype_conversions")) {
                if (!conversion.is_object()) continue;
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("%s", JsonString(
                    conversion, "role", "unknown").c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::TextWrapped("%s", JsonString(
                    conversion, "source_dtypes", "unknown").c_str());
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%s", JsonString(
                    conversion, "tensor_dtype", "unknown").c_str());
            }
            ImGui::EndTable();
        }
    }

    const auto render_columns = [&payload](const char* label,
                                            const char* preview_key,
                                            const char* count_key,
                                            const char* truncated_key,
                                            const char* tree_id,
                                            const char* table_id) {
        if (!JsonHas(payload, preview_key) ||
            !payload.at(preview_key).is_array() ||
            payload.at(preview_key).empty()) {
            ImGui::TextDisabled("%s columns: unavailable", label);
            return;
        }
        const auto& columns = payload.at(preview_key);
        const size_t total = static_cast<size_t>(JsonNumber(payload, count_key));
        const std::string names = BatchColumnPreview(payload, preview_key);
        ImGui::TextWrapped("%s columns (%zu total): %s%s",
            label, total, names.c_str(),
            (columns.size() > 8 || JsonBool(payload, truncated_key, false))
                ? ", ..." : "");
        ImGui::TextDisabled("Showing %zu inline; %zu metadata rows stored%s.",
            std::min<size_t>(columns.size(), 8), columns.size(),
            JsonBool(payload, truncated_key, false)
                ? " (bounded preview)" : "");

        const std::string tree_label = std::string("Stored column metadata##") + tree_id;
        if (!ImGui::TreeNode(tree_label.c_str())) return;
        if (ImGui::BeginTable(table_id, 3,
                              ImGuiTableFlags_BordersInnerV |
                              ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Column");
            ImGui::TableSetupColumn("Arrow dtype");
            ImGui::TableSetupColumn("Tensor dtype");
            ImGui::TableHeadersRow();
            for (const auto& column : columns) {
                if (!column.is_object()) continue;
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("%s", JsonString(
                    column, "name", "(unnamed)").c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%s", JsonString(
                    column, "source_dtype", "unknown").c_str());
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%s", JsonString(
                    column, "tensor_dtype", "unknown").c_str());
            }
            ImGui::EndTable();
        }
        ImGui::TreePop();
    };

    ImGui::Spacing();
    ImGui::Text("Column provenance");
    render_columns("Feature", "feature_columns_preview",
                   "feature_column_count", "feature_columns_truncated",
                   "BatchFeatures", "BatchFeatureColumns");
    render_columns("Label", "label_columns_preview",
                   "label_column_count", "label_columns_truncated",
                   "BatchLabels", "BatchLabelColumns");

    if (JsonBool(payload, "null_summary_available", false)) {
        ImGui::Text("Source nulls");
        ImGui::Text("Features: %.0f", JsonNumber(payload, "feature_null_count"));
        ImGui::SameLine(180.0f);
        ImGui::Text("Labels: %.0f", JsonNumber(payload, "label_null_count"));
        ImGui::TextDisabled("%.0f selected source cells inspected",
                    JsonNumber(payload, "inspected_source_value_count"));
    } else {
        ImGui::TextDisabled("Source null summary unavailable.");
    }

    if (JsonBool(payload, "padding_summary_available", false)) {
        ImGui::Text("Sequence length: min %.0f, mean %.2f, max %.0f",
                    JsonNumber(payload, "sequence_length_min"),
                    JsonNumber(payload, "sequence_length_mean"),
                    JsonNumber(payload, "sequence_length_max"));
        ImGui::Text("Padding: %.0f values (%.2f%%)",
                    JsonNumber(payload, "pad_count"),
                    JsonNumber(payload, "pad_ratio") * 100.0);
        const std::string lengths = JsonArrayPreview(payload, "sequence_lengths");
        if (!lengths.empty()) ImGui::TextWrapped("Row lengths: %s", lengths.c_str());
    } else if (JsonHas(payload, "padding_summary_reason")) {
        ImGui::TextDisabled("Padding summary unavailable: %s",
                            JsonString(payload, "padding_summary_reason").c_str());
    }

    if (JsonBool(payload, "class_balance_available", false)) {
        ImGui::Text("First-batch class balance");
        const auto& counts = payload.at("class_counts");
        const double row_count = JsonNumber(payload, "actual_row_count");
        if (counts.is_array() &&
            ImGui::BeginTable("BatchInspectionClassBalance", 3,
                              ImGuiTableFlags_BordersInnerV |
                              ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Class");
            ImGui::TableSetupColumn("Count");
            ImGui::TableSetupColumn("Batch share");
            ImGui::TableHeadersRow();
            for (const auto& item : counts) {
                if (!item.is_object()) continue;
                const double count = JsonNumber(item, "count");
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("%.0f", JsonNumber(item, "class_index"));
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%.0f", count);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%.1f%%", row_count > 0.0
                    ? 100.0 * count / row_count : 0.0);
            }
            ImGui::EndTable();
        }
    } else if (JsonHas(payload, "class_balance_reason")) {
        ImGui::TextDisabled("Class balance unavailable: %s",
                            JsonString(payload, "class_balance_reason").c_str());
    }
    ImGui::TextDisabled("Raw feature and label values were not captured.");
    ImGui::TextDisabled("Post-conversion non-finite scan unavailable: %s",
        JsonString(payload, "post_conversion_non_finite_summary_reason").c_str());
}

void RenderSlowPathInspection(const DebugTraceRecord& trace) {
    const auto& payload = trace.payload;
    if (!JsonBool(payload, "slow_path_detector", false)) {
        return;
    }

    ImGui::Separator();
    ImGui::Text("Slow path detector");
    if (JsonBool(payload, "slow_path_candidate_available", false)) {
        ImGui::Text("Largest observed stage: %s (%.2f ms max)",
                    JsonString(payload, "slow_path_candidate_label").c_str(),
                    JsonNumber(payload, "slow_path_candidate_max_ms"));
        ImGui::TextDisabled("Source: %s | scope: %s",
            JsonString(payload, "slow_path_candidate_source").c_str(),
            JsonString(payload, "slow_path_candidate_scope").c_str());
    } else {
        ImGui::TextDisabled("No timed stage was available for ranking.");
    }

    const auto stages = payload.find("stage_timings");
    if (stages != payload.end() && stages->is_array()) {
        for (const auto& stage : *stages) {
            const std::string label = JsonString(stage, "label", "Stage");
            if (JsonBool(stage, "timing_available", false)) {
                ImGui::Text("%s: mean %.2f ms, max %.2f ms (%.0f events)",
                            label.c_str(),
                            JsonNumber(stage, "mean_ms"),
                            JsonNumber(stage, "max_ms"),
                            JsonNumber(stage, "event_count"));
            } else {
                ImGui::TextDisabled("%s: unavailable (%s)",
                    label.c_str(),
                    JsonString(stage, "unavailable_reason").c_str());
            }
        }
    }

    ImGui::TextDisabled(
        "Timing semantics: host wall clock; no ArrayFire synchronization was forced.");
    ImGui::TextDisabled(
        "Largest observed stage is a ranking candidate, not a regression verdict or device-kernel profile.");
}

struct LayerTimingRow {
    std::string direction;
    int layer = -1;
    std::string name;
    std::string input_shape;
    std::string output_shape;
    float duration_ms = 0.0f;
};

std::string ExtractTraceToken(const std::string& message, const std::string& key) {
    const std::string prefix = key + "=";
    const size_t start = message.find(prefix);
    if (start == std::string::npos) {
        return "";
    }
    const size_t value_start = start + prefix.size();
    const size_t end = message.find(' ', value_start);
    return message.substr(value_start, end == std::string::npos
        ? std::string::npos
        : end - value_start);
}

std::optional<LayerTimingRow> ParseLayerTimingEvent(const TrainingTraceEvent& event) {
    if (event.stage != "ModelForward" && event.stage != "ModelBackward") {
        return std::nullopt;
    }

    LayerTimingRow row;
    row.direction = event.stage == "ModelForward" ? "Forward" : "Backward";
    const std::string layer = ExtractTraceToken(event.message, "layer");
    if (!layer.empty()) {
        try {
            row.layer = std::stoi(layer);
        } catch (...) {
            row.layer = -1;
        }
    }
    row.name = ExtractTraceToken(event.message, "name");
    row.input_shape = ExtractTraceToken(event.message, "input");
    row.output_shape = ExtractTraceToken(event.message, "output");
    const std::string duration = ExtractTraceToken(event.message, "duration_ms");
    if (!duration.empty()) {
        try {
            row.duration_ms = std::stof(duration);
        } catch (...) {
            row.duration_ms = 0.0f;
        }
    }
    return row;
}

} // namespace

StudioDebuggerPanel::StudioDebuggerPanel()
    : Panel("Studio Debugger", false) {}

void StudioDebuggerPanel::SetSession(StudioDebuggerSnapshot session) {
    // The run already carries its evidence (loaded on the worker); the panel
    // does no disk I/O here and never replaces the run's training truth with
    // whatever trace is newest (tofix96). One copy is kept.
    ResetReplay();
    shown_training_run_.clear();
    training_trace_revision_ = 0;
    session_ = std::move(session);
    parked_latest_.reset();
    selection_error_.clear();
    current_run_id_ = session_.run_id;
    history_loaded_ = false;
    RequestRunHistoryRefresh();
    RestoreRunView();
    has_session_ = true;
    RebuildViewModelIfNeeded();
    selected_trace_index_ = session_.debug_result.layer_traces.empty() ? -1 : 0;
    for (const auto& trace : session_.traces) {
        if ((trace.phase == "DataPipeline" || trace.phase == "SmokeRun") &&
            trace.status == "failed" && trace.node_id >= 0) {
            SelectGraphNode(trace.node_id);
            show_inspector_ = true;
            break;
        }
    }
    run_comparison_trace_.reset();
    run_comparison_baseline_id_.clear();
    run_comparison_current_id_.clear();
}

bool StudioDebuggerPanel::StartRun(StudioDebuggerRunMode mode,
                                   int sample_index,
                                   int explain_node_id, int saved_target, bool saved_pipeline) {
    if (run_in_progress_ || load_in_progress_ || !run_debug_callback_) {
        return false;
    }
    RefreshSmokeCapability();
    const int target = saved_target > 0 ? saved_target : smoke_target_;
    const bool pipeline = mode == StudioDebuggerRunMode::Preflight && explain_node_id < 0 &&
        (saved_target > 0 ? saved_pipeline : check_pipeline_ && smoke_capability_.image_pipeline);
    if (run_wait_callback_) {
        if (auto waiting = run_wait_callback_(mode, sample_index, explain_node_id, target, pipeline)) {
            run_status_message_ = std::move(*waiting);
            return true;
        }
    }
    auto task = std::make_shared<std::function<StudioDebuggerSnapshot(
        const StudioDebuggerRunControl&)>>(
        run_debug_callback_(mode, sample_index, explain_node_id, target, pipeline));
    auto state = std::make_shared<AsyncRunState>();
    state->steps = PlanStudioDebuggerSteps(
        mode, smoke_capability_known_ ? smoke_capability_ : SmokeCapability{true, {}, {}}, pipeline);
    pending_run_state_ = state;
    running_mode_ = mode;
    if (explain_node_id < 0) {
        run_mode_ = mode;
    }
    running_steps_ = state->steps;
    running_step_.clear();
    running_progress_ = 0.0f;
    stop_requested_ = false;
    run_started_ = std::chrono::steady_clock::now();
    pending_explain_node_id_ = explain_node_id;
    run_status_message_.clear();
    run_in_progress_ = true;
    ResetReplay();
    shown_training_run_.clear();
    pending_task_id_ = AsyncTaskManager::Instance().RunAsync(
        std::string("Studio Debugger: ") + StudioDebuggerRunModeLabel(mode),
        [task, state](LambdaTask& async_task) {
            StudioDebuggerRunControl control;
            control.on_progress = [state, &async_task](
                                      const std::vector<StudioDebuggerStep>& steps,
                                      const std::string& running_step,
                                      float progress) {
                {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    state->steps = steps;
                    state->running_step = running_step;
                    state->progress = progress;
                }
                async_task.ReportProgress(progress, running_step);
            };
            control.should_stop = [state, &async_task]() {
                return state->stop.load() || async_task.ShouldStop();
            };
            StudioDebuggerSnapshot result = (*task)(control);
            std::lock_guard<std::mutex> lock(state->mutex);
            state->result = std::move(result);
        },
        nullptr,
        [this, state](bool success, const std::string& error) {
            run_in_progress_ = false;
            pending_task_id_ = 0;
            stop_requested_ = false;
            std::optional<StudioDebuggerSnapshot> result;
            {
                std::lock_guard<std::mutex> lock(state->mutex);
                result = std::move(state->result);
            }
            if (!result) {
                StudioDebuggerSnapshot failed;
                failed.mode = running_mode_;
                failed.outcome = StudioDebuggerOutcome::Failed;
                failed.failure_summary = !success && !error.empty()
                    ? error : "Studio Debugger run ended without a result.";
                result = std::move(failed);
            }
            SetSession(std::move(*result));
            if (pending_explain_node_id_ >= 0) {
                ShowNodeExplanation(pending_explain_node_id_);
            }
            pending_explain_node_id_ = -1;
            if (run_completed_callback_) {
                run_completed_callback_(session_);
            }
        });
    return true;
}

void StudioDebuggerPanel::RequestStop() {
    if (!run_in_progress_ || !pending_run_state_) {
        return;
    }
    pending_run_state_->stop.store(true);
    stop_requested_ = true;
}

void StudioDebuggerPanel::PollRunProgress() {
    if (!run_in_progress_ || !pending_run_state_) {
        return;
    }
    std::lock_guard<std::mutex> lock(pending_run_state_->mutex);
    running_steps_ = pending_run_state_->steps;
    running_step_ = pending_run_state_->running_step;
    running_progress_ = pending_run_state_->progress;
}

void StudioDebuggerPanel::RefreshSmokeCapability() {
    const auto* config = live_compile_ && live_compile_->UpToDate() ? live_compile_->Config() : nullptr;
    smoke_capability_known_ = config != nullptr;
    smoke_capability_ = config ? CompiledSmokeCapability(*config) : SmokeCapability{};
}

bool StudioDebuggerPanel::RecordingBusy() const {
    return run_in_progress_ || load_in_progress_ || TrainingManager::Instance().IsTrainingActive() ||
           TrainingActivity::RLActive();
}

std::string StudioDebuggerPanel::RunScope() const {
    return all_projects_ ? std::string{} : StudioProjectKey(ProjectManager::Instance().GetProjectRoot());
}

void StudioDebuggerPanel::EnsureHistory() {
    const auto scope = RunScope();
    if (history_scope_ != scope) {
        differences_.reset();
        selection_error_.clear();
    }
    if ((!history_loaded_ || history_scope_ != scope) && !RecordingBusy()) RequestRunHistoryRefresh();
    // Leave live evidence intact when a saved recording falls outside the filter.
    if (scope.empty() || load_in_progress_ || run_in_progress_) return;
    if (!shown_training_run_.empty() && shown_training_read_ && Recording().project != scope) {
        ResetReplay();
        shown_training_run_.clear();
        differences_.reset();
    }
    if (shown_training_run_.empty() && has_session_ && session_.run_id != current_run_id_ &&
        Recording().project != scope) {
        auto rows = std::move(session_.run_history);
        if (parked_latest_) {
            session_ = std::move(*parked_latest_);
            RestoreRunView();
            parked_latest_.reset();
        } else {
            session_ = {};
            run_view_.reset();
            has_session_ = false;
        }
        session_.run_history = std::move(rows);
        ResetReplay();
        SelectGraphNode(-1);
    }
}

void StudioDebuggerPanel::RequestRunHistoryRefresh() {
    if (history_refresh_in_progress_) {
        return;
    }
    history_refresh_in_progress_ = true;
    history_failed_ = false;
    history_error_.clear();
    const auto project = RunScope();
    history_scope_ = project;
    session_.run_history.clear();
    training_run_rows_.clear();
    recent_runs_.clear();
    auto state = std::make_shared<AsyncLoadState>();
    auto training = std::make_shared<std::vector<training_snapshots::RunRow>>();
    auto recent = std::make_shared<std::vector<training_snapshots::RunRow>>();
    AsyncTaskManager::Instance().RunAsync(
        "Studio Debugger: saved runs",
        [state, training, recent, project](LambdaTask&) {
            auto history = DebugRunStore::ListRecent(8, project);
            for (const auto& id : ListRunsWithLayerCaptures(true)) {
                const auto record = LoadTrainingRunRecord(id);
                const auto origin = record ? StudioRecording::Decode(record->studio_graph).project : std::string{};
                if (!project.empty() && origin != project)
                    continue;
                const auto captures = ListLayerCaptureInfo(id);
                if (!record && std::none_of(captures.begin(), captures.end(), [](const auto& c) { return c.epoch > 0; })) continue;
                auto row = training_snapshots::TrainingRunRow(id, record, captures);
                row.project = origin;
                training->push_back(std::move(row));
                if (training->size() >= 8) break;
            }
            *recent = *training;
            for (const auto& run : history) {
                auto row = training_snapshots::DebugRunRow(run);
                row.project = StudioRecording::Decode(run.studio_graph).project;
                recent->push_back(std::move(row));
            }
            std::stable_sort(recent->begin(), recent->end(), [](const auto& a, const auto& b) {
                return studio_compare::RunTimeKey(a.when, a.run_id) > studio_compare::RunTimeKey(b.when, b.run_id);
            });
            std::lock_guard<std::mutex> lock(state->mutex);
            state->history = std::move(history);
        },
        nullptr,
        [this, state, training, recent, project](bool ok, const std::string& error) {
            history_refresh_in_progress_ = false;
            if (project != RunScope()) {
                RequestRunHistoryRefresh();
                return;
            }
            history_loaded_ = true;
            history_failed_ = !ok;
            if (!ok) { history_error_ = error; return; }
            training_run_rows_ = std::move(*training);
            recent_runs_ = std::move(*recent);
            std::lock_guard<std::mutex> lock(state->mutex);
            session_.run_history = state->history;
            if (parked_latest_) {
                parked_latest_->run_history = state->history;
            }
        });
}

void StudioDebuggerPanel::ShowRuntimeProfile() {
    active_section_ = StudioDebuggerSection::Runtime;
    active_lens_ = StudioDebuggerLens::Runtime;
    next_training_trace_refresh_ = {};
    Show();
}

void StudioDebuggerPanel::SelectGraphNode(int node_id) {
    canvas_node_title_.clear();
    selected_graph_node_ = node_id;
    selected_trace_index_ = -1;
    if (node_id < 0) return;
    int best_rank = -1;
    for (int i = 0; i < static_cast<int>(session_.traces.size()); ++i) {
        const auto& trace = session_.traces[i];
        if (trace.node_id != node_id) continue;
        const int rank = TraceStatusSeverity(trace.status);
        if (rank > best_rank || (rank == best_rank && trace.phase == "Forward")) {
            best_rank = rank;
            selected_trace_index_ = i;
        }
    }
}

void StudioDebuggerPanel::FollowCanvasNode(int node_id, const std::string& name, uint64_t graph_hash) {
    // A saved run or a manual timeline selection owns its own selection.
    if (!FollowingCanvas()) return;
    if (node_id < 0) {
        SelectGraphNode(-1);
        if (active_section_ == StudioDebuggerSection::Replay) {
            replay_.playing = false;
            replay_.missing = true;
        }
        inspector_pending_ = false;
        return;
    }
    const int matching = has_session_ && session_.graph_hash == graph_hash && CanFocusRecorded(node_id) ? node_id : -1;
    const auto title = name + " #" + std::to_string(node_id);
    if (selected_graph_node_ == matching && title == canvas_node_title_) return;
    SelectGraphNode(matching);
    if (active_section_ == StudioDebuggerSection::Replay) {
        replay_.playing = false;
        if (matching < 0) replay_.missing = true;
        else MatchTraceLayer();
    }
    canvas_node_title_ = title;
}

void StudioDebuggerPanel::InspectCanvasNode(int node_id, const std::string& name, uint64_t graph_hash) {
    RebuildViewModelIfNeeded();
    // Explicit canvas navigation leaves the historical training selection.
    ResetReplay();
    shown_training_run_.clear();
    section_view_[0] = 0;
    // Integer IDs can be reused by another graph. A panel shortcut never runs preflight.
    SelectGraphNode(has_session_ && session_.graph_hash == graph_hash && CanFocusRecorded(node_id) ? node_id : -1);
    canvas_node_title_ = name + " #" + std::to_string(node_id);
    active_section_ = StudioDebuggerSection::Overview;
    active_lens_ = StudioDebuggerLens::Overview;
    show_inspector_ = true;
    if (selected_graph_node_ >= 0) {
        RefreshLayerCaptureSource();
        MatchTraceLayer();
        if (layer_capture_ && !replay_.missing) SelectSection(StudioDebuggerSection::Replay);
    }
    inspector_pending_ = true;
    Show();
}

void StudioDebuggerPanel::ShowNodeExplanation(int node_id) {
    canvas_node_title_.clear();
    inspector_pending_ = false;
    active_section_ = StudioDebuggerSection::Overview;
    active_lens_ = StudioDebuggerLens::Overview;
    selected_trace_index_ = -1;
    for (int index = 0; index < static_cast<int>(session_.traces.size());
         ++index) {
        const auto& trace = session_.traces[index];
        if (trace.node_id == node_id && trace.phase == "NodeExplanation") {
            selected_trace_index_ = index;
            break;
        }
    }
    Show();
}

void StudioDebuggerPanel::Clear() {
    if (run_in_progress_) {
        return;
    }
    ResetReplay();
    shown_training_run_.clear();
    layer_capture_.reset();
    ++layer_capture_id_;
    training_trace_revision_ = 0;
    session_ = StudioDebuggerSnapshot{};
    run_view_.reset();
    parked_latest_.reset();
    has_session_ = false;
    current_run_id_.clear();
    pending_load_state_.reset();
    selection_error_.clear();
    history_loaded_ = false;
    SelectGraphNode(-1);
    run_comparison_trace_.reset();
    run_comparison_baseline_id_.clear();
    run_comparison_current_id_.clear();
    next_training_trace_refresh_ = {};
}

std::string StudioDebuggerPanel::GetSelectedTraceIdForAssistant() const {
    if (!has_session_ ||
        selected_trace_index_ < 0 ||
        selected_trace_index_ >= static_cast<int>(session_.traces.size())) {
        return "";
    }
    return session_.run_id + ":" + std::to_string(selected_trace_index_);
}

std::string StudioDebuggerPanel::BuildAssistantDebuggerContextJson() const {
    nlohmann::json context;
    context["schema"] = "cyxwiz.assistant.debugger_context.v1";
    context["has_session"] = has_session_;
    context["run_id"] = session_.run_id;
    context["graph_hash"] = session_.graph_hash;
    context["node_count"] = session_.node_count;
    context["link_count"] = session_.link_count;
    context["trace_count"] = session_.traces.size();
    context["issue_count"] = session_.issues.size();
    context["recommendation_count"] = session_.recommendations.size();
    context["failure_summary"] = session_.failure_summary;
    context["selected_trace_index"] = selected_trace_index_;
    context["active_lens"] = ActiveLensName();

    if (has_session_ &&
        selected_trace_index_ >= 0 &&
        selected_trace_index_ < static_cast<int>(session_.traces.size())) {
        const auto& trace = session_.traces[selected_trace_index_];
        nlohmann::json selected;
        selected["trace_id"] = GetSelectedTraceIdForAssistant();
        selected["run_id"] = trace.run_id;
        selected["node_id"] = trace.node_id;
        selected["node_name"] = trace.node_name;
        selected["node_type"] = trace.node_type;
        selected["phase"] = trace.phase;
        selected["role"] = DebugTraceRoleName(trace.role);
        selected["input_shape"] = trace.input_shape;
        selected["output_shape"] = trace.output_shape;
        selected["dtype"] = trace.dtype;
        selected["duration_ms"] = trace.duration_ms;
        selected["status"] = trace.status;
        selected["issue_count"] = trace.issues.size();
        if (!trace.issues.empty()) {
            nlohmann::json issues = nlohmann::json::array();
            for (size_t i = 0; i < std::min<size_t>(trace.issues.size(), 5); ++i) {
                const auto& issue = trace.issues[i];
                issues.push_back({
                    {"node_id", issue.node_id},
                    {"node_name", issue.node_name},
                    {"message", issue.message},
                    {"error_code", issue.error_code}
                });
            }
            selected["issues"] = issues;
        }
        context["selected_trace"] = selected;
    }

    return context.dump();
}

std::string StudioDebuggerPanel::BuildAssistantTrainingContextJson() const {
    std::optional<TrainingTraceSummary> latest;
    if (!session_.training_trace.available) latest = TrainingTraceCollector::LatestTrace();
    const auto& trace = latest && latest->available ? *latest : session_.training_trace;

    nlohmann::json context;
    context["schema"] = "cyxwiz.assistant.training_context.v1";
    context["available"] = trace.available;
    context["run_id"] = trace.run_id;
    context["status"] = trace.status;
    context["latest_stage"] = trace.latest_stage;
    context["latest_timestamp"] = trace.latest_timestamp;
    context["latest_epoch"] = trace.latest_epoch;
    context["latest_batch"] = trace.latest_batch;
    context["latest_total_batches"] = trace.latest_total_batches;
    context["latest_loss"] = trace.latest_loss;
    context["latest_accuracy"] = trace.latest_accuracy;
    context["recent_event_count"] = trace.recent_events.size();
    context["materialization_event_count"] = trace.materialization_events.size();
    context["warnings"] = trace.warnings;

    const TrainingTraceEvent* terminal = nullptr;
    for (auto it = trace.recent_events.rbegin(); it != trace.recent_events.rend(); ++it) {
        if (!it->terminal_reason.empty()) {
            terminal = &(*it);
            break;
        }
    }
    if (terminal) {
        context["terminal_event"] = {
            {"timestamp", terminal->timestamp},
            {"run_id", terminal->run_id},
            {"stage", terminal->stage},
            {"status", terminal->status},
            {"terminal_reason", terminal->terminal_reason},
            {"message", terminal->message},
            {"epoch", terminal->epoch},
            {"loss", terminal->loss},
            {"accuracy", terminal->accuracy}
        };
    }
    if (const auto last_run = CrashRunRecorder::LoadLastRun();
        last_run &&
        (trace.run_id.empty() || last_run->run_id == trace.run_id)) {
        context["run_history"] = {
            {"active_epoch", last_run->epoch},
            {"last_executed_epoch", last_run->last_executed_epoch},
            {"configured_epochs", last_run->epochs},
            {"terminal_reason", last_run->terminal_reason},
            {"checkpoint_used", last_run->checkpoint_used},
            {"restored_checkpoint_epoch",
             last_run->restored_checkpoint_epoch},
            {"restored_checkpoint_step",
             last_run->restored_checkpoint_step},
            {"active_model_provenance",
             last_run->active_model_provenance}
        };
    }

    return context.dump();
}

std::string StudioDebuggerPanel::FormatShape(const std::vector<size_t>& shape) {
    if (shape.empty()) return "[]";
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

const char* StudioDebuggerPanel::ActiveLensName() const {
    switch (active_lens_) {
        case StudioDebuggerLens::Overview: return "Overview";
        case StudioDebuggerLens::Preprocessing: return "Preprocessing";
        case StudioDebuggerLens::Shapes: return "Shapes";
        case StudioDebuggerLens::Values: return "Numerics";
        case StudioDebuggerLens::Gradients: return "Gradients";
        case StudioDebuggerLens::Runtime: return "Runtime";
        case StudioDebuggerLens::StudioEvents: return "Studio Events";
    }
    return "Overview";
}

bool StudioDebuggerPanel::TraceMatchesActiveLens(const DebugTraceRecord& trace) const {
    switch (active_lens_) {
        case StudioDebuggerLens::Overview:
            return true;
        case StudioDebuggerLens::Preprocessing:
            return IsPreprocessingTrace(trace);
        case StudioDebuggerLens::Shapes:
            return IsShapeTrace(trace);
        case StudioDebuggerLens::Values:
            return IsValueTrace(trace);
        case StudioDebuggerLens::Gradients:
            return IsGradientTrace(trace);
        case StudioDebuggerLens::Runtime:
            return IsRuntimeTrace(trace);
        case StudioDebuggerLens::StudioEvents:
            return trace.role == DebugTraceRole::StudioEvent;
    }
    return true;
}

bool StudioDebuggerPanel::TraceMatchesWorkflowFilter(
    const DebugTraceRecord& trace) const {
    if (!TraceMatchesActiveLens(trace)) {
        return false;
    }

    if (trace_attention_only_ && !IsAttentionTrace(trace)) {
        return false;
    }

    const std::string query = trace_search_;
    if (query.empty()) {
        return true;
    }

    std::string haystack;
    haystack.reserve(256);
    haystack += trace.phase;
    haystack += ' ';
    haystack += DebugTraceRoleName(trace.role);
    haystack += ' ';
    haystack += trace.node_name;
    haystack += ' ';
    haystack += trace.node_type;
    haystack += ' ';
    haystack += trace.status;
    haystack += ' ';
    haystack += TraceOutcomeLabel(trace);
    haystack += ' ';
    haystack += TraceSourceLabel(trace);
    haystack += ' ';
    haystack += trace.dtype;
    if (!trace.payload.empty()) {
        haystack += ' ';
        haystack += trace.payload.dump();
    }

    return ContainsIgnoreCase(haystack, query);
}

void StudioDebuggerPanel::RenderTraceFilters() {
    if (session_.traces.empty()) {
        return;
    }

    int lens_count = 0;
    int filtered_count = 0;
    int attention_count = 0;
    for (const auto& trace : session_.traces) {
        if (TraceMatchesActiveLens(trace)) {
            ++lens_count;
        }
        if (IsAttentionTrace(trace)) {
            ++attention_count;
        }
        if (TraceMatchesWorkflowFilter(trace)) {
            ++filtered_count;
        }
    }

    ImGui::SetNextItemWidth(260.0f);
    ImGui::InputTextWithHint("##StudioDebuggerTraceSearch", ICON_FA_MAGNIFYING_GLASS " Search traces",
                             trace_search_, sizeof(trace_search_));
    ImGui::SameLine();
    ImGui::Checkbox("Attention only", &trace_attention_only_);
    ImGui::SameLine();
    if (ui::LinkButton("Clear filters")) {
        trace_search_[0] = '\0';
        trace_attention_only_ = false;
    }
    ImGui::SameLine();
    ImGui::TextColored(DebuggerFaint(), "%d / %d visible · %d attention",
                        filtered_count,
                        lens_count,
                        attention_count);
}

void StudioDebuggerPanel::RenderTraceSettings() {
    if (!trace_settings_initialized_) {
        const auto settings = TrainingTraceCollector::Instance().GetSettings();
        trace_persist_enabled_ = settings.persist_enabled;
        trace_persist_every_n_events_ = settings.persist_every_n_events;
        trace_max_recent_events_ = static_cast<int>(settings.max_recent_events);
        trace_settings_initialized_ = true;
    }

    ImGui::TextDisabled("TRACE CAPTURE");
    bool changed = false;
    changed |= ImGui::Checkbox("Persist training trace to disk", &trace_persist_enabled_);
    changed |= ui::NumberField("##trace_write_every", &trace_persist_every_n_events_, 1, 1000000, 0, 110.0f,
                               "Trace events between routine writes of the trace file, made beside training");
    ImGui::SameLine();
    ImGui::TextUnformatted("Write every N events");
    changed |= ui::NumberField("##trace_keep_recent", &trace_max_recent_events_, 20, 5000, 0, 110.0f,
                               "Recent trace events kept in memory and in the trace file");
    ImGui::SameLine();
    ImGui::TextUnformatted("Keep recent events");

    if (trace_persist_every_n_events_ < 1) {
        trace_persist_every_n_events_ = 1;
        changed = true;
    }
    if (trace_max_recent_events_ < 20) {
        trace_max_recent_events_ = 20;
        changed = true;
    }
    if (trace_max_recent_events_ > 5000) {
        trace_max_recent_events_ = 5000;
        changed = true;
    }

    if (changed) {
        TrainingTraceSettings settings;
        settings.persist_enabled = trace_persist_enabled_;
        settings.persist_every_n_events = trace_persist_every_n_events_;
        settings.max_recent_events = static_cast<size_t>(trace_max_recent_events_);
        TrainingTraceCollector::Instance().Configure(settings);
    }

    ImGui::TextDisabled("Lower N gives better crash evidence; higher N reduces disk writes.");
}

const StudioDebuggerSnapshot* StudioDebuggerPanel::LatestRun() const {
    if (current_run_id_.empty()) {
        return nullptr;
    }
    if (session_.run_id == current_run_id_) {
        return &session_;
    }
    return parked_latest_ ? &*parked_latest_ : nullptr;
}

void StudioDebuggerPanel::LoadStoredRun(const std::string& run_id) {
    if (load_in_progress_ || run_in_progress_) {
        return;
    }
    ResetReplay();
    shown_training_run_.clear();
    selection_error_.clear();
    SelectGraphNode(-1);
    if (run_id == current_run_id_ && parked_latest_) {
        auto history = std::move(session_.run_history);
        session_ = std::move(*parked_latest_);
        RestoreRunView();
        parked_latest_.reset();
        if (!history.empty()) {
            session_.run_history = std::move(history);
        }
        selected_trace_index_ = -1;
        return;
    }
    load_in_progress_ = true;
    auto state = std::make_shared<AsyncLoadState>();
    pending_load_state_ = state;
    AsyncTaskManager::Instance().RunAsync(
        "Studio Debugger: load saved run",
        [state, run_id](LambdaTask&) {
            auto record = DebugRunStore::Load(run_id);
            std::lock_guard<std::mutex> lock(state->mutex);
            if (!record) {
                return;
            }
            StudioDebuggerSnapshot loaded;
            loaded.run_id = record->summary.run_id;
            loaded.graph_hash = record->summary.graph_hash;
            if (loaded.run_id == run_id) loaded.preparation = debug_prep::Load(run_id, loaded.graph_hash);
            loaded.studio_graph = record->summary.studio_graph;
            loaded.success = record->summary.success;
            loaded.failure_summary = record->summary.success ? "" : record->summary.summary;
            loaded.sample_summary = "Saved Studio Debugger run";
            loaded.issues = std::move(record->issues);
            loaded.traces = std::move(record->traces);
            loaded.studio_events = std::move(record->studio_events);
            loaded.recommendations = std::move(record->recommendations);
            loaded.execution = record->summary.execution;
            if (!ApplyStudioDebuggerRunSummaryTrace(loaded)) {
                // Saved before run summaries existed: keep the stored verdict.
                loaded.outcome = loaded.success ? StudioDebuggerOutcome::Passed
                                                : StudioDebuggerOutcome::Failed;
            }
            if (loaded.smoke_result.batches_seen > 0 && loaded.run_id == run_id)
                loaded.smoke_result.LoadGallery(run_id);
            state->result = std::move(loaded);
        },
        nullptr,
        [this, state, scope = RunScope()](bool ok, const std::string&) {
            load_in_progress_ = false;
            if (scope != RunScope() || state != pending_load_state_) return;
            pending_load_state_.reset();
            std::lock_guard<std::mutex> lock(state->mutex);
            if (!ok || !state->result) {
                selection_error_ = run_status_message_ = "That saved run could not be loaded.";
                return;
            }
            if (!current_run_id_.empty() && session_.run_id == current_run_id_) {
                parked_latest_ = std::move(session_);
            }
            session_ = std::move(*state->result);
            RestoreRunView();
            history_loaded_ = false;
            RequestRunHistoryRefresh();
            has_session_ = true;
            selected_trace_index_ = -1;
            run_comparison_trace_.reset();
            run_comparison_baseline_id_.clear();
            run_comparison_current_id_.clear();
        });
}

void StudioDebuggerPanel::RenderRunComparison() {
    if (load_in_progress_ || (!shown_training_run_.empty() && !shown_training_read_)) {
        ImGui::TextWrapped("Opening recording...");
        return;
    }
    if (RecordingBusy() || (shown_training_run_.empty() && !has_session_)) {
        RenderCompareStart();
        return;
    }
    if (ui::SecondaryButton("Change run", !history_refresh_in_progress_, "Reading saved runs")) BrowseRuns();
    SameLineIfFits(170.f);
    ImGui::TextWrapped("%s", studio_compare::Origin(Recording().project,
        StudioProjectKey(ProjectManager::Instance().GetProjectRoot())).c_str());
    if (!shown_training_run_.empty()) {
        RenderSnapshotTable();
        return;
    }
    const StudioDebuggerSnapshot* latest = LatestRun();
    ImGui::BeginChild("StudioDebuggerRunComparison", ImVec2(0, 0), false);
    CardHeading("Local Debug");
    ImGui::TextWrapped("%s", session_.run_id.c_str());
    if (!latest) {
        ImGui::TextWrapped("No current Local Debug session. Run Local Debug to establish a comparison baseline.");
        ImGui::TextWrapped("%zu saved traces    %zu recorded issues", session_.traces.size(), session_.issues.size());
        ImGui::EndChild();
        return;
    }

    const StudioDebuggerSnapshot& current_session = *latest;
    if (session_.run_id == current_session.run_id) {
        ImGui::TextWrapped("Viewing the current run. Select an older run to compare.");
        ImGui::EndChild();
        return;
    }

    CardHeading("Saved run to current session");
    ImGui::TextWrapped("Current    %s", current_session.run_id.c_str());
    ImGui::Spacing();

    const int selected_errors = CountTraceStatus(session_, "failed") +
        CountTraceStatus(session_, "nan");
    const int current_errors = CountTraceStatus(current_session, "failed") +
        CountTraceStatus(current_session, "nan");
    const int selected_shape = CountTraceStatus(session_, "shape_mismatch");
    const int current_shape = CountTraceStatus(current_session, "shape_mismatch");
    const int selected_warnings = CountTraceStatus(session_, "warning") +
        static_cast<int>(session_.issues.size());
    const int current_warnings = CountTraceStatus(current_session, "warning") +
        static_cast<int>(current_session.issues.size());
    const int selected_critical = CountRecommendationSeverity(
        session_, DebugRecommendationSeverity::Critical);
    const int current_critical = CountRecommendationSeverity(
        current_session, DebugRecommendationSeverity::Critical);

    if (ImGui::BeginTable("##sessionCounts", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg,
                          ImVec2(std::min(660.f, ImGui::GetContentRegionAvail().x), 0.f))) {
        ImGui::TableSetupColumn("Measure", ImGuiTableColumnFlags_WidthStretch, 2.3f);
        ImGui::TableSetupColumn("Saved", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableSetupColumn("Current", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableSetupColumn("Change", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableHeadersRow();
        auto delta = [](const char* label, int saved, int current, bool errors = true) {
            const int change = current - saved;
            const auto color = !errors || !change ? DebuggerText() : change > 0 ? DebuggerWarning() : DebuggerSuccess();
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", label);
            ImGui::TableNextColumn();
            ImGui::Text("%d", saved);
            ImGui::TableNextColumn();
            ImGui::Text("%d", current);
            ImGui::TableNextColumn();
            ImGui::TextColored(color, "%+d", change);
        };
        delta("Total traces", static_cast<int>(session_.traces.size()), static_cast<int>(current_session.traces.size()), false);
        delta("Recorded issues", static_cast<int>(session_.issues.size()), static_cast<int>(current_session.issues.size()));
        delta("Error traces", selected_errors, current_errors);
        delta("Shape mismatches", selected_shape, current_shape);
        delta("Warnings and issues", selected_warnings, current_warnings);
        delta("Critical recommendations", selected_critical, current_critical);
        ImGui::EndTable();
    }

    const bool comparison_pair_changed =
        run_comparison_baseline_id_ != session_.run_id ||
        run_comparison_current_id_ != current_run_id_;
    if (comparison_pair_changed) {
        run_comparison_trace_.reset();
        run_comparison_baseline_id_ = session_.run_id;
        run_comparison_current_id_ = current_run_id_;
        comparison_loading_ = true;
        auto result = std::make_shared<std::optional<DebugTraceRecord>>();
        auto guard = std::make_shared<std::mutex>();
        const std::string baseline_id = session_.run_id;
        const std::string current_id = current_run_id_;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: compare runs",
            [result, guard, baseline_id, current_id](LambdaTask&) {
                const auto baseline = DebugRunStore::Load(baseline_id);
                const auto current = DebugRunStore::Load(current_id);
                if (baseline && current) {
                    std::lock_guard<std::mutex> lock(*guard);
                    *result = DebugTrainingGraphDiff{}.BuildTrace(*baseline, *current);
                }
            },
            nullptr,
            [this, result, guard, baseline_id, current_id](bool, const std::string&) {
                if (baseline_id != run_comparison_baseline_id_ ||
                    current_id != run_comparison_current_id_) {
                    return;  // the user picked another pair meanwhile
                }
                comparison_loading_ = false;
                std::lock_guard<std::mutex> lock(*guard);
                run_comparison_trace_ = *result;
            });
    }

    ImGui::Separator();
    ImGui::Text("Training graph/config diff");
    if (comparison_loading_) {
        ImGui::TextColored(DebuggerMuted(), "Loading the saved runs...");
        ImGui::EndChild();
        return;
    }
    if (!run_comparison_trace_) {
        ImGui::TextWrapped("Persisted evidence for one or both runs is unavailable.");
        ImGui::EndChild();
        return;
    }

    const auto& diff = run_comparison_trace_->payload;
    const std::string outcome = JsonString(
        diff, "comparison_outcome", "unobserved");
    ImVec4 outcome_color = DebuggerMuted();
    if (outcome == "unchanged") {
        outcome_color = DebuggerSuccess();
    } else if (outcome == "changed") {
        outcome_color = DebuggerWarning();
    }
    ImGui::TextColored(outcome_color, "Outcome: %s", outcome.c_str());

    if (!JsonBool(diff, "graph_comparison_available", false)) {
        ImGui::TextDisabled("Graph snapshots are unavailable for this pair.");
    } else {
        ImGui::Text("Nodes: +%.0f  -%.0f  changed %.0f",
                    JsonNumber(diff, "added_node_count"),
                    JsonNumber(diff, "removed_node_count"),
                    JsonNumber(diff, "changed_node_count"));
        ImGui::Text("Links: +%.0f  -%.0f  (link IDs ignored)",
                    JsonNumber(diff, "added_link_count"),
                    JsonNumber(diff, "removed_link_count"));
        if (JsonBool(diff, "structural_details_truncated", false)) {
            ImGui::TextDisabled("Structural detail is bounded to %.0f items.",
                JsonNumber(diff, "structural_detail_limit"));
        }
    }

    if (JsonBool(diff, "dataset_comparison_available", false)) {
        const char* marker = JsonBool(diff, "dataset_changed", false)
            ? "changed" : "unchanged";
        ImGui::Text("Dataset: %s", marker);
        if (JsonBool(diff, "dataset_changed", false)) {
            ImGui::TextWrapped("  baseline: %s",
                JsonString(diff, "baseline_dataset_reference", "(none)").c_str());
            ImGui::TextWrapped("  current:  %s",
                JsonString(diff, "current_dataset_reference", "(none)").c_str());
        }
    } else {
        ImGui::TextDisabled("Dataset replay evidence is unavailable.");
    }

    if (JsonBool(diff, "compiled_config_comparison_available", false)) {
        ImGui::Text("Compiled config changes: %.0f",
                    JsonNumber(diff, "compiled_config_change_count"));
    } else {
        ImGui::TextDisabled("Compiled config: unobserved");
    }
    SameLineIfFits(260.f);
    if (JsonBool(diff, "backend_comparison_available", false)) {
        ImGui::Text("Backend/placement changes: %.0f",
                    JsonNumber(diff, "backend_change_count"));
    } else {
        ImGui::TextDisabled("Backend/placement: unobserved");
    }

    const auto render_field_changes = [&diff](const char* label,
                                               const char* tree_id,
                                               const char* payload_key) {
        if (!JsonHas(diff, payload_key) ||
            !diff.at(payload_key).is_array() ||
            diff.at(payload_key).empty()) {
            return;
        }
        const std::string tree_label = std::string(label) + "##" + tree_id;
        if (!ImGui::TreeNode(tree_label.c_str())) {
            return;
        }
        for (const auto& change : diff.at(payload_key)) {
            const std::string field = JsonString(change, "field", "(unknown)");
            const std::string baseline_value = JsonString(
                change, "baseline", "null");
            const std::string current_value = JsonString(
                change, "current", "null");
            ImGui::TextWrapped("%s: %s -> %s",
                field.c_str(), baseline_value.c_str(), current_value.c_str());
        }
        ImGui::TreePop();
    };
    render_field_changes("Compiled config details",
                         "TrainingGraphDiffConfig",
                         "compiled_config_changes");
    render_field_changes("Backend/placement details",
                         "TrainingGraphDiffBackend",
                         "backend_changes");

    if (JsonHas(diff, "changed_nodes") &&
        diff.at("changed_nodes").is_array() &&
        !diff.at("changed_nodes").empty() &&
        ImGui::TreeNode("Changed node details##TrainingGraphDiffNodes")) {
        for (const auto& node : diff.at("changed_nodes")) {
            const std::string parameter_keys = JsonArrayPreview(
                node, "changed_parameter_keys");
            ImGui::TextWrapped("Node %.0f (%s): parameter keys [%s]%s",
                JsonNumber(node, "node_id", -1.0),
                JsonString(node, "current_name", "unnamed").c_str(),
                parameter_keys.c_str(),
                JsonBool(node, "parameter_keys_truncated", false)
                    ? " (truncated)" : "");
        }
        ImGui::TreePop();
    }
    ImGui::TextDisabled(
        "Comparison omits raw graph content and parameter values.");

    ImGui::EndChild();
}

void StudioDebuggerPanel::RefreshLiveTrainingTrace() {
    const auto now = std::chrono::steady_clock::now();
    if (now < next_training_trace_refresh_) {
        return;
    }
    next_training_trace_refresh_ = now + std::chrono::milliseconds(250);
    const bool training_active = TrainingManager::Instance().IsTrainingActive() || TrainingActivity::RLActive();
    if (training_active != trace_was_active_) {
        if (!training_active) history_loaded_ = false;
        training_trace_revision_ = 0;
        trace_was_active_ = training_active;
    }
    const auto awaiting_terminal = [this](const StudioDebuggerSnapshot& snapshot) {
        return (snapshot.run_id.empty() || snapshot.run_id == current_run_id_) &&
            IsTrainingTraceLive(snapshot.training_trace, true);
    };
    // The manager may clear active before we observe the terminal trace.
    // Stop copying collector history once current evidence is terminal.
    if (!training_active && !awaiting_terminal(session_) &&
        !(parked_latest_ && awaiting_terminal(*parked_latest_))) {
        return;
    }
    // When viewing history the current session lives in parked_latest_.
    // Do not duplicate the trace or replace a saved session's evidence.
    auto& current = parked_latest_ ? *parked_latest_ : session_;
    if (!current.run_id.empty() && current.run_id != current_run_id_) return;
    if (auto trace = TrainingTraceCollector::Instance().SnapshotIfChanged(training_trace_revision_)) {
        UpdateStudioDebuggerTrainingTrace(current, current_run_id_, std::move(*trace), training_active);
    }
}

namespace {
void DrawTrainingProgress(const TrainingTraceSummary& trace) {
    ImGui::TextWrapped("Epoch %d    %s    %s", trace.latest_epoch,
                       DebuggerBatchLabel(trace).c_str(), trace.latest_stage.c_str());
    if (trace.latest_loss != 0 || trace.latest_accuracy != 0 ||
        (!trace.recent_events.empty() && !trace.recent_events.back().metric_scope.empty()))
        ImGui::Text("Loss %.4f  Accuracy %.2f%%", trace.latest_loss, trace.latest_accuracy * 100.0f);
    else
        ImGui::TextDisabled("No nonzero metrics on this event.");
}

void DrawEventPosition(const TrainingTraceEvent& event) {
    if (event.batch > 0 && event.total_batches >= event.batch)
        ImGui::Text("Epoch %d  Batch %d/%d", event.epoch, event.batch, event.total_batches);
    else if (event.epoch > 0)
        ImGui::Text("Epoch %d  |  No batch on this event", event.epoch);
}
} // namespace

void StudioDebuggerPanel::RenderLiveTrainingStatus() {
    RefreshLiveTrainingTrace();
    const auto& trace = session_.training_trace;
    if (!trace.available) {
        return;
    }

    ImGui::Separator();
    if (session_.training_trace_historical) {
        ImGui::TextColored(DebuggerMuted(), "Historical training evidence");
        ImGui::SameLine();
        ImGui::TextColored(DebuggerFaint(), "(an earlier run, not part of this debugger run)");
    } else {
        ImGui::TextColored(DebuggerInfo(), "Live training");
    }
    ImGui::Text("Run: %s", trace.run_id.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("Status: %s", trace.status.c_str());
    DrawTrainingProgress(trace);
    if (!trace.warnings.empty()) {
        ImGui::TextColored(DebuggerWarning(),
                           "Latest %s warning: %s",
                           ClassifyTrainingWarning(trace.warnings.back()),
                           trace.warnings.back().c_str());
    }
}

void StudioDebuggerPanel::RenderOverview() {
    if (!RenderRunSummary()) {
        RenderLiveTrainingStatus();
        return;
    }
    if (ImGui::CollapsingHeader("Graph trace")) {
        ImGui::TextWrapped("Select a node to inspect its recorded activity.");
        const float graph_height = std::clamp(view_graph_layout_.height + 36.0f, 120.0f, 420.0f);
        RenderGraphTraceView(graph_height);
    }
    ImGui::Spacing();
    RenderLiveTrainingStatus();

    if (!session_.preflight.summary.empty()) {
        ImGui::Spacing();
        if (ImGui::CollapsingHeader("Preflight details")) {
            ImGui::TextWrapped("%s", session_.preflight.summary.c_str());
        }
    }

    if (!session_.graph_summary.empty()) {
        ImGui::Spacing();
        if (ImGui::CollapsingHeader("Compile details")) {
            ImGui::TextWrapped("%s", session_.graph_summary.c_str());
        }
    }
}

void StudioDebuggerPanel::RebuildViewModelIfNeeded() {
    const std::string key = session_.run_id + "|" + std::to_string(session_.traces.size()) + "|" +
        std::to_string(session_.issues.size()) + "|" +
        std::to_string(session_.recommendations.size()) + "|" + (has_session_ ? "1" : "0");
    if (key == view_key_) {
        return;
    }
    view_key_ = key;
    view_node_status_ = AggregateDebuggerNodeStatus(session_);
    view_graph_layout_ = {};
    view_graph_links_.clear();
    view_section_tone_.clear();
    selected_graph_node_ = -1;
    canvas_node_title_.clear();
    inspector_pending_ = false;

    const DebugTraceRecord* snapshot = nullptr;
    for (const auto& trace : session_.traces) {
        if (trace.phase == "GraphSnapshot") {
            snapshot = &trace;
            break;
        }
    }
    if (snapshot && snapshot->payload.contains("nodes") && snapshot->payload["nodes"].is_array()) {
        std::vector<DebuggerGraphNodeInput> nodes;
        for (const auto& item : snapshot->payload["nodes"]) {
            DebuggerGraphNodeInput node;
            node.id = item.value("id", -1);
            node.name = item.value("name", std::string{});
            if (node.name.empty()) {
                node.name = item.value("type", std::string{});
            }
            if (node.name.empty()) {
                node.name = "Node " + std::to_string(node.id);
            }
            if (item.contains("x") && item.contains("y")) {
                node.has_position = true;
                node.x = item.value("x", 0.0f);
                node.y = item.value("y", 0.0f);
            }
            nodes.push_back(std::move(node));
        }
        if (snapshot->payload.contains("links") && snapshot->payload["links"].is_array()) {
            for (const auto& link : snapshot->payload["links"]) {
                view_graph_links_.push_back({link.value("from_node", -1), link.value("to_node", -1)});
            }
        }
        view_graph_layout_ = LayoutDebuggerGraph(nodes, view_graph_links_, 150.0f, 44.0f, 46.0f, 18.0f);
    }

    // Attention markers on the section rail.
    const auto section_of = [](DebugTraceRole role) -> std::optional<StudioDebuggerSection> {
        switch (role) {
            case DebugTraceRole::RawInput:
            case DebugTraceRole::PreprocessingOutput:
            case DebugTraceRole::FeatureTensor:
                return StudioDebuggerSection::Data;
            case DebugTraceRole::ModelInput:
            case DebugTraceRole::Activation:
            case DebugTraceRole::Prediction:
                return StudioDebuggerSection::Model;
            case DebugTraceRole::Parameter:
            case DebugTraceRole::Gradient:
            case DebugTraceRole::Target:
            case DebugTraceRole::Loss:
            case DebugTraceRole::OptimizerStep:
                return StudioDebuggerSection::Training;
            case DebugTraceRole::Warning:
            case DebugTraceRole::Error:
                return StudioDebuggerSection::Diagnostics;
            default:
                return std::nullopt;
        }
    };
    for (const auto& trace : session_.traces) {
        const auto section = section_of(trace.role);
        const DebuggerTone tone = TraceStatusTone(trace.status);
        if (!section || (tone != DebuggerTone::Warning && tone != DebuggerTone::Danger)) {
            continue;
        }
        auto& current = view_section_tone_[*section];
        if (current != DebuggerTone::Danger) {
            current = tone;
        }
    }
}

void StudioDebuggerPanel::RenderGraphTraceView(float height) {
    const auto& layout = view_graph_layout_;
    if (layout.nodes.empty()) {
        ImGui::TextColored(DebuggerMuted(), "No frozen graph snapshot available for this run.");
        ImGui::TextColored(DebuggerFaint(), "Run Studio Debugger again to capture a graph trace.");
        return;
    }

    ImGui::PushStyleColor(ImGuiCol_ChildBg, DebuggerPanelBg());
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::BeginChild("StudioDebuggerGraphTrace", ImVec2(0.0f, height), ImGuiChildFlags_None,
                      ImGuiWindowFlags_HorizontalScrollbar);
    constexpr float kNodeW = 150.0f;
    constexpr float kNodeH = 44.0f;
    constexpr float kPad = 16.0f;
    const ImVec2 origin(ImGui::GetCursorScreenPos().x + kPad, ImGui::GetCursorScreenPos().y + kPad);
    ImDrawList* draw = ImGui::GetWindowDrawList();

    std::map<int, ImVec2> positions;
    for (const auto& box : layout.nodes) {
        positions[box.id] = ImVec2(origin.x + box.x, origin.y + box.y);
    }
    const ImU32 edge = DebuggerU32(DebuggerMuted(), 0.55f);
    for (const auto& link : view_graph_links_) {
        const auto from = positions.find(link.from_node);
        const auto to = positions.find(link.to_node);
        if (from == positions.end() || to == positions.end()) {
            continue;
        }
        const ImVec2 p1(from->second.x + kNodeW, from->second.y + kNodeH * 0.5f);
        const ImVec2 p2(to->second.x, to->second.y + kNodeH * 0.5f);
        const float bend = std::max(24.0f, std::abs(p2.x - p1.x) * 0.45f);
        draw->AddBezierCubic(p1, ImVec2(p1.x + bend, p1.y), ImVec2(p2.x - bend, p2.y), p2, edge, 1.6f);
        draw->AddTriangleFilled(p2, ImVec2(p2.x - 6.0f, p2.y - 3.5f), ImVec2(p2.x - 6.0f, p2.y + 3.5f),
                                edge);
    }

    for (const auto& box : layout.nodes) {
        const ImVec2 min = positions[box.id];
        const ImVec2 max(min.x + kNodeW, min.y + kNodeH);
        const auto status_it = view_node_status_.find(box.id);
        const DebuggerNodeStatus status = status_it == view_node_status_.end()
            ? DebuggerNodeStatus{} : status_it->second;
        const std::string status_text = status.worst_status.empty()
            ? std::string("no traces") : TraceStatusLabel(status.worst_status);
        const ImVec4 tone = status.worst_status.empty() ? DebuggerFaint()
                                                        : DebuggerTraceStatusColor(status.worst_status);
        const bool selected = box.id == selected_graph_node_;
        draw->AddRectFilled(min, max, DebuggerU32(DebuggerInputBg()), 6.0f);
        draw->AddRectFilled(min, max, DebuggerU32(tone, 0.10f), 6.0f);
        draw->AddRect(min, max, selected ? DebuggerU32(DebuggerAccentText()) : DebuggerU32(tone, 0.75f),
                      6.0f, 0, selected ? 2.4f : 1.3f);
        ImGui::PushClipRect(min, max, true);
        draw->AddText(ImVec2(min.x + 9.0f, min.y + 6.0f), DebuggerU32(DebuggerBright()), box.name.c_str());
        const std::string sub = status_text + (status.trace_count > 0
            ? " · " + std::to_string(status.trace_count) + (status.trace_count == 1 ? " trace" : " traces")
            : std::string{});
        draw->AddText(ImVec2(min.x + 9.0f, min.y + 24.0f), DebuggerU32(tone), sub.c_str());
        ImGui::PopClipRect();

        ImGui::SetCursorScreenPos(min);
        ImGui::PushID(box.id);
        if (ImGui::InvisibleButton("graph_node", ImVec2(kNodeW, kNodeH))) {
            SelectGraphNode(box.id);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(box.name.c_str());
            ImGui::TextColored(DebuggerMuted(), "node %d · %s", box.id, status_text.c_str());
            ImGui::Text("%zu traces · %zu issues · %zu fixes", status.trace_count, status.issue_count,
                        status.recommendation_count);
            ImGui::EndTooltip();
        }
        ImGui::PopID();
    }

    ImGui::SetCursorScreenPos(ImVec2(origin.x - kPad, origin.y - kPad));
    ImGui::Dummy(ImVec2(layout.width + kPad * 2.0f, layout.height + kPad * 2.0f));
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void StudioDebuggerPanel::RenderLastRun() {
    if (!session_.last_run.available) {
        // A read from disk: at most every two seconds, not every frame.
        const auto now = std::chrono::steady_clock::now();
        if (now - last_run_lookup_ >= std::chrono::seconds(2)) {
            last_run_lookup_ = now;
            if (auto last_run = CrashRunRecorder::LoadLastRun()) {
                session_.last_run = *last_run;
            }
        }
    }

    ImGui::Text("Crash / Last Run");
    ImGui::BeginChild("StudioDebuggerLastRun", ImVec2(0, 0), false);

    const auto& run = session_.last_run;
    if (!run.available) {
        ImGui::TextDisabled("No training run heartbeat found.");
        ImGui::EndChild();
        return;
    }

    const ImVec4 status_color = run.suspected_crash
        ? DebuggerDanger()
        : DebuggerSuccess();

    ImGui::Text("Run: %s", run.run_id.c_str());
    ImGui::SameLine();
    ImGui::TextColored(status_color, "Status: %s", run.status.c_str());
    ImGui::Text("Dataset: %s", run.dataset_name.empty() ? "(unknown)" : run.dataset_name.c_str());
    ImGui::Text("Backend: %s", run.backend.empty() ? "(unknown)" : run.backend.c_str());
    ImGui::Text("Last event: epoch %d/%d batch %d/%d",
                run.epoch, run.epochs, run.batch, run.total_batches);
    ImGui::Text("Executed epochs: %d/%d",
                run.last_executed_epoch, run.epochs);
    if (run.epoch > run.last_executed_epoch) {
        ImGui::TextDisabled("Terminal event occurred during epoch %d",
                            run.epoch);
    }
    ImGui::Text("Last stage: %s", run.last_stage.c_str());
    ImGui::Text("Metrics: loss=%.4f acc=%.2f%%", run.loss, run.accuracy * 100.0f);
    ImGui::Text("Time: %s", run.last_event_time.c_str());
    if (!run.terminal_reason.empty()) {
        ImGui::TextWrapped("Terminal reason: %s",
                           run.terminal_reason.c_str());
    }
    if (!run.active_model_provenance.empty()) {
        ImGui::Text("Active model provenance: %s",
                    run.active_model_provenance.c_str());
    }
    if (run.restored_checkpoint_epoch > 0) {
        ImGui::Text("Restored checkpoint: epoch %d, step %d",
                    run.restored_checkpoint_epoch,
                    run.restored_checkpoint_step);
    }
    if (!run.checkpoint_used.empty()) {
        ImGui::TextWrapped("Active checkpoint: %s",
                           run.checkpoint_used.c_str());
    }
    if (!run.warning.empty()) {
        ImGui::TextColored(DebuggerWarning(), "Warning:");
        ImGui::SameLine();
        ImGui::TextWrapped("%s", run.warning.c_str());
    }
    ImGui::TextDisabled(
        "Hint: plot panel events help diagnose UI/training-thread races. "
        "If this run crashed, compare the last panel event with the last training stage.");
    ImGui::TextDisabled(
        "Windows crash details usually come from Event Viewer, Reliability Monitor, or WER ReportArchive.");

    if (run.windows_crash_available) {
        ImGui::Separator();
        ImGui::Text("Windows crash report");
        ImGui::Text("Fault module: %s",
                    run.windows_fault_module.empty() ? "(unknown)" : run.windows_fault_module.c_str());
        ImGui::Text("Exception code: %s",
                    run.windows_exception_code.empty() ? "(unknown)" : run.windows_exception_code.c_str());
        ImGui::Text("WER EventTime: %s",
                    run.windows_crash_time.empty() ? "(unknown)" : run.windows_crash_time.c_str());
        if (!run.windows_report_id.empty()) {
            ImGui::Text("Report id: %s", run.windows_report_id.c_str());
        }
        if (!run.windows_report_path.empty()) {
            ImGui::TextWrapped("Report path: %s", run.windows_report_path.c_str());
        }
    } else {
        ImGui::TextDisabled(
            "No local WER report attached. Open Reliability Monitor with 'perfmon /rel' "
            "or Event Viewer > Windows Logs > Application and search for cyxwiz-engine.exe.");
    }

    if (!run.panel_events.empty()) {
        ImGui::Separator();
        ImGui::Text("Recent run events");
        const int start = std::max(0, static_cast<int>(run.panel_events.size()) - 6);
        for (int i = start; i < static_cast<int>(run.panel_events.size()); ++i) {
            ImGui::TextWrapped("%s", run.panel_events[i].c_str());
        }
    }

    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderTrainingTrace() {
    RefreshLiveTrainingTrace();

    ImGui::TextColored(DebuggerBright(), "Execution");
    ImGui::BeginChild("StudioDebuggerTrainingTrace", ImVec2(0, 0), false);

    const auto& trace = session_.training_trace;
    if (!trace.available) {
        ImGui::TextDisabled("No training trace found yet.");
        ImGui::EndChild();
        return;
    }
    // Provenance first (tofix96): whose evidence this is.
    if (session_.training_trace_historical) {
        ImGui::TextColored(DebuggerWarning(), ICON_FA_CLOCK " Historical evidence");
        ImGui::SameLine();
        ImGui::TextColored(DebuggerMuted(),
                           "from training run %s; it is not part of this debugger run "
                           "and does not affect its result.",
                           trace.run_id.c_str());
    } else {
        ImGui::TextColored(DebuggerInfo(), ICON_FA_CIRCLE " Live training");
        ImGui::SameLine();
        ImGui::TextColored(DebuggerMuted(), "run %s", trace.run_id.c_str());
    }
    ImGui::Spacing();

    const TrainingTraceEvent* latest_task = nullptr;
    const TrainingTraceEvent* latest_validation = nullptr;
    const TrainingTraceEvent* latest_checkpoint = nullptr;
    const TrainingTraceEvent* latest_terminal = nullptr;
    const TrainingTraceEvent* latest_transfer = FindLatestPinMemoryTransferEvent(trace);
    for (const auto& event : trace.recent_events) {
        if (event.metric_scope == "task" || event.task_id != 0) {
            latest_task = &event;
        }
        if (event.stage == "ValidationCompleted" ||
            event.validation_loss > 0.0f ||
            event.validation_accuracy > 0.0f) {
            latest_validation = &event;
        }
        if (event.stage == "BestCheckpointUpdated" ||
            event.stage == "CheckpointSaved" ||
            !event.checkpoint_path.empty()) {
            latest_checkpoint = &event;
        }
        if (event.stage == "EarlyStopped" ||
            event.stage == "TrainingTerminal" ||
            !event.terminal_reason.empty()) {
            latest_terminal = &event;
        }
    }

    ImGui::Text("Run: %s", trace.run_id.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("Status: %s", trace.status.c_str());
    ImGui::Text("Requested: %s:%d",
                trace.requested_backend.empty()
                    ? "unknown"
                    : trace.requested_backend.c_str(),
                trace.requested_device_id);
    SameLineIfFits(178.f);
    ImGui::Text("Effective: %s:%d",
                trace.effective_backend.empty()
                    ? "unknown"
                    : trace.effective_backend.c_str(),
                trace.effective_device_id);
    if (!trace.effective_device_name.empty()) {
        ImGui::TextDisabled("Device: %s", trace.effective_device_name.c_str());
    }
    ImGui::Text("Residency: %s",
                trace.residency_verdict.empty()
                    ? "unknown"
                    : trace.residency_verdict.c_str());
    ImGui::TextDisabled("transfers=%llu/%s  syncs=%llu/%s",
                        static_cast<unsigned long long>(
                            trace.transfer_event_count),
                        FormatBytesCompact(trace.transfer_known_bytes).c_str(),
                        static_cast<unsigned long long>(
                            trace.synchronization_event_count),
                        FormatBytesCompact(
                            trace.synchronization_known_bytes).c_str());
    DrawTrainingProgress(trace);

    if (!trace.warnings.empty()) {
        ImGui::TextColored(DebuggerWarning(),
                           "Warnings: %zu", trace.warnings.size());
        ImGui::SameLine();
        ImGui::TextDisabled("latest %s: %s",
                            ClassifyTrainingWarning(trace.warnings.back()),
                            trace.warnings.back().c_str());
        const int warning_start =
            std::max(0, static_cast<int>(trace.warnings.size()) - 3);
        for (int i = warning_start;
             i < static_cast<int>(trace.warnings.size());
             ++i) {
            const auto& warning = trace.warnings[i];
            ImGui::TextColored(DebuggerWarning(),
                               "%s:",
                               ClassifyTrainingWarning(warning));
            ImGui::SameLine();
            ImGui::TextWrapped("%s", warning.c_str());
        }
    }

    if (latest_task || latest_validation || latest_checkpoint ||
        latest_transfer ||
        latest_terminal) {
        ImGui::Separator();
        ImGui::Text("Training Truth Summary");
        if (latest_transfer) {
            ImGui::Text("Pin-memory transfer: %s",
                        latest_transfer->transfer_mode.empty()
                            ? "unknown"
                            : latest_transfer->transfer_mode.c_str());
            ImGui::SameLine(330);
            ImGui::TextDisabled("reason=%s backend=%s batch=%d",
                                latest_transfer->transfer_reason.empty()
                                    ? "unknown"
                                    : latest_transfer->transfer_reason.c_str(),
                                latest_transfer->transfer_backend.empty()
                                    ? "unknown"
                                    : latest_transfer->transfer_backend.c_str(),
                                latest_transfer->transfer_batch_size);
            if (!latest_transfer->node_name.empty()) {
                ImGui::TextDisabled("DataLoader: %s (%d)",
                                    latest_transfer->node_name.c_str(),
                                    latest_transfer->node_id);
            }
        }
        if (latest_task) {
            ImGui::Text("Task: %s", latest_task->task_name.empty()
                ? latest_task->stage.c_str()
                : latest_task->task_name.c_str());
            ImGui::SameLine(260);
            ImGui::TextDisabled("%.0f%% %s",
                                latest_task->task_progress * 100.0f,
                                latest_task->message.c_str());
            if (!latest_task->node_name.empty()) {
                ImGui::TextDisabled("Node: %s (%d)",
                                    latest_task->node_name.c_str(),
                                    latest_task->node_id);
            }
        }
        if (latest_validation) {
            ImGui::Text("Validation: epoch %d val_loss %.4f val_acc %.2f%%",
                        latest_validation->epoch,
                        latest_validation->validation_loss,
                        latest_validation->validation_accuracy * 100.0f);
        }
        if (latest_checkpoint) {
            const bool restored =
                latest_checkpoint->stage == "CheckpointRestored";
            ImGui::Text("%s: epoch %d val_loss %.4f val_acc %.2f%%",
                        restored ? "Active model restored" : "Checkpoint saved",
                        latest_checkpoint->epoch,
                        latest_checkpoint->validation_loss,
                        latest_checkpoint->validation_accuracy * 100.0f);
            if (!latest_checkpoint->checkpoint_path.empty()) {
                ImGui::TextDisabled("%s",
                                    latest_checkpoint->checkpoint_path.c_str());
            }
        }
        if (latest_terminal) {
            ImGui::TextColored(DebuggerWarning(),
                               "Terminal: %s",
                               latest_terminal->status.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("active epoch %d",
                                latest_terminal->epoch);
            if (!latest_terminal->terminal_reason.empty()) {
                ImGui::TextWrapped("Reason: %s",
                                   latest_terminal->terminal_reason.c_str());
            }
        }
    }

    ImGui::Separator();
    RenderEventPicker();
    RenderEventList();

    ImGui::EndChild();

}

void StudioDebuggerPanel::RenderMaterializationTrace(
    const TrainingTraceSummary& trace) {
    ImGui::Spacing();
    if (trace.materialization_events.empty()) return;
    if (ImGui::GetContentRegionAvail().x < 790.f) {
        const auto& records = trace.materialization_events;
        for (size_t i = records.size() > 64 ? records.size() - 64 : 0; i < records.size(); ++i) {
            const auto& e = records[i];
            ImGui::TextWrapped("%s · %s · %.0f%%", e.stage.c_str(), e.status.c_str(), 100.f * e.task_progress);
            if (e.node_id >= 0) ImGui::TextWrapped("%s #%d", e.node_name.c_str(), e.node_id);
            if (e.total_items || e.processed_items)
                ImGui::TextWrapped("Work  %llu of %llu", (unsigned long long)e.processed_items, (unsigned long long)e.total_items);
            const auto memory = [](const char* name, uint64_t bytes) {
                if (bytes) ImGui::TextWrapped("%s  %s", name, FormatBytesCompact(bytes).c_str());
            };
            memory("Estimate", e.estimated_memory_bytes);
            memory("Available RAM", e.available_memory_bytes);
            memory("Safe budget", e.safe_memory_budget_bytes);
            if (e.process_memory_detected) {
                memory("Resident RAM", e.process_resident_memory_bytes);
                memory("Resident growth", e.process_resident_growth_bytes);
                memory(e.process_private_memory_name.empty() ? "Private memory" : e.process_private_memory_name.c_str(),
                       e.process_private_memory_bytes);
            }
            if (!e.memory_risk_level.empty()) ImGui::TextWrapped("Memory risk  %s", e.memory_risk_level.c_str());
            ImGui::TextWrapped("%s", e.message.c_str());
            ImGui::Separator();
        }
        ImGui::TextWrapped("ArrayFire device allocations are reported separately under Memory.");
        return;
    }
    const auto& latest = trace.materialization_events.back();
    ImGui::Text("Latest stage: %s",
                latest.task_stage.empty()
                    ? latest.stage.c_str()
                    : latest.task_stage.c_str());
    if (!latest.node_name.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("Node: %s (%d)",
                            latest.node_name.c_str(),
                            latest.node_id);
    }
    ImGui::Text("Status: %s", latest.status.c_str());
    ImGui::SameLine(180);
    ImGui::TextDisabled("Progress: %.0f%%", latest.task_progress * 100.0f);
    if (latest.estimated_memory_bytes > 0) {
        ImGui::SameLine(340);
        ImGui::TextDisabled("Memory estimate: %s",
                            FormatBytesCompact(
                                latest.estimated_memory_bytes).c_str());
    }
    if (!latest.memory_risk_level.empty()) {
        ImGui::Text("Memory risk: %s", latest.memory_risk_level.c_str());
    }
    if (latest.available_memory_bytes > 0) {
        ImGui::Text("Available RAM / safe budget: %s / %s",
                    FormatBytesCompact(latest.available_memory_bytes).c_str(),
                    FormatBytesCompact(latest.safe_memory_budget_bytes).c_str());
    }
    if (latest.process_memory_detected) {
        ImGui::Text("Process resident / growth: %s / +%s",
                    FormatBytesCompact(
                        latest.process_resident_memory_bytes).c_str(),
                    FormatBytesCompact(
                        latest.process_resident_growth_bytes).c_str());
        if (latest.process_private_memory_bytes > 0) {
            ImGui::Text("Process %s: %s",
                        latest.process_private_memory_name.empty()
                            ? "private memory"
                            : latest.process_private_memory_name.c_str(),
                        FormatBytesCompact(
                            latest.process_private_memory_bytes).c_str());
        }
        ImGui::TextDisabled(
            "Process RAM; ArrayFire device memory is reported separately.");
    }
    if (!latest.message.empty()) {
        ImGui::TextWrapped("%s", latest.message.c_str());
    }

    ImGui::Separator();
    if (ImGui::BeginTable("StudioDebuggerMaterializationStages",
                          7,
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Node", ImGuiTableColumnFlags_WidthStretch, 1.1f);
        ImGui::TableSetupColumn("Progress", ImGuiTableColumnFlags_WidthFixed, 80.0f);
        ImGui::TableSetupColumn("Work", ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("Memory", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Risk", ImGuiTableColumnFlags_WidthFixed, 80.0f);
        ImGui::TableSetupColumn("Message", ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableHeadersRow();

        const size_t max_rows = 64;
        const size_t start = trace.materialization_events.size() > max_rows
            ? trace.materialization_events.size() - max_rows
            : 0;
        for (size_t i = start; i < trace.materialization_events.size(); ++i) {
            const auto& event = trace.materialization_events[i];
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            const std::string stage = event.task_stage.empty()
                ? event.stage
                : event.task_stage;
            ImGui::TextWrapped("%s", stage.c_str());

            ImGui::TableSetColumnIndex(1);
            if (!event.node_name.empty()) {
                ImGui::TextWrapped("%s (%d)",
                                   event.node_name.c_str(),
                                   event.node_id);
            } else if (event.node_id >= 0) {
                ImGui::Text("%d", event.node_id);
            } else {
                ImGui::TextDisabled("-");
            }

            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%.0f%%", event.task_progress * 100.0f);

            ImGui::TableSetColumnIndex(3);
            if (event.total_items > 0) {
                ImGui::Text("%llu / %llu",
                            static_cast<unsigned long long>(
                                event.processed_items),
                            static_cast<unsigned long long>(
                                event.total_items));
            } else if (event.processed_items > 0) {
                ImGui::Text("%llu",
                            static_cast<unsigned long long>(
                                event.processed_items));
            } else {
                ImGui::TextDisabled("-");
            }

            ImGui::TableSetColumnIndex(4);
            if (event.estimated_memory_bytes > 0) {
                ImGui::Text("%s",
                            FormatBytesCompact(
                                event.estimated_memory_bytes).c_str());
            } else {
                ImGui::TextDisabled("-");
            }
            if (event.process_memory_detected) {
                ImGui::TextDisabled("actual %s (+%s)",
                    FormatBytesCompact(
                        event.process_resident_memory_bytes).c_str(),
                    FormatBytesCompact(
                        event.process_resident_growth_bytes).c_str());
            }

            ImGui::TableSetColumnIndex(5);
            if (!event.memory_risk_level.empty()) {
                ImGui::Text("%s", event.memory_risk_level.c_str());
            } else {
                ImGui::TextDisabled("-");
            }

            ImGui::TableSetColumnIndex(6);
            ImGui::TextWrapped("%s", event.message.c_str());
        }

        ImGui::EndTable();
    }

}

void StudioDebuggerPanel::RenderRuntimeTimeline(const TrainingTraceSummary& trace) {
    ImGui::Spacing();
    // A new run starts on its whole span.
    if (trace.run_id != timeline_zoom_run_) {
        timeline_zoom_.reset();
        timeline_zoom_run_ = trace.run_id;
    }

    std::map<std::string, std::vector<const TrainingTraceEvent*>> lanes;
    for (const auto* event : VisibleEvents())
        lanes[event->thread_id.empty() ? "(unknown)" : event->thread_id].push_back(event);

    const float label_w = 92.0f;
    const float row_h = 34.0f;
    const float axis_h = 18.0f;
    // Every event the trace keeps, per thread, on one time axis for all
    // threads (core/runtime_timeline_layout.h): a bar starts when its event
    // started and is as wide as it lasted. Bars that would overlap at the
    // drawn scale merge into a cluster with its count; zooming in splits them.
    std::vector<std::vector<TimelineEvent>> shown;
    std::vector<std::string> thread_ids;
    for (const auto& [thread_id, events] : lanes) {
        thread_ids.push_back(thread_id);
        std::vector<TimelineEvent> lane;
        for (const auto* event : events) lane.push_back({event->run_ms, static_cast<double>(event->duration_ms)});
        shown.push_back(std::move(lane));
    }
    const float area_w = std::max(240.0f, ImGui::GetContentRegionAvail().x - label_w - 16.0f);
    const TimelineLayout layout = LayoutTimeline(shown, area_w, 3.0f, timeline_zoom_ ? &*timeline_zoom_ : nullptr);
    const auto clusters = ClusterTimeline(layout);
    const double span = layout.end_ms - layout.start_ms;

    // The title line: the span shown, and the way back while zoomed in.
    ImGui::AlignTextToFramePadding();
    ImGui::Text("Runtime Timeline");
    if (layout.timed) {
        ImGui::SameLine();
        const double run_span = layout.run_end_ms - layout.run_start_ms;
        if (layout.zoomed) {
            ImGui::TextColored(DebuggerMuted(), "%s - %s of %s - %s", TimelineAxisText(layout.start_ms, span).c_str(),
                               TimelineAxisText(layout.end_ms, span).c_str(),
                               TimelineAxisText(layout.run_start_ms, run_span).c_str(),
                               TimelineAxisText(layout.run_end_ms, run_span).c_str());
            ImGui::SameLine();
            if (ui::SecondaryButton("Whole run##timeline_whole")) timeline_zoom_.reset();
        } else {
            ImGui::TextColored(DebuggerMuted(), "%s - %s into the run", TimelineAxisText(layout.start_ms, span).c_str(),
                               TimelineAxisText(layout.end_ms, span).c_str());
            if (!trace.recent_events.empty()) {
                ImGui::SameLine();
                ImGui::TextDisabled("Drag across the lanes to zoom in");
            }
        }
    }
    // As tall as its lanes (up to 220 px, then it scrolls), so the legend sits under them.
    const ImGuiStyle& style = ImGui::GetStyle();
    const bool scrolls_sideways = label_w + layout.width + 8.0f > ImGui::GetContentRegionAvail().x;
    const float content_h = (layout.timed ? axis_h : ImGui::GetTextLineHeightWithSpacing()) +
                            static_cast<float>(std::max<size_t>(1, lanes.size())) * row_h + 4.0f +
                            (scrolls_sideways ? style.ScrollbarSize : 0.0f) + style.WindowPadding.y * 2.0f;
    ImGui::BeginChild("StudioDebuggerRuntimeTimeline", ImVec2(0, std::min(220.0f, content_h)), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    if (lanes.empty()) {
        ImGui::TextDisabled("No visible events.");
        ImGui::EndChild();
        return;
    }
    if (!layout.timed)
        ImGui::TextDisabled("This run was recorded without event times: events are in order, wider for longer, not on a time axis.");

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const TrainingTraceEvent* selected_event = nullptr;
    std::string selected_thread_id;
    const float lanes_top = origin.y + (layout.timed ? axis_h : 0.0f);
    const float lanes_h = static_cast<float>(lanes.size()) * row_h;
    if (layout.timed) {
        // The axis: time into the run, as precise as the span needs; five
        // marks, or three or two when the labels (longer when zoomed in to
        // milliseconds) would not fit between them.
        float widest = 0.0f;
        for (int k = 0; k <= 4; ++k)
            widest = std::max(widest, ImGui::CalcTextSize(TimelineAxisText(layout.start_ms + span * k / 4.0, span).c_str()).x);
        int marks = 4;
        while (marks > 1 && (area_w - 3.0f) / static_cast<float>(marks) < widest + 12.0f) marks /= 2;
        for (int k = 0; k <= marks; ++k) {
            const float x = origin.x + label_w + (area_w - 3.0f) * static_cast<float>(k) / static_cast<float>(marks);  // less the narrowest bar
            const std::string text = TimelineAxisText(layout.start_ms + span * k / marks, span);
            const float text_w = ImGui::CalcTextSize(text.c_str()).x;
            draw->AddText(ImVec2(k == marks ? x - text_w : (k == 0 ? x : x - text_w * 0.5f), origin.y),
                          DebuggerU32(DebuggerMuted()), text.c_str());
            draw->AddLine(ImVec2(x, lanes_top), ImVec2(x, lanes_top + lanes_h), DebuggerU32(DebuggerBorder(), 0.5f));
        }
    }

    // One area takes the mouse over the axis and the lanes: drag to zoom into
    // a time range, click a bar to select it or a cluster to zoom into it,
    // double-click for the whole run.
    const float area_top = origin.y;
    ImGui::SetCursorScreenPos(ImVec2(origin.x + label_w, area_top));
    ImGui::InvisibleButton("##runtime_timeline_area", ImVec2(std::max(layout.width, 1.0f), (lanes_top - area_top) + lanes_h));
    const bool area_hovered = ImGui::IsItemHovered();
    const float mouse_x = ImGui::GetIO().MousePos.x - (origin.x + label_w);
    const float mouse_y = ImGui::GetIO().MousePos.y;
    if (ImGui::IsItemActivated()) timeline_drag_x0_ = mouse_x;
    const bool dragging = layout.timed && ImGui::IsItemActive() &&
                          std::fabs(ImGui::GetMouseDragDelta(ImGuiMouseButton_Left).x) > 4.0f;

    // The bar or cluster under the pointer.
    int hovered_lane = -1;
    int hovered_cluster = -1;
    if (area_hovered && mouse_y >= lanes_top && mouse_y < lanes_top + lanes_h) {
        hovered_lane = static_cast<int>((mouse_y - lanes_top) / row_h);
        const float y = lanes_top + hovered_lane * row_h;
        if (mouse_y >= y + 7.0f && mouse_y <= y + 25.0f) {
            // The bars on top first; a span (drawn under them, along the
            // lane's bottom) where no bar is.
            const auto& lane_clusters = clusters[static_cast<size_t>(hovered_lane)];
            for (size_t c = 0; c < lane_clusters.size(); ++c)
                if (!lane_clusters[c].span && mouse_x >= lane_clusters[c].x0 - 1.0f && mouse_x <= lane_clusters[c].x1 + 1.0f)
                    hovered_cluster = static_cast<int>(c);
            if (hovered_cluster < 0 && mouse_y >= y + 19.0f)
                for (size_t c = 0; c < lane_clusters.size(); ++c)
                    if (lane_clusters[c].span && mouse_x >= lane_clusters[c].x0 && mouse_x <= lane_clusters[c].x1)
                        hovered_cluster = static_cast<int>(c);
        }
    }

    const auto event_key = [this](const std::string&, const TrainingTraceEvent& event) {
        return EventKey(event);
    };
    // A failed event is drawn red and a warning amber (the Debugger's status
    // words); any other status (ok, device_resident, early_stopped ...) in its
    // stage's colour.
    const auto bar_color = [](const TrainingTraceEvent& event) {
        const DebuggerTone tone = TraceStatusTone(event.status);
        if (tone == DebuggerTone::Danger) return DebuggerU32(DebuggerDanger(), 0.95f);
        if (tone == DebuggerTone::Warning) return DebuggerU32(DebuggerWarning(), 0.95f);
        if (event.stage.find("Backward") != std::string::npos) return DebuggerU32(DebuggerAccentText(), 0.9f);
        if (event.stage.find("Forward") != std::string::npos) return DebuggerU32(DebuggerSuccess(), 0.9f);
        if (event.stage.find("Validation") != std::string::npos) return DebuggerU32(ui::CurrentTokens().series[5], 0.9f);
        return DebuggerU32(DebuggerInfo(), 0.9f);
    };

    for (size_t l = 0; l < thread_ids.size(); ++l) {
        const std::string& thread_id = thread_ids[l];
        const auto& events = lanes[thread_id];
        const float y = lanes_top + static_cast<float>(l) * row_h;
        draw->AddText(ImVec2(origin.x, y + 8.0f), DebuggerU32(DebuggerMuted()), thread_id.c_str());
        for (const auto* event : events)
            if (event_key(thread_id, *event) == selected_runtime_event_key_) {
                selected_event = event;
                selected_thread_id = thread_id;
            }
        for (const auto& cluster : clusters[l]) {
            // A span (a long event other bars of the thread fall inside) is a
            // thinner band along the lane's bottom, under them.
            const ImVec2 min = ImVec2(origin.x + label_w + cluster.x0, y + (cluster.span ? 19.0f : 7.0f));
            const ImVec2 max = ImVec2(origin.x + label_w + cluster.x1, y + 25.0f);
            if (cluster.events.size() == 1) {
                const auto& event = *events[cluster.events[0]];
                const bool selected = event_key(thread_id, event) == selected_runtime_event_key_;
                draw->AddRectFilled(min, max, bar_color(event), 3.0f);
                draw->AddRect(min, max, selected ? DebuggerU32(DebuggerBright(), 0.96f) : DebuggerU32(DebuggerPanelBg(), 0.86f), 3.0f,
                              0, selected ? 2.0f : 1.0f);
            } else {
                draw->AddRectFilled(min, max, DebuggerU32(DebuggerMuted(), 0.75f), 3.0f);
                draw->AddRect(min, max, DebuggerU32(DebuggerPanelBg(), 0.86f), 3.0f);
                char count[32];
                std::snprintf(count, sizeof(count), "\xc3\x97%zu", cluster.events.size());  // "x18"
                const ImVec2 size = ImGui::CalcTextSize(count);
                if (size.x + 6.0f <= max.x - min.x)
                    draw->AddText(ImVec2((min.x + max.x - size.x) * 0.5f, y + 16.0f - size.y * 0.5f), DebuggerU32(DebuggerBright()), count);
            }
        }
    }

    // The selection being dragged.
    if (dragging) {
        const float a = std::clamp(std::min(timeline_drag_x0_, mouse_x), 0.0f, layout.width);
        const float b = std::clamp(std::max(timeline_drag_x0_, mouse_x), 0.0f, layout.width);
        const ImVec2 min(origin.x + label_w + a, lanes_top - 2.0f);
        const ImVec2 max(origin.x + label_w + b, lanes_top + lanes_h);
        draw->AddRectFilled(min, max, DebuggerU32(DebuggerAccentText(), 0.14f));
        draw->AddRect(min, max, DebuggerU32(DebuggerAccentText(), 0.6f));
    }

    const auto time_at = [&](float x) {
        const float w = std::max(1.0f, layout.width - 3.0f);
        return layout.start_ms + span * std::clamp(static_cast<double>(x) / w, 0.0, 1.0);
    };
    if (layout.timed && ImGui::IsItemDeactivated()) {
        if (std::fabs(mouse_x - timeline_drag_x0_) > 4.0f) {
            const double t0 = time_at(std::min(timeline_drag_x0_, mouse_x));
            const double t1 = time_at(std::max(timeline_drag_x0_, mouse_x));
            if (t1 - t0 >= 0.05) timeline_zoom_ = TimelineWindow{t0, t1};
        }
    }
    if (!dragging && ImGui::IsItemDeactivated() && std::fabs(mouse_x - timeline_drag_x0_) <= 4.0f && hovered_cluster >= 0) {
        const auto& cluster = clusters[static_cast<size_t>(hovered_lane)][static_cast<size_t>(hovered_cluster)];
        const auto& events = lanes[thread_ids[static_cast<size_t>(hovered_lane)]];
        if (cluster.events.size() == 1 || !layout.timed) {
            const auto& event = *events[cluster.events[0]];
            selected_runtime_event_key_ = event_key(thread_ids[static_cast<size_t>(hovered_lane)], event);
            selected_event = &event;
            selected_thread_id = thread_ids[static_cast<size_t>(hovered_lane)];
        } else {
            double t0 = 1e300, t1 = -1e300;
            for (size_t i : cluster.events) {
                t0 = std::min(t0, events[i]->run_ms - events[i]->duration_ms);
                t1 = std::max(t1, events[i]->run_ms);
            }
            const double pad = std::max(0.05, (t1 - t0) * 0.08);
            timeline_zoom_ = TimelineWindow{t0 - pad, t1 + pad};
        }
    }
    if (area_hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) timeline_zoom_.reset();

    // What is under the pointer.
    if (!dragging && hovered_cluster >= 0) {
        const auto& cluster = clusters[static_cast<size_t>(hovered_lane)][static_cast<size_t>(hovered_cluster)];
        const std::string& thread_id = thread_ids[static_cast<size_t>(hovered_lane)];
        const auto& events = lanes[thread_id];
        ImGui::BeginTooltip();
        if (cluster.events.size() == 1) {
            const auto& event = *events[cluster.events[0]];
            ImGui::Text("%s", event.stage.c_str());
            ImGui::Text("Thread: %s", thread_id.c_str());
            DrawEventPosition(event);
            ImGui::Text("Duration: %.2f ms", event.duration_ms);
            if (event.run_ms >= 0.0)
                ImGui::Text("Ended %s into the run", TimelineTimeText(event.run_ms).c_str());
            ImGui::Text("Status: %s", event.status.c_str());
            if (event.pin_memory_requested || !event.transfer_mode.empty()) {
                ImGui::Text("Transfer: mode=%s reason=%s backend=%s batch=%d",
                            event.transfer_mode.empty() ? "unknown" : event.transfer_mode.c_str(),
                            event.transfer_reason.empty() ? "unknown" : event.transfer_reason.c_str(),
                            event.transfer_backend.empty() ? "unknown" : event.transfer_backend.c_str(),
                            event.transfer_batch_size);
            }
            if (!event.message.empty()) {
                ImGui::Separator();
                ImGui::TextWrapped("%s", event.message.c_str());
            }
        } else {
            // A cluster: what is inside it, by stage.
            struct StageSum { int count = 0; double total_ms = 0.0, longest_ms = 0.0; };
            std::map<std::string, StageSum> by_stage;
            double t0 = 1e300, t1 = -1e300;
            for (size_t i : cluster.events) {
                const auto& event = *events[i];
                auto& sum = by_stage[event.stage];
                ++sum.count;
                sum.total_ms += event.duration_ms;
                sum.longest_ms = std::max(sum.longest_ms, static_cast<double>(event.duration_ms));
                t0 = std::min(t0, event.run_ms - event.duration_ms);
                t1 = std::max(t1, event.run_ms);
            }
            ImGui::Text("%zu events, thread %s", cluster.events.size(), thread_id.c_str());
            if (layout.timed) {
                const double cluster_span = std::max(0.001, t1 - t0);
                ImGui::TextColored(DebuggerMuted(), "%s - %s into the run", TimelineAxisText(t0, cluster_span).c_str(),
                                   TimelineAxisText(t1, cluster_span).c_str());
            }
            if (ImGui::BeginTable("##timeline_cluster", 3, ImGuiTableFlags_SizingFixedFit)) {
                for (const auto& [stage, sum] : by_stage) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(stage.c_str());
                    ImGui::TableNextColumn();
                    ImGui::Text("\xc3\x97%d", sum.count);
                    ImGui::TableNextColumn();
                    ImGui::TextColored(DebuggerMuted(), "%.2f ms in all, longest %.2f ms", sum.total_ms, sum.longest_ms);
                }
                ImGui::EndTable();
            }
            if (layout.timed) ImGui::TextColored(DebuggerMuted(), "Click to zoom into these.");
        }
        ImGui::EndTooltip();
    }

    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(label_w + layout.width + 8.0f,
                        (layout.timed ? axis_h : 0.0f) + std::max<size_t>(1, lanes.size()) * row_h + 4.0f));

    ImGui::EndChild();

    // What the colours mean, wrapping to the panel's width.
    bool first_item = true;
    const auto legend = [&first_item](const ImVec4& color, const char* label) {
        const float side = ImGui::GetFontSize() * 0.7f;
        const float need = side + 4.0f + ImGui::CalcTextSize(label).x;
        if (!first_item) {
            ImGui::SameLine(0.0f, 14.0f);
            if (ImGui::GetContentRegionAvail().x < need) ImGui::NewLine();
        }
        first_item = false;
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float lift = (ImGui::GetTextLineHeight() - side) * 0.5f;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, at.y + lift), ImVec2(at.x + side, at.y + lift + side),
                                                  DebuggerU32(color, 0.9f), 2.0f);
        ImGui::Dummy(ImVec2(side + 4.0f, ImGui::GetTextLineHeight()));
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::TextColored(DebuggerMuted(), "%s", label);
    };
    legend(DebuggerSuccess(), "Forward");
    legend(DebuggerAccentText(), "Backward");
    legend(DebuggerInfo(), "Batch and data");
    legend(ui::CurrentTokens().series[5], "Validation");
    legend(DebuggerWarning(), "Warning");
    legend(DebuggerDanger(), "Failed");
    legend(DebuggerWithAlpha(DebuggerMuted(), 0.75f), "Cluster (count)");

    ImGui::Spacing();
    ImGui::Text("Selected Runtime Event");
    ImGui::BeginChild("StudioDebuggerSelectedRuntimeEvent", ImVec2(0, 120), false);
    if (!selected_event) {
        ImGui::TextDisabled("Click a timeline event to inspect it.");
        ImGui::EndChild();
        return;
    }

    ImGui::Text("Stage: %s", selected_event->stage.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("Status: %s", selected_event->status.c_str());
    ImGui::Text("Thread: %s", selected_thread_id.c_str());
    DrawEventPosition(*selected_event);
    ImGui::Text("Duration %.2f ms", selected_event->duration_ms);
    if (!selected_event->stage_backend.empty()) {
        ImGui::Text("Stage backend: %s device=%d %s",
                    selected_event->stage_backend.c_str(),
                    selected_event->stage_device_id,
                    selected_event->stage_device_name.empty()
                        ? ""
                        : selected_event->stage_device_name.c_str());
    }
    if (!selected_event->placement_fingerprint.empty()) {
        ImGui::Text("Placement: %s entries=%llu",
                    selected_event->placement_fingerprint.c_str(),
                    static_cast<unsigned long long>(
                        selected_event->placement_entry_count));
        if (!selected_event->placement_summary.empty()) {
            ImGui::TextWrapped("%s",
                               selected_event->placement_summary.c_str());
        }
    }
    ImGui::Text("Loss %.4f  Accuracy %.2f%%",
                selected_event->loss,
                selected_event->accuracy * 100.0f);
    ImGui::Text("Host tensors %s (peak this run %s)  Device held %s, in use %s",
                FormatBytesCompact(selected_event->cpu_allocated_bytes).c_str(),
                FormatBytesCompact(selected_event->cpu_peak_bytes).c_str(),
                FormatBytesCompact(selected_event->af_allocated_bytes).c_str(),
                FormatBytesCompact(selected_event->af_locked_bytes).c_str());
    if (!selected_event->message.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("%s", selected_event->message.c_str());
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderMemoryTrace(const TrainingTraceSummary& trace) {
    ImGui::Spacing();
    ImGui::TextColored(DebuggerBright(), "Memory");
    ImGui::BeginChild("StudioDebuggerMemoryTrace", ImVec2(0, 0), false);

    const TrainingTraceEvent* latest = nullptr;
    uint64_t max_bytes = 0;
    std::vector<const TrainingTraceEvent*> snapshots;
    RenderEventPicker();
    snapshots.reserve(trace.recent_events.size());
    for (const auto* row : VisibleEvents()) {
        const auto& event = *row;
        const uint64_t event_max = std::max(
            std::max(event.cpu_allocated_bytes, event.cpu_peak_bytes),
            std::max(event.af_allocated_bytes, event.af_locked_bytes));
        if (event_max > 0) {
            latest = &event;
            max_bytes = std::max(max_bytes, event_max);
            snapshots.push_back(&event);
        }
    }

    if (!latest) {
        ImGui::TextDisabled("No memory snapshots captured yet.");
        ImGui::TextDisabled("Memory is recorded with a training run's events: start a run to see it.");
        ImGui::EndChild();
        return;
    }

    ImGui::TextWrapped("Latest    %s    Epoch %d", latest->stage.c_str(), latest->epoch);
    if (latest->batch > 0) {
        SameLineIfFits(140.0f);
        ImGui::Text("Batch %d of %d", latest->batch, latest->total_batches);
    }
    SameLineIfFits(130.0f);
    ImGui::TextDisabled("%d snapshots", static_cast<int>(snapshots.size()));
    const ImVec2 graph_pos = ImGui::GetCursorScreenPos();
    const float graph_w = std::max(260.0f, ImGui::GetContentRegionAvail().x);
    const float graph_h = 82.0f;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(graph_pos,
                        ImVec2(graph_pos.x + graph_w, graph_pos.y + graph_h),
                        DebuggerU32(DebuggerPanelBg()),
                        4.0f);
    draw->AddRect(graph_pos,
                  ImVec2(graph_pos.x + graph_w, graph_pos.y + graph_h),
                  DebuggerU32(DebuggerBorder()),
                  4.0f);

    const size_t max_points = 80;
    const size_t start = snapshots.size() > max_points ? snapshots.size() - max_points : 0;
    const size_t point_count = snapshots.size() - start;
    const auto point_for = [&](size_t i, uint64_t bytes) {
        const float x = point_count > 1
            ? graph_pos.x + (static_cast<float>(i) / static_cast<float>(point_count - 1)) * graph_w
            : graph_pos.x + graph_w;
        const float ratio = max_bytes > 0
            ? std::min(1.0f, static_cast<float>(static_cast<double>(bytes) / static_cast<double>(max_bytes)))
            : 0.0f;
        const float y = graph_pos.y + graph_h - 8.0f - ratio * (graph_h - 16.0f);
        return ImVec2(x, y);
    };

    for (int grid = 1; grid < 4; ++grid) {
        const float y = graph_pos.y + graph_h * static_cast<float>(grid) / 4.0f;
        draw->AddLine(ImVec2(graph_pos.x, y),
                      ImVec2(graph_pos.x + graph_w, y),
                      DebuggerU32(DebuggerBorder(), 0.7f));
    }

    for (size_t i = 1; i < point_count; ++i) {
        const auto& prev = *snapshots[start + i - 1];
        const auto& current = *snapshots[start + i];
        draw->AddLine(point_for(i - 1, prev.cpu_allocated_bytes),
                      point_for(i, current.cpu_allocated_bytes),
                      DebuggerU32(DebuggerSuccess(), 0.95f),
                      2.0f);
        draw->AddLine(point_for(i - 1, prev.af_allocated_bytes),
                      point_for(i, current.af_allocated_bytes),
                      DebuggerU32(DebuggerInfo(), 0.95f),
                      2.0f);
        draw->AddLine(point_for(i - 1, prev.af_locked_bytes),
                      point_for(i, current.af_locked_bytes),
                      DebuggerU32(DebuggerAccentText(), 0.9f),
                      1.5f);
    }

    ImGui::InvisibleButton("##StudioDebuggerMemoryTrend", ImVec2(graph_w, graph_h));
    if (ImGui::IsItemHovered() && point_count > 0) {
        const float mouse_x = ImGui::GetMousePos().x;
        const float normalized = graph_w > 0.0f
            ? std::min(1.0f, std::max(0.0f, (mouse_x - graph_pos.x) / graph_w))
            : 0.0f;
        const size_t relative = point_count > 1
            ? static_cast<size_t>(normalized * static_cast<float>(point_count - 1) + 0.5f)
            : 0;
        const TrainingTraceEvent& event = *snapshots[start + std::min(relative, point_count - 1)];
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) selected_runtime_event_key_=EventKey(event);
        ImGui::BeginTooltip();
        ImGui::Text("%s", event.stage.c_str());
        DrawEventPosition(event);
        ImGui::Text("CPU: %s  peak %s",
                    FormatBytesCompact(event.cpu_allocated_bytes).c_str(),
                    FormatBytesCompact(event.cpu_peak_bytes).c_str());
        ImGui::Text("ArrayFire: alloc %s  locked %s",
                    FormatBytesCompact(event.af_allocated_bytes).c_str(),
                    FormatBytesCompact(event.af_locked_bytes).c_str());
        ImGui::EndTooltip();
    }

    ImGui::TextColored(DebuggerSuccess(), "CyxWiz tensor allocator");
    SameLineIfFits(ImGui::CalcTextSize("ArrayFire allocated").x);
    ImGui::TextColored(DebuggerInfo(), "ArrayFire allocated");
    SameLineIfFits(ImGui::CalcTextSize("ArrayFire locked").x);
    ImGui::TextColored(DebuggerAccentText(), "ArrayFire locked");
    SameLineIfFits(150.0f);
    ImGui::TextDisabled("scale max %s", FormatBytesCompact(max_bytes).c_str());
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled(
        "These counters cover host tensors and device buffers. For whole-process memory, open "
        "Tools > Monitoring > Memory. Rising host usage with flat device usage can indicate host-side copies.");
    ImGui::PopTextWrapPos();

    // Reserve the label and value columns at the current font scale before sizing the bar.
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float label_w = ImGui::CalcTextSize("Device in use").x + gap;
    const float value_w = ImGui::CalcTextSize("9999.9GB").x + gap;
    auto draw_bar = [&](const char* label, uint64_t bytes, ImU32 color) {
        const float available = ImGui::GetContentRegionAvail().x;
        const bool stacked = available < label_w + value_w + 64.0f;
        const float full_w = stacked ? available : available - label_w - value_w;
        const auto value = FormatBytesCompact(bytes);
        ImGui::TextUnformatted(label);
        if (stacked) {
            SameLineIfFits(value_w);
            ImGui::TextDisabled("%s", value.c_str());
        } else {
            ImGui::SameLine(label_w);
        }
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float ratio = max_bytes > 0
            ? std::min(1.0f, static_cast<float>(static_cast<double>(bytes) / static_cast<double>(max_bytes)))
            : 0.0f;
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(p, ImVec2(p.x + full_w, p.y + 14.0f), DebuggerU32(DebuggerInputBg()), 3.0f);
        draw->AddRectFilled(p, ImVec2(p.x + full_w * ratio, p.y + 14.0f), color, 3.0f);
        ImGui::Dummy(ImVec2(full_w, 16.0f));
        if (!stacked) {
            ImGui::SameLine();
            ImGui::TextDisabled("%s", value.c_str());
        }
    };
    for (auto* e : snapshots) {
        if (EventKey(*e) == selected_runtime_event_key_) {
            latest = e;
            ImGui::TextWrapped("Selection    %s    Epoch %d    Batch %d", e->stage.c_str(), e->epoch, e->batch);
            break;
        }
    }
    // Host tensors are what the tensor allocator holds in main memory (not the
    // whole process); the peak is this run's.
    draw_bar("Host tensors", latest->cpu_allocated_bytes, DebuggerU32(DebuggerSuccess(), 0.9f));
    draw_bar("Peak this run", latest->cpu_peak_bytes, DebuggerU32(DebuggerWarning(), 0.9f));
    draw_bar("Device held", latest->af_allocated_bytes, DebuggerU32(DebuggerInfo(), 0.9f));
    draw_bar("Device in use", latest->af_locked_bytes, DebuggerU32(DebuggerAccentText(), 0.9f));

    ImGui::Separator();
    ImGui::TextDisabled("ArrayFire buffers: alloc %llu  locked %llu",
                        static_cast<unsigned long long>(latest->af_alloc_buffers),
                        static_cast<unsigned long long>(latest->af_lock_buffers));
    RenderEventList();
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderTensorLifecycle() {
    if (ui::LinkButton("Open tensor watches")) section_view_[static_cast<int>(active_section_)] = 9;
    ImGui::TextWrapped("Tensor lifecycle    %s",session_.run_id.c_str());
    ImGui::BeginChild("StudioDebuggerTensorLifecycle", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    const auto lifecycle = std::find_if(
        session_.traces.begin(), session_.traces.end(),
        [](const DebugTraceRecord& trace) {
            return trace.phase == "TensorLifecycle";
        });
    if (lifecycle == session_.traces.end()) {
        ImGui::TextDisabled(
            "No tensor lifecycle evidence is stored for this run.");
        ImGui::TextDisabled(
            "Run Local Debug or Full Workflow with the rebuilt engine.");
        ImGui::EndChild();
        return;
    }

    const auto& payload = lifecycle->payload;
    ImGui::Text("Status: %s  entries %.0f",
                lifecycle->status.c_str(),
                JsonNumber(payload, "entry_count"));
    SameLineIfFits(220.f);
    if (JsonBool(payload, "runtime_backend_observed", false)) {
        ImGui::Text("Backend: %s / %s",
                    JsonString(payload, "effective_backend", "unobserved").c_str(),
                    JsonString(payload, "effective_device", "unobserved").c_str());
    } else {
        ImGui::TextDisabled("Backend/device: unobserved");
    }
    ImGui::TextDisabled(
        "Derived from canonical trace metadata and frozen graph topology; "
        "no Tensor reads are added.");
    if (!JsonBool(payload, "retained_freed_state_observed", false)) {
        ImGui::TextDisabled(
            "Retained/freed state: unobserved (allocator hooks are not installed).");
    }
    if (JsonBool(payload, "entries_truncated", false)) {
        ImGui::TextDisabled("Detail is bounded to %.0f of %.0f entries.",
            JsonNumber(payload, "retained_entry_count"),
            JsonNumber(payload, "entry_count"));
    }

    if (!JsonHas(payload, "entries") ||
        !payload.at("entries").is_array() ||
        payload.at("entries").empty()) {
        ImGui::Separator();
        ImGui::TextDisabled(
            "No model-input, activation, target, loss, or gradient trace was observed.");
        ImGui::EndChild();
        return;
    }

    if (ImGui::BeginTable("StudioDebuggerTensorLifecycleTable",
                          8,
                          ImGuiTableFlags_BordersInnerV |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 245), 1000.f)) {
        ImGui::TableSetupColumn("Relation", ImGuiTableColumnFlags_WidthFixed, 105.0f);
        ImGui::TableSetupColumn("Origin", ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableSetupColumn("Shape", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Dtype", ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableSetupColumn("Backend/device", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Estimated", ImGuiTableColumnFlags_WidthFixed, 78.0f);
        ImGui::TableSetupColumn("Consumers", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Lifecycle", ImGuiTableColumnFlags_WidthFixed, 125.0f);
        ImGui::TableHeadersRow();

        for (const auto& entry : payload.at("entries")) {
            if (!entry.is_object()) {
                continue;
            }
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            ImGui::TextWrapped("%s",
                JsonString(entry, "relation", "tensor").c_str());

            ImGui::TableSetColumnIndex(1);
            const int node_id = static_cast<int>(
                JsonNumber(entry, "origin_node_id", -1.0));
            if (node_id >= 0) {
                ImGui::TextWrapped("%s (%d)",
                    JsonString(entry, "origin_node_name", "unnamed").c_str(),
                    node_id);
            } else {
                ImGui::TextWrapped("%s",
                    JsonString(entry, "origin_node_name", "unobserved").c_str());
            }
            const std::string parameter = JsonString(entry, "parameter_name");
            if (!parameter.empty()) {
                ImGui::TextDisabled("%s", parameter.c_str());
            }

            ImGui::TableSetColumnIndex(2);
            const std::string shape = JsonArrayPreview(entry, "shape");
            if (shape.empty()) {
                ImGui::TextDisabled("unobserved");
            } else {
                ImGui::Text("[%s]", shape.c_str());
            }

            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%s", JsonString(entry, "dtype", "unobserved").c_str());

            ImGui::TableSetColumnIndex(4);
            if (JsonBool(entry, "runtime_backend_observed", false)) {
                ImGui::TextWrapped("%s / %s",
                    JsonString(entry, "backend", "unobserved").c_str(),
                    JsonString(entry, "device", "unobserved").c_str());
            } else {
                ImGui::TextDisabled("unobserved");
            }

            ImGui::TableSetColumnIndex(5);
            ImGui::Text("%s", FormatBytesCompact(static_cast<uint64_t>(
                JsonNumber(entry, "estimated_bytes"))).c_str());

            ImGui::TableSetColumnIndex(6);
            std::ostringstream consumers;
            if (JsonHas(entry, "consumers") &&
                entry.at("consumers").is_array()) {
                for (size_t i = 0; i < entry.at("consumers").size(); ++i) {
                    const auto& consumer = entry.at("consumers")[i];
                    if (i > 0) {
                        consumers << ", ";
                    }
                    consumers << JsonString(
                        consumer, "node_name", "unnamed");
                    const int consumer_id = static_cast<int>(
                        JsonNumber(consumer, "node_id", -1.0));
                    if (consumer_id >= 0) {
                        consumers << " (" << consumer_id << ")";
                    }
                }
            }
            if (consumers.str().empty()) {
                ImGui::TextDisabled("unobserved");
            } else {
                ImGui::TextWrapped("%s", consumers.str().c_str());
            }

            ImGui::TableSetColumnIndex(7);
            ImGui::TextDisabled("%s",
                JsonString(entry, "retention_state", "unobserved").c_str());
            if (JsonBool(entry, "host_read_observed", false)) {
                ImGui::TextDisabled("bounded debug read");
            }
        }
        ImGui::EndTable();
    }

    ImGui::EndChild();
}

// Read only this session's Local loss trace. Smoke batches and the live
// training dashboard can describe different partitions and different runs.
static bool DrawRiskBatch(const std::vector<DebugTraceRecord>& traces) {
    const auto loss = std::find_if(traces.begin(), traces.end(), [](const auto& trace) {
        return trace.phase == "Loss" && trace.role == DebugTraceRole::Loss &&
               JsonHas(trace.payload, "comparison_rows");
    });
    if (loss == traces.end()) return false;
    const auto& batch = loss->payload;
    const auto rows = JsonNumber(batch, "comparison_rows");
    const auto events = JsonNumber(batch, "event_count");
    const bool available = JsonBool(batch, "gradient_check_available", false);
    ImGui::TextColored(available ? DebuggerSuccess() : DebuggerMuted(), "%s",
                       available ? "Risk set available" : "Gradient check unavailable");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Each event is compared with rows still at risk, including tied times.\n"
                          "The selected row comes first. All peers come from its split.");
    if (JsonHas(batch, "selected_sample_index")) {
        if (ImGui::GetContentRegionAvail().x > 365.f) ImGui::SameLine(0.f, 18.f);
        ImGui::TextDisabled("Row %.0f   %s", JsonNumber(batch, "selected_sample_index"),
                            JsonString(batch, "selected_part").c_str());
    }
    if (ImGui::BeginTable("##riskCounts", 3, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        ImGui::TextDisabled("Rows");
        ImGui::Text("%.0f", rows);
        ImGui::TableNextColumn();
        ImGui::TextDisabled("Events");
        ImGui::Text("%.0f", events);
        ImGui::TableNextColumn();
        ImGui::TextDisabled("Censored");
        ImGui::Text("%.0f", rows - events);
        ImGui::EndTable();
    }
    if (!available) ImGui::TextWrapped("%s", JsonString(batch, "gradient_check_reason").c_str());
    ImGui::Separator();
    return true;
}

void StudioDebuggerPanel::RenderGradientHealth() {
    ImGui::Text("Gradient Health Dashboard");
    ImGui::BeginChild("StudioDebuggerGradientHealth", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    const auto summary = std::find_if(
        session_.traces.begin(), session_.traces.end(),
        [](const DebugTraceRecord& trace) {
            return trace.phase == "GradientHealth";
        });
    if (summary == session_.traces.end()) {
        ImGui::TextDisabled(
            "No per-layer gradient-health summary is stored for this run.");
        ImGui::TextDisabled(
            "Run Local Debug or Full Workflow with the rebuilt engine.");
        ImGui::EndChild();
        return;
    }

    const auto& payload = summary->payload;
    const bool risk = DrawRiskBatch(session_.traces);
    if (!risk) ImGui::TextDisabled("Status   %s", summary->status.c_str());
    ImGui::TextWrapped("%.0f layers   %.0f parameters   %.0f healthy   %.0f need attention   %.0f unobserved",
                       JsonNumber(payload, "layer_count"), JsonNumber(payload, "parameter_trace_count"),
                       JsonNumber(payload, "healthy_layer_count"), JsonNumber(payload, "attention_layer_count"),
                       JsonNumber(payload, "unobserved_layer_count"));
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
    ImGui::TextWrapped("%s", risk
        ? "Gradient L2 measures the data loss before penalties. Update L2 includes the optimizer step."
        : "One Local Debug step on the selected sample. BatchNorm running statistics are excluded.");
    ImGui::PopStyleColor();
    if (JsonBool(payload, "layers_truncated", false)) {
        ImGui::TextDisabled("Detail is bounded to %.0f of %.0f layers.",
                            JsonNumber(payload, "retained_layer_count"),
                            JsonNumber(payload, "layer_count"));
    }

    if (!JsonHas(payload, "layers") ||
        !payload.at("layers").is_array() ||
        payload.at("layers").empty()) {
        ImGui::Separator();
        ImGui::TextDisabled(
            "No per-parameter Local Debug gradient traces were observed.");
        ImGui::EndChild();
        return;
    }

    if (ImGui::BeginTable("StudioDebuggerGradientHealthTable",
                          9,
                          ImGuiTableFlags_BordersInnerV |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 260), std::max(970.f, ImGui::GetContentRegionAvail().x - 2.f))) {
        ImGui::TableSetupScrollFreeze(1, 1);
        ImGui::TableSetupColumn("Layer", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Health", ImGuiTableColumnFlags_WidthFixed, 115.0f);
        ImGui::TableSetupColumn("Coverage", ImGuiTableColumnFlags_WidthFixed, 105.0f);
        ImGui::TableSetupColumn("Parameter L2", ImGuiTableColumnFlags_WidthFixed, 94.0f);
        ImGui::TableSetupColumn("Gradient L2", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Grad / param", ImGuiTableColumnFlags_WidthFixed, 94.0f);
        ImGui::TableSetupColumn("Update L2", ImGuiTableColumnFlags_WidthFixed, 88.0f);
        ImGui::TableSetupColumn("Update / param", ImGuiTableColumnFlags_WidthFixed, 104.0f);
        ImGui::TableSetupColumn("Explanation", ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableHeadersRow();

        for (const auto& row : payload.at("layers")) {
            if (!row.is_object()) {
                continue;
            }
            ImGui::TableNextRow();
            const std::string status = JsonString(row, "status", "unobserved");
            const bool non_finite = status == "non_finite";
            const bool healthy = status == "healthy";
            const bool unobserved = status == "unobserved" ||
                status == "partial_evidence";
            const ImVec4 status_color = healthy
                ? DebuggerSuccess()
                : (non_finite
                    ? DebuggerDanger()
                    : (unobserved
                        ? DebuggerMuted()
                        : DebuggerWarning()));

            ImGui::TableSetColumnIndex(0);
            const int node_id = static_cast<int>(
                JsonNumber(row, "node_id", -1.0));
            const std::string node_name = JsonString(
                row, "node_name", "unresolved layer");
            if (node_id >= 0) {
                ImGui::TextWrapped("%s (%d)", node_name.c_str(), node_id);
            } else {
                ImGui::TextWrapped("%s", node_name.c_str());
            }

            ImGui::TableSetColumnIndex(1);
            auto label = status;
            std::replace(label.begin(), label.end(), '_', ' ');
            if (!label.empty()) label.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(label.front())));
            ImGui::PushStyleColor(ImGuiCol_Text, status_color);
            ImGui::TextWrapped("%s", label.c_str());
            ImGui::PopStyleColor();

            ImGui::TableSetColumnIndex(2);
            ImGui::Text("g %.0f / p %.0f",
                        JsonNumber(row, "gradient_tensor_count"),
                        JsonNumber(row, "parameter_tensor_count"));
            ImGui::TextDisabled("u %.0f / p %.0f",
                        JsonNumber(row, "update_observation_count"),
                        JsonNumber(row, "parameter_tensor_count"));

            auto render_metric = [&row](const char* observed_key,
                                        const char* complete_key,
                                        const char* value_key) {
                if (!JsonHas(row, value_key) ||
                    !JsonBool(row, observed_key, false)) {
                    ImGui::TextDisabled("unobserved");
                } else {
                    ImGui::Text("%.4e", JsonNumber(row, value_key));
                    if (!JsonBool(row, complete_key, false)) {
                        ImGui::TextDisabled("partial evidence");
                    }
                }
            };

            ImGui::TableSetColumnIndex(3);
            render_metric("parameter_norm_complete", "parameter_norm_complete",
                          "parameter_l2_norm");
            ImGui::TableSetColumnIndex(4);
            render_metric("gradient_norm_complete", "gradient_norm_complete",
                          "gradient_l2_norm");
            ImGui::TableSetColumnIndex(5);
            render_metric("grad_parameter_ratio_observed",
                          "grad_parameter_ratio_complete",
                          "grad_parameter_ratio");
            ImGui::TableSetColumnIndex(6);
            render_metric("update_norm_complete", "update_norm_complete",
                          "update_l2_norm");
            ImGui::TableSetColumnIndex(7);
            render_metric("update_parameter_ratio_observed",
                          "update_parameter_ratio_complete",
                          "update_parameter_ratio");

            ImGui::TableSetColumnIndex(8);
            if (JsonBool(row, "has_nan", false)) {
                ImGui::TextColored(status_color, "NaN gradient observed");
            } else if (JsonBool(row, "has_inf", false)) {
                ImGui::TextColored(status_color, "Inf gradient observed");
            } else if (JsonNumber(row, "missing_gradient_count") > 0.0) {
                ImGui::TextColored(status_color, "%.0f missing gradient(s)",
                    JsonNumber(row, "missing_gradient_count"));
                if (JsonHas(row, "missing_gradient_explanations") &&
                    row.at("missing_gradient_explanations").is_array() &&
                    !row.at("missing_gradient_explanations").empty()) {
                    const auto& reason =
                        row.at("missing_gradient_explanations").front();
                    ImGui::TextWrapped("%s: %s",
                        JsonString(reason, "parameter_name").c_str(),
                        JsonString(reason, "reason").c_str());
                }
            } else if (!JsonString(row, "gradient_check_reason").empty()) {
                ImGui::TextWrapped("%s", JsonString(row, "gradient_check_reason").c_str());
            } else if (risk && status == "zero_gradient") {
                ImGui::TextWrapped("Zero data gradient. Check input variation and the loss path.");
            } else if (risk && healthy && JsonNumber(row, "score_shift_count") > 0) {
                ImGui::TextWrapped("A shared bias shifts every risk score equally. Its gradient can be zero.");
            } else if (JsonBool(row, "all_observed_gradients_zero", false)) {
                ImGui::TextColored(status_color, "All gradients are zero");
            } else if (JsonBool(row, "some_gradients_zero", false)) {
                ImGui::TextColored(status_color, "%.0f gradient(s) are zero",
                    JsonNumber(row, "zero_gradient_count"));
            } else if (JsonBool(row, "zero_update_observed", false)) {
                ImGui::TextColored(status_color, "Optimizer update is zero");
            } else if (status == "partial_evidence") {
                ImGui::TextDisabled(
                    "Some norm or optimizer-update evidence is unobserved");
            } else {
                ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
                ImGui::TextWrapped("No issue detected in this step");
                ImGui::PopStyleColor();
            }
            if (JsonNumber(row, "penalty_update_count") > 0) {
                ImGui::TextWrapped("Penalty-only updates on %.0f parameter tensors.",
                                   JsonNumber(row, "penalty_update_count"));
            }
        }
        ImGui::EndTable();
    }

    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderLossMetricExplainer() {
    ImGui::Text("Loss and Metric Explainer");
    ImGui::BeginChild("StudioDebuggerLossMetricExplainer", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    const auto summary = std::find_if(
        session_.traces.begin(), session_.traces.end(),
        [](const DebugTraceRecord& trace) {
            return trace.phase == "LossMetricExplanation";
        });
    if (summary == session_.traces.end()) {
        ImGui::TextDisabled(
            "No loss/metric explanation is stored for this run.");
        ImGui::TextDisabled(
            "Run Local Debug or Full Workflow with the rebuilt engine.");
        ImGui::EndChild();
        return;
    }

    const auto& payload = summary->payload;
    const bool risk = DrawRiskBatch(session_.traces);
    if (!risk) ImGui::TextDisabled("Status   %s", summary->status.c_str());
    ImGui::TextWrapped("%.0f entries   Selected loss node #%d", JsonNumber(payload, "row_count"), summary->node_id);
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
    ImGui::TextWrapped("%s", risk
        ? "One log risk per row. Targets contain duration and event. The first dimension counts rows."
        : "Actual shapes come from Local Debug. Configured metric nodes describe settings.");
    ImGui::PopStyleColor();
    if (JsonBool(payload, "rows_truncated", false)) {
        ImGui::TextDisabled("Detail is bounded to %.0f of %.0f rows.",
                            JsonNumber(payload, "retained_row_count"),
                            JsonNumber(payload, "row_count"));
    }

    if (!JsonHas(payload, "rows") || !payload.at("rows").is_array() ||
        payload.at("rows").empty()) {
        ImGui::TextDisabled("No loss or metric evidence was retained.");
        ImGui::EndChild();
        return;
    }

    if (risk) {
        const auto& loss = payload.at("rows").front();
        if (JsonBool(loss, "shape_compatibility_observed")) {
            const bool compatible = JsonBool(loss, "shapes_compatible");
            ImGui::TextColored(compatible ? DebuggerSuccess() : DebuggerDanger(), "%s",
                               compatible ? "Compatible shapes" : "Shape mismatch");
            if (ImGui::GetContentRegionAvail().x > 420.f) ImGui::SameLine(0.f, 18.f);
            ImGui::TextWrapped("Scores %s   Targets %s", JsonString(loss, "actual_prediction_shape").c_str(),
                               JsonString(loss, "actual_target_shape").c_str());
        }
    }
    if (ImGui::BeginTable("StudioDebuggerLossMetricTable", 7,
                          ImGuiTableFlags_BordersInnerV |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 270), std::max(880.f, ImGui::GetContentRegionAvail().x - 2.f))) {
        ImGui::TableSetupScrollFreeze(1, 1);
        ImGui::TableSetupColumn("Loss / metric",
            ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Evidence",
            ImGuiTableColumnFlags_WidthFixed, 120.0f);
        ImGui::TableSetupColumn("Expected shapes",
            ImGuiTableColumnFlags_WidthFixed, 145.0f);
        ImGui::TableSetupColumn("Actual shapes",
            ImGuiTableColumnFlags_WidthFixed, 145.0f);
        ImGui::TableSetupColumn(risk ? "Targets" : "Classes",
            ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableSetupColumn("Settings",
            ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Why it may mislead",
            ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableHeadersRow();

        for (const auto& row : payload.at("rows")) {
            if (!row.is_object()) {
                continue;
            }
            ImGui::TableNextRow();
            const int node_id = static_cast<int>(
                JsonNumber(row, "node_id", -1.0));

            ImGui::TableSetColumnIndex(0);
            ImGui::TextWrapped("%s", JsonString(
                row, "node_name", "unnamed").c_str());
            ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
            ImGui::TextWrapped("%s%s", JsonString(row, "node_type", "unknown").c_str(),
                               node_id >= 0 ? ("  [" + std::to_string(node_id) + "]").c_str() : "");
            ImGui::PopStyleColor();

            ImGui::TableSetColumnIndex(1);
            const auto readable = [](std::string text) {
                std::replace(text.begin(), text.end(), '_', ' ');
                if (!text.empty()) text.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(text.front())));
                return text;
            };
            ImGui::TextWrapped("%s", readable(JsonString(row, "evidence_state", "unobserved")).c_str());
            ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
            ImGui::TextWrapped("%s", readable(JsonString(row, "source", "unknown")).c_str());
            ImGui::PopStyleColor();

            auto shape_text = [&row](const char* key) {
                return JsonHas(row, key) ? row.at(key).dump() : std::string("unobserved");
            };
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("pred %s", shape_text(
                "expected_prediction_shape").c_str());
            ImGui::Text("target %s", shape_text(
                "expected_target_shape").c_str());

            ImGui::TableSetColumnIndex(3);
            ImGui::Text("pred %s", shape_text(
                "actual_prediction_shape").c_str());
            ImGui::Text("target %s", shape_text(
                "actual_target_shape").c_str());
            if (JsonBool(row, "shape_compatibility_observed", false)) {
                const bool compatible = JsonBool(
                    row, "shapes_compatible", false);
                ImGui::TextColored(
                    compatible
                        ? DebuggerSuccess()
                        : DebuggerDanger(),
                    "%s", compatible ? "compatible" : "mismatch");
            }

            ImGui::TableSetColumnIndex(4);
            if (risk && JsonString(row, "kind") == "loss" && JsonBool(row, "selected_for_training")) {
                ImGui::TextUnformatted("Duration\nEvent");
            } else if (JsonHas(row, "class_count")) {
                ImGui::Text("%.0f", JsonNumber(row, "class_count"));
            } else {
                ImGui::TextDisabled("n/a");
            }

            ImGui::TableSetColumnIndex(5);
            if (JsonHas(row, "reduction")) {
                ImGui::Text("reduction %s", JsonString(
                    row, "reduction").c_str());
            }
            if (JsonBool(row, "ignore_index_applicable", false)) {
                ImGui::Text("ignore index %.0f", JsonNumber(
                    row, "ignore_index"));
            }
            if (JsonBool(row, "label_smoothing_applicable", false)) {
                ImGui::Text("label smoothing %.4g", JsonNumber(
                    row, "label_smoothing"));
            }
            if (JsonBool(row, "class_weights_applicable", false)) {
                ImGui::TextWrapped("%s",
                    DebugLossMetricExplainer::DescribeClassWeights(row).c_str());
            }
            if (JsonBool(row, "pos_weight_applicable", false)) {
                ImGui::Text("pos weight %.4g", JsonNumber(row, "pos_weight"));
            }
            if (JsonBool(row, "threshold_applicable", false)) {
                ImGui::Text("threshold %.4g (%s)",
                    JsonNumber(row, "threshold"),
                    JsonString(row, "threshold_space", "value").c_str());
            } else if (JsonHas(row, "threshold_configured")) {
                ImGui::Text("threshold %s (configured)", JsonString(
                    row, "threshold_configured").c_str());
            }
            if (JsonBool(row, "top_k_applicable", false)) {
                ImGui::Text("top-k %.0f", JsonNumber(row, "top_k"));
            } else if (JsonHas(row, "top_k_configured")) {
                ImGui::Text("top-k %s (configured)", JsonString(
                    row, "top_k_configured").c_str());
            }
            if (JsonHas(row, "metrics")) {
                const auto& metrics = row.at("metrics");
                const auto label = metrics.is_array() ? JsonArrayPreview(row, "metrics", metrics.size()) :
                                                       JsonString(row, "metrics");
                if (risk && metrics.is_array() && metrics.size() == 1 && metrics.front() == "c_index")
                    ImGui::TextUnformatted("C-index");
                else
                    ImGui::TextWrapped("Metrics  %s", label.empty() ? "None" : label.c_str());
            }

            ImGui::TableSetColumnIndex(6);
            if (JsonHas(row, "why_misleading") &&
                row.at("why_misleading").is_array() &&
                !row.at("why_misleading").empty()) {
                for (const auto& note : row.at("why_misleading")) {
                    if (note.is_string()) {
                        ImGui::TextWrapped("%s", note.get_ref<const std::string&>().c_str());
                        ImGui::Spacing();
                    }
                }
            } else {
                ImGui::TextDisabled("No caution recorded.");
            }
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderBatchInspector() {
    ImGui::BeginChild("StudioDebuggerBatchInspector");
    std::vector<const DebugTraceRecord*> batches;
    for (const auto& trace : session_.traces)
        if (trace.phase == "SmokeRun.BatchInput" || trace.phase == "DataPipeline.BatchInput") batches.push_back(&trace);
    const auto pipeline = std::find_if(session_.steps.begin(), session_.steps.end(),
        [](const auto& step) { return step.id == "pipeline"; });
    if (pipeline != session_.steps.end()) {
        const auto failure = std::find_if(session_.traces.begin(), session_.traces.end(),
            [](const auto& t) { return t.phase == "DataPipeline" && t.status == "failed"; });
        const bool done = pipeline->state == StudioDebuggerStepState::Passed;
        const auto failed = failure == session_.traces.end() ? std::string{} : JsonString(failure->payload, "stage");
        bool reached = done || !failed.empty();
        ImGui::TextUnformatted("Data Pipeline Check");
        for (const char* stage : {"Read and split", "Decode and transform", "Build batch"}) {
            const bool error = failed == stage;
            ImGui::PushTextWrapPos(0.f);
            ImGui::TextColored(error ? DebuggerDanger() : reached ? DebuggerSuccess() : DebuggerMuted(),
                               "%s    %s", error ? "Failed" : reached ? "Passed" : "Not run", stage);
            ImGui::PopTextWrapPos();
            if (error) reached = false;
        }
        ImGui::TextWrapped("%s", pipeline->detail.c_str());
        if (failure != session_.traces.end() && failure->node_id >= 0 && ui::LinkButton("Inspect Data Input")) {
            SelectGraphNode(failure->node_id);
            show_inspector_ = true;
            compact_pane_ = CompactPane::Inspector;
        }
        if (batches.empty()) {
            ImGui::EndChild();
            return;
        }
    }
    if (batches.empty()) {
        ImGui::TextWrapped("No Train batch was captured. Run Data Pipeline Check on images or use Smoke Run.");
        ImGui::EndChild();
        return;
    }
    smoke_batch_ = std::clamp(smoke_batch_, 1, static_cast<int>(batches.size()));
    const auto label = [&](int i) {
        return "Batch " + std::to_string(i) + " of " + std::to_string(batches.size()) + "    " +
            std::to_string(static_cast<int>(JsonNumber(batches[i-1]->payload, "samples"))) + " samples";
    };
    ImGui::SetNextItemWidth(std::min(265.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##trainBatch", label(smoke_batch_).c_str())) {
        for (int i = 1; i <= static_cast<int>(batches.size()); ++i)
            if (ImGui::Selectable(label(i).c_str(), i == smoke_batch_)) smoke_batch_ = i;
        ImGui::EndCombo();
    }
    const auto& batch = *batches[smoke_batch_-1];
    ImGui::TextWrapped("Input    %s     Target    %s", FormatShape(batch.input_shape).c_str(),
                       FormatShape(batch.output_shape).c_str());
    if (batch.phase == "DataPipeline.BatchInput") {
        ImGui::TextWrapped("Train batch prepared. No model or optimizer was run.");
    } else {
        ImGui::TextDisabled("Host time");
        ImGui::TextWrapped("Batch preparation    %.2f ms", batch.duration_ms);
        for (const auto& trace : session_.traces) {
            if (trace.phase != "SmokeRun.Loss" && trace.phase != "SmokeRun.Backward") continue;
            if (JsonNumber(trace.payload, "batch") != smoke_batch_) continue;
            if (trace.phase == "SmokeRun.Loss") {
                ImGui::TextWrapped("Forward    %.2f ms", JsonNumber(trace.payload, "forward_duration_ms"));
                ImGui::TextWrapped("Loss    %.2f ms    %s", trace.duration_ms, trace.status.c_str());
                if (trace.payload.contains("loss") && trace.payload["loss"].is_number())
                    ImGui::TextWrapped("Batch loss    %.6g", JsonNumber(trace.payload, "loss"));
            } else {
                ImGui::TextWrapped("Backward    %.2f ms    %s", trace.duration_ms, trace.status.c_str());
                ImGui::TextWrapped("%.0f gradients    %.0f zero    Max norm %.5g",
                    JsonNumber(trace.payload, "gradient_tensor_count"), JsonNumber(trace.payload, "zero_gradient_tensor_count"),
                    JsonNumber(trace.payload, "max_gradient_l2_norm"));
                if (trace.payload.contains("optimizer_step_duration_ms"))
                    ImGui::TextWrapped("Optimizer    %.2f ms", JsonNumber(trace.payload, "optimizer_step_duration_ms"));
                else ImGui::TextDisabled("Optimizer timing unavailable");
            }
        }
    }
    if (JsonBool(batch.payload, "batch_inspector", false)) RenderBatchInspection(batch, false);
    else ImGui::TextWrapped("Individual row details are collected for the first batch only.");
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderModelConstructionTrace() {
    ImGui::Text("Model Construction Trace");
    ImGui::BeginChild("StudioDebuggerModelConstruction", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    std::vector<const DebugTraceRecord*> rows;
    rows.reserve(session_.traces.size());
    size_t created_count = 0;
    size_t skipped_count = 0;
    size_t attention_count = 0;
    for (const auto& trace : session_.traces) {
        if (trace.phase != "BuildModel") continue;
        rows.push_back(&trace);
        if (JsonBool(trace.payload, "module_created", false)) {
            ++created_count;
        } else {
            ++skipped_count;
        }
        if (trace.status != "ok" || !trace.issues.empty()) {
            ++attention_count;
        }
    }

    if (rows.empty()) {
        ImGui::TextDisabled(
            "No exact model-construction provenance is stored for this run.");
        ImGui::TextDisabled(
            "Run Local Debug or Full Workflow with a buildable model graph.");
        ImGui::EndChild();
        return;
    }

    ImGui::Text("Compiled layers: %zu  modules created: %zu  skipped: %zu",
                rows.size(), created_count, skipped_count);
    ImGui::SameLine(470.0f);
    ImGui::TextDisabled("attention: %zu", attention_count);
    ImGui::TextDisabled(
        "Exact ModelBuilder provenance; backend execution is not inferred here.");

    if (ImGui::BeginTable("StudioDebuggerModelConstructionTable", 7,
                          ImGuiTableFlags_BordersInnerV |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollY |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 355))) {
        ImGui::TableSetupColumn("Graph node",
            ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableSetupColumn("Compiled",
            ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableSetupColumn("Engine module",
            ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Inferred shape",
            ImGuiTableColumnFlags_WidthFixed, 135.0f);
        ImGui::TableSetupColumn("Trainable parameters",
            ImGuiTableColumnFlags_WidthFixed, 125.0f);
        ImGui::TableSetupColumn("Configuration",
            ImGuiTableColumnFlags_WidthStretch, 1.5f);
        ImGui::TableSetupColumn("Result",
            ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableHeadersRow();

        for (const auto* trace : rows) {
            const auto& payload = trace->payload;
            const bool created = JsonBool(payload, "module_created", false);
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            ImGui::TextWrapped("%s", trace->node_name.c_str());
            if (trace->node_id >= 0) {
                ImGui::TextDisabled("node %d", trace->node_id);
            } else {
                ImGui::TextDisabled("node unbound");
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%.0f", JsonNumber(
                payload, "compiled_layer_index"));

            ImGui::TableSetColumnIndex(2);
            if (created) {
                ImGui::TextWrapped("%s", JsonString(
                    payload, "module_name", "unnamed").c_str());
                ImGui::TextDisabled("module %.0f", JsonNumber(
                    payload, "module_index"));
            } else {
                ImGui::TextDisabled("not created");
            }

            ImGui::TableSetColumnIndex(3);
            ImGui::Text("[%s] -> [%s]",
                FormatShape(trace->input_shape).c_str(),
                FormatShape(trace->output_shape).c_str());

            ImGui::TableSetColumnIndex(4);
            if (JsonBool(payload, "parameter_summary_available", false)) {
                ImGui::Text("%.0f elements", JsonNumber(
                    payload, "parameter_numel"));
                ImGui::TextDisabled("%.0f tensors", JsonNumber(
                    payload, "parameter_tensor_count"));
                if (JsonNumber(payload, "state_tensor_count") > 0) {
                    ImGui::TextDisabled("+ %.0f state (not trained)", JsonNumber(
                        payload, "state_numel"));
                }
                if (JsonBool(payload, "parameter_numel_overflow", false)) {
                    ImGui::TextColored(DebuggerDanger(),
                                       "count overflow");
                }
            } else {
                ImGui::TextDisabled("unavailable");
            }

            ImGui::TableSetColumnIndex(5);
            const std::string config = JsonObjectPreview(
                payload, "configured_parameters");
            if (config.empty()) {
                ImGui::TextDisabled("defaults / none");
            } else {
                ImGui::TextWrapped("%s", config.c_str());
            }

            ImGui::TableSetColumnIndex(6);
            const ImVec4 status_color = trace->status == "ok"
                ? DebuggerSuccess()
                : DebuggerWarning();
            ImGui::TextColored(status_color, "%s", trace->status.c_str());
            if (!trace->issues.empty()) {
                ImGui::TextWrapped("%s", trace->issues.front().message.c_str());
            } else if (!created) {
                ImGui::TextDisabled("compiled layer was skipped");
            } else {
                ImGui::TextDisabled("constructed");
            }
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderShapeProphecyTrace() {
    ImGui::TextColored(DebuggerBright(), "Predicted and recorded shapes");
    ImGui::BeginChild("StudioDebuggerShapeProphecy", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    std::vector<const DebugTraceRecord*> rows;
    rows.reserve(session_.traces.size());
    size_t mismatch_count = 0;
    const DebugTraceRecord* first_divergence = nullptr;
    for (const auto& trace : session_.traces) {
        const bool is_forward_comparison =
            trace.phase == "Forward" &&
            (JsonHas(trace.payload, "predicted_input_shape") ||
             JsonHas(trace.payload, "predicted_shape"));
        if (!is_forward_comparison) continue;

        rows.push_back(&trace);
        const bool mismatch = trace.status == "shape_mismatch" ||
            !JsonBool(trace.payload, "all_shapes_match", true);
        if (!mismatch) continue;

        ++mismatch_count;
        if (JsonBool(trace.payload, "is_first_shape_mismatch", false)) {
            first_divergence = &trace;
        } else if (!first_divergence) {
            // Compatibility for older persisted runs without the explicit
            // first-divergence marker. Trace order is canonical forward order.
            first_divergence = &trace;
        }
    }

    if (rows.empty()) {
        ImGui::TextDisabled(
            "No runtime shape comparison is stored for this run.");
        ImGui::TextDisabled(
            "Run Local Debug or Full Workflow with a buildable model graph.");
        ImGui::EndChild();
        return;
    }

    ImGui::TextColored(DebuggerSuccess(), "%zu matched", rows.size() - mismatch_count);
    ImGui::SameLine();
    ImGui::TextColored(mismatch_count ? DebuggerWarning() : DebuggerMuted(), "%zu diverged", mismatch_count);
    ImGui::TextWrapped("A match can show different axis orders. Image traces accept the batch axis first or last.");
    if (first_divergence) {
        if (first_divergence->node_id >= 0) {
            ImGui::TextColored(
                DebuggerWarning(),
                "First divergence: %s  node %d",
                first_divergence->node_name.c_str(),
                first_divergence->node_id);
        } else {
            ImGui::TextColored(
                DebuggerWarning(),
                "First divergence: %s  node unbound",
                first_divergence->node_name.c_str());
        }
    } else {
        ImGui::TextColored(DebuggerSuccess(),
                           "No shape divergence observed.");
    }
    ImGui::TextDisabled(
        "Compiler predictions compared with Local Debug runtime tensors.");

    const auto shape_text = [](const nlohmann::json& payload,
                               const char* key,
                               const std::vector<size_t>& fallback) {
        if (JsonHas(payload, key) && payload.at(key).is_array() &&
            !payload.at(key).empty()) {
            return std::string("[") + JsonArrayPreview(payload, key) + "]";
        }
        if (!fallback.empty()) {
            return StudioDebuggerPanel::FormatShape(fallback);
        }
        return std::string("unavailable");
    };

    if (ImGui::BeginTable("StudioDebuggerShapeProphecyTable", 6,
                          ImGuiTableFlags_BordersInnerV |
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollY |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 340))) {
        ImGui::TableSetupColumn("Graph node",
            ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Input: predicted / actual",
            ImGuiTableColumnFlags_WidthStretch, 1.5f);
        ImGui::TableSetupColumn("Output: predicted / actual",
            ImGuiTableColumnFlags_WidthStretch, 1.5f);
        ImGui::TableSetupColumn("Result",
            ImGuiTableColumnFlags_WidthStretch, 1.1f);
        ImGui::TableSetupColumn("Mismatch source",
            ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Recovery hint",
            ImGuiTableColumnFlags_WidthStretch, 1.8f);
        ImGui::TableHeadersRow();

        for (const auto* trace : rows) {
            const auto& payload = trace->payload;
            const bool mismatch = trace->status == "shape_mismatch" ||
                !JsonBool(payload, "all_shapes_match", true);
            const bool first = trace == first_divergence;
            const std::string mismatch_kind = JsonString(
                payload, "shape_mismatch_kind", mismatch ? "unknown" : "none");

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextWrapped("%s", trace->node_name.c_str());
            if (trace->node_id >= 0) {
                ImGui::TextDisabled("node %d", trace->node_id);
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s",
                shape_text(payload, "predicted_input_shape", {}).c_str());
            ImGui::TextDisabled("actual %s",
                shape_text(payload, "actual_input_shape",
                           trace->input_shape).c_str());

            ImGui::TableSetColumnIndex(2);
            ImGui::TextWrapped("%s",
                shape_text(payload, "predicted_shape", {}).c_str());
            ImGui::TextDisabled("actual %s",
                shape_text(payload, "actual_shape",
                           trace->output_shape).c_str());

            ImGui::TableSetColumnIndex(3);
            if (mismatch) {
                ImGui::TextColored(DebuggerWarning(),
                                   "%s", mismatch_kind.c_str());
                if (first) {
                    ImGui::TextColored(DebuggerWarning(),
                                       "first divergence");
                }
            } else {
                ImGui::TextColored(DebuggerSuccess(),
                                   "match");
            }

            ImGui::TableSetColumnIndex(4);
            const int upstream_node_id = static_cast<int>(JsonNumber(
                payload, "upstream_node_id", -1.0));
            const std::string upstream_node_name = JsonString(
                payload, "upstream_node_name");
            if (!mismatch) {
                ImGui::TextDisabled("none");
            } else if (mismatch_kind == "output") {
                ImGui::TextWrapped("This node's output");
            } else if (upstream_node_id >= 0) {
                ImGui::TextWrapped("%s", upstream_node_name.empty()
                    ? "Upstream graph node" : upstream_node_name.c_str());
                ImGui::TextDisabled("node %d", upstream_node_id);
                if (mismatch_kind == "input_and_output") {
                    ImGui::TextDisabled("and this node's output");
                }
            } else {
                ImGui::TextWrapped("Model input");
                if (mismatch_kind == "input_and_output") {
                    ImGui::TextDisabled("and this node's output");
                }
            }

            ImGui::TableSetColumnIndex(5);
            const std::string suggested_fix = JsonString(
                payload, "suggested_fix");
            if (suggested_fix.empty()) {
                ImGui::TextDisabled(mismatch
                    ? "Inspect this node's shape contract."
                    : "No action required.");
            } else {
                ImGui::TextWrapped("%s", suggested_fix.c_str());
            }
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderBackendDecisionAudit() {
    static const char* const modes[] = {"Providers","Uploads","Host reads","Placement"};
    SubViewSelector("##backend",modes,4,&backend_view_);
    if (backend_view_ != 3) {
        const auto& t = session_.training_trace;
        const auto& groups = backend_view_ == 0 ? t.provider_groups :
                             backend_view_ == 1 ? t.host_upload_groups : t.arrayfire_host_sync_groups;
        ImGui::BeginChild("##backendGroups");
        ImGui::TextWrapped("Training run    %s", t.run_id.empty() ? "Unavailable" : t.run_id.c_str());
        if (groups.empty()) ImGui::TextWrapped("No observed operations retained for this source.");
        if (backend_view_ == 0)
            ImGui::TextWrapped("Unserved operations are reported once per operation and run.");
        for (size_t i=0; i<groups.size(); ++i) {
            const auto& g = groups[i];
            ImGui::PushID(static_cast<int>(i));
            const auto title = g.operation + "    " + g.category + "    (" + std::to_string(g.event_count) + ")";
            if (ImGui::CollapsingHeader(title.c_str(),i==0?ImGuiTreeNodeFlags_DefaultOpen:0)) {
                ImGui::TextWrapped("Reason    %s",g.reason.c_str());
                if (!g.layout.empty()) ImGui::TextWrapped("%s    %s",backend_view_?"Layout":"Device",g.layout.c_str());
                if (backend_view_) {
                    ImGui::TextWrapped("Transfer    %s",FormatBytesCompact(g.bytes).c_str());
                    if (!g.shape.empty()) ImGui::TextWrapped("%s    %s",g.dtype.c_str(),FormatShape(g.shape).c_str());
                }
            }
            ImGui::PopID();
        }
        ImGui::EndChild();
        return;
    }
    ImGui::TextWrapped("Compiler decisions    %s",session_.run_id.c_str());
    ImGui::BeginChild("StudioDebuggerBackendDecisionAudit", ImVec2(0, 0), false,
                      ImGuiWindowFlags_HorizontalScrollbar);

    const auto summary = std::find_if(
        session_.traces.begin(), session_.traces.end(),
        [](const DebugTraceRecord& trace) {
            return trace.phase == "BackendDecisionAudit";
        });
    if (summary == session_.traces.end()) {
        ImGui::TextDisabled(
            "No aggregate backend-decision audit is stored for this run.");
        ImGui::TextDisabled(
            "Run Preflight, Local Debug, or Full Workflow with the rebuilt engine.");
        ImGui::EndChild();
        return;
    }

    const auto& payload = summary->payload;
    ImGui::Text("Status: %s  placements %.0f  actual observed %.0f",
                summary->status.c_str(),
                JsonNumber(payload, "placement_count"),
                JsonNumber(payload, "actual_backend_observed_count"));
    SameLineIfFits(115.f);
    ImGui::TextDisabled("attention %.0f",
                        JsonNumber(payload, "attention_count"));

    if (JsonBool(payload, "linked_execution_context_available", false)) {
        ImGui::TextDisabled(
            "Linked context    %s    %s    residency %s",
            JsonString(payload, "linked_execution_scope", "unobserved").c_str(),
            JsonString(payload, "linked_effective_backend", "unobserved").c_str(),
            JsonString(payload, "linked_residency_verdict", "unobserved").c_str());
        ImGui::TextDisabled(
            "Linked context is run-level evidence and is not treated as a per-node actual backend.");
    } else {
        ImGui::TextDisabled(
            "No linked execution context is available; placement remains intended execution only.");
    }
    if (JsonBool(payload, "rows_truncated", false)) {
        ImGui::TextDisabled("Detail is bounded to %.0f of %.0f placements.",
                            JsonNumber(payload, "retained_row_count"),
                            JsonNumber(payload, "placement_count"));
    }

    if (!JsonHas(payload, "rows") || !payload.at("rows").is_array() ||
        payload.at("rows").empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("No compiler placement entries were observed.");
        ImGui::EndChild();
        return;
    }

    if (ImGui::BeginTable("StudioDebuggerBackendDecisionAuditTable", 7,
                          ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable |
                          ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY |
                          ImGuiTableFlags_SizingStretchProp,
                          ImVec2(0, 285), 1100.f)) {
        ImGui::TableSetupColumn("Node",
            ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableSetupColumn("Intended",
            ImGuiTableColumnFlags_WidthFixed, 150.0f);
        ImGui::TableSetupColumn("Actual",
            ImGuiTableColumnFlags_WidthFixed, 135.0f);
        ImGui::TableSetupColumn("Fallback",
            ImGuiTableColumnFlags_WidthFixed, 135.0f);
        ImGui::TableSetupColumn("Timing / cost",
            ImGuiTableColumnFlags_WidthFixed, 125.0f);
        ImGui::TableSetupColumn("Decision reason",
            ImGuiTableColumnFlags_WidthStretch, 1.8f);
        ImGui::TableSetupColumn("Suggested fix",
            ImGuiTableColumnFlags_WidthStretch, 1.7f);
        ImGui::TableHeadersRow();

        for (const auto& row : payload.at("rows")) {
            if (!row.is_object()) {
                continue;
            }
            ImGui::TableNextRow();
            const bool needs_attention = JsonBool(
                row, "needs_attention", false);
            const bool actual_observed = JsonBool(
                row, "actual_backend_observed", false);

            ImGui::TableSetColumnIndex(0);
            const int node_id = static_cast<int>(
                JsonNumber(row, "node_id", -1.0));
            ImGui::TextWrapped("%s%s",
                JsonString(row, "node_name", "unnamed").c_str(),
                node_id >= 0
                    ? ("  [" + std::to_string(node_id) + "]").c_str()
                    : "");
            ImGui::TextDisabled("%s", JsonString(
                row, "node_type", "unknown").c_str());

            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", JsonString(
                row, "intended_backend", "unobserved").c_str());
            ImGui::TextDisabled("requested %s", JsonString(
                row, "requested_backend", "auto").c_str());
            ImGui::TextDisabled("status %s", JsonString(
                row, "placement_status", "Unknown").c_str());

            ImGui::TableSetColumnIndex(2);
            if (actual_observed) {
                ImGui::TextColored(DebuggerSuccess(),
                    "%s", JsonString(row, "actual_backend").c_str());
                ImGui::TextDisabled("%s", JsonString(
                    row, "actual_evidence_phase", "same-run trace").c_str());
            } else {
                ImGui::TextDisabled("unobserved");
                ImGui::TextDisabled("no same-run node fact");
            }

            ImGui::TableSetColumnIndex(3);
            if (JsonBool(row, "fallback_possible", false)) {
                ImGui::TextDisabled("possible");
            } else {
                ImGui::TextDisabled("not declared");
            }
            const std::string fallback_target = JsonString(
                row, "fallback_target");
            if (!fallback_target.empty()) {
                ImGui::TextDisabled("target %s", fallback_target.c_str());
            }

            ImGui::TableSetColumnIndex(4);
            if (JsonBool(row, "observed_duration_available", false)) {
                ImGui::Text("%.3f ms", JsonNumber(
                    row, "observed_duration_ms"));
                ImGui::TextDisabled("same-run timing");
            } else {
                ImGui::TextDisabled("timing unobserved");
            }
            ImGui::TextDisabled("cost unavailable");

            ImGui::TableSetColumnIndex(5);
            const ImVec4 reason_color = needs_attention
                ? DebuggerWarning()
                : DebuggerText();
            ImGui::TextColored(reason_color, "%s", JsonString(
                row, "reason_code", "unclassified").c_str());
            const std::string unsupported_reason = JsonString(
                row, "unsupported_reason");
            if (!unsupported_reason.empty()) {
                ImGui::TextWrapped("unsupported: %s",
                    unsupported_reason.c_str());
            } else {
                ImGui::TextWrapped("%s", JsonString(
                    row, "explanation", "No explanation recorded.").c_str());
            }

            ImGui::TableSetColumnIndex(6);
            const std::string suggested_fix = JsonString(
                row, "suggested_fix");
            if (suggested_fix.empty()) {
                ImGui::TextDisabled("No action recorded.");
            } else {
                ImGui::TextWrapped("%s", suggested_fix.c_str());
            }
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderLayerTimingBreakdown(const TrainingTraceSummary& trace) {
    std::vector<LayerTimingRow> rows;
    rows.reserve(trace.recent_events.size());
    for (const auto& event : trace.recent_events) {
        if (auto row = ParseLayerTimingEvent(event)) {
            rows.push_back(*row);
        }
    }

    bool using_local_debug_samples = false;
    if (rows.empty() && session_.has_debug_result) {
        rows.reserve(session_.debug_result.layer_traces.size());
        for (const auto& layer : session_.debug_result.layer_traces) {
            LayerTimingRow row;
            row.direction = "Forward";
            row.layer = static_cast<int>(layer.compiled_layer_index);
            row.name = layer.name.empty() ? layer.module_name : layer.name;
            row.input_shape = FormatShape(layer.actual_input_shape);
            row.output_shape = FormatShape(layer.actual_shape);
            row.duration_ms = layer.forward_ms;
            rows.push_back(std::move(row));
        }
        using_local_debug_samples = !rows.empty();
    }

    ImGui::Spacing();
    ImGui::Text("Layer Timing");
    ImGui::BeginChild("StudioDebuggerLayerTiming", ImVec2(0, 190), false);
    if (rows.empty()) {
        ImGui::TextDisabled("Exact per-layer training timing is unavailable.");
        ImGui::TextWrapped(
            "The canonical training trace does not force per-layer accelerator "
            "synchronization. Run Local Debug for bounded synthetic forward "
            "host-wall samples; use the Runtime Timeline for real training-stage evidence.");
        ImGui::EndChild();
        return;
    }

    if (using_local_debug_samples) {
        ImGui::TextDisabled(
            "Local Debug synthetic forward samples (host wall clock; device kernel time unproven)."
        );
    } else {
        ImGui::TextDisabled("Canonical training layer events.");
    }

    std::sort(rows.begin(), rows.end(), [](const LayerTimingRow& a, const LayerTimingRow& b) {
        return a.duration_ms > b.duration_ms;
    });

    ImGui::Columns(6, "StudioDebuggerLayerTimingColumns", false);
    ImGui::Text("Stage"); ImGui::NextColumn();
    ImGui::Text("Layer"); ImGui::NextColumn();
    ImGui::Text("Name"); ImGui::NextColumn();
    ImGui::Text("Input"); ImGui::NextColumn();
    ImGui::Text("Output"); ImGui::NextColumn();
    ImGui::Text("ms"); ImGui::NextColumn();
    ImGui::Separator();

    const int limit = std::min<int>(static_cast<int>(rows.size()), 12);
    for (int i = 0; i < limit; ++i) {
        const auto& row = rows[i];
        const ImVec4 color = row.duration_ms >= 100.0f
            ? DebuggerWarning()
            : DebuggerText();
        ImGui::Text("%s", row.direction.c_str()); ImGui::NextColumn();
        ImGui::Text("%d", row.layer); ImGui::NextColumn();
        ImGui::Text("%s", row.name.c_str()); ImGui::NextColumn();
        ImGui::Text("%s", row.input_shape.c_str()); ImGui::NextColumn();
        ImGui::Text("%s", row.output_shape.c_str()); ImGui::NextColumn();
        ImGui::TextColored(color, "%.2f", row.duration_ms); ImGui::NextColumn();
    }
    ImGui::Columns(1);
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderTraceTimeline() {
    if (!session_.traces.empty()) {
        if (selected_trace_index_ >= static_cast<int>(session_.traces.size()) ||
            (selected_trace_index_ >= 0 &&
             !TraceMatchesWorkflowFilter(session_.traces[selected_trace_index_]))) {
            selected_trace_index_ = -1;
        }

        RenderTraceFilters();
        ImGui::BeginChild("StudioDebuggerUnifiedTraceTimeline", ImVec2(0, 0), false);
        int visible_count = 0;
        for (int i = 0; i < static_cast<int>(session_.traces.size()); ++i) {
            const auto& trace = session_.traces[i];
            if (!TraceMatchesWorkflowFilter(trace)) {
                continue;
            }
            ++visible_count;
            const bool selected = (selected_trace_index_ == i);
            std::string label = trace.phase + "  " +
                std::string(DebugTraceRoleName(trace.role)) + "  " +
                (trace.node_name.empty() ? "(graph)" : trace.node_name);
            if (trace.node_id >= 0) {
                label += "  [node " + std::to_string(trace.node_id) + "]";
            }
            label += "##trace_" + std::to_string(i);

            // Selecting a row inspects it; the canvas moves only on
            // "Show on canvas" in the inspector.
            ImGui::TextColored(DebuggerTraceStatusColor(trace.status), ICON_FA_CIRCLE);
            ImGui::SameLine(0.0f, 6.0f);
            if (ImGui::Selectable(label.c_str(), selected)) {
                canvas_node_title_.clear();
                selected_trace_index_ = i;
                selected_graph_node_ = trace.node_id;
                if (trace.phase == "Forward") MatchTraceLayer();
                else if (active_section_ == StudioDebuggerSection::Replay) replay_.missing = true;
            }

            ImGui::SameLine();
            ImGui::TextColored(TraceOutcomeColor(trace), "%s", TraceOutcomeLabel(trace).c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("%s | %s | %.2f ms",
                                TraceSourceLabel(trace).c_str(),
                                trace.status.c_str(),
                                trace.duration_ms);
        }
        if (visible_count == 0) {
            ImGui::TextDisabled("No traces match the active lens and filters.");
        }
        ImGui::EndChild();
        return;
    }

    const auto& traces = session_.debug_result.layer_traces;
    ImGui::BeginChild("StudioDebuggerTraceTimeline", ImVec2(0, 0), false);

    if (traces.empty()) {
        ImGui::TextDisabled("No layer traces captured.");
        ImGui::EndChild();
        return;
    }

    for (int i = 0; i < static_cast<int>(traces.size()); ++i) {
        const auto& trace = traces[i];
        bool selected = (selected_trace_index_ == i);

        std::string label = trace.name + "  " + FormatShape(trace.actual_shape);
        if (trace.node_id >= 0) {
            label += "  [node " + std::to_string(trace.node_id) + "]";
        }

        ImVec4 row_color = DebuggerText();
        if (trace.has_nan || trace.has_inf) {
            row_color = DebuggerDanger();
        } else if (trace.has_shape_mismatch()) {
            row_color = DebuggerWarning();
        } else {
            row_color = DebuggerSuccess();
        }

        ImGui::PushStyleColor(ImGuiCol_Text, row_color);
        if (ImGui::Selectable(label.c_str(), selected)) {
            canvas_node_title_.clear();
            selected_trace_index_ = i;
        }
        ImGui::PopStyleColor();

        ImGui::SameLine();
        ImGui::TextDisabled("%.2f ms", trace.forward_ms);
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::Text("%s", trace.name.c_str());
            ImGui::Text("Input predicted: %s",
                        FormatShape(trace.predicted_input_shape).c_str());
            ImGui::Text("Input actual: %s",
                        FormatShape(trace.actual_input_shape).c_str());
            ImGui::Text("Output predicted: %s",
                        FormatShape(trace.predicted_shape).c_str());
            ImGui::Text("Output actual: %s",
                        FormatShape(trace.actual_shape).c_str());
            ImGui::Text("Mismatch: %s",
                        ShapeMismatchKindName(trace.shape_mismatch));
            ImGui::EndTooltip();
        }
    }

    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderDiagnostics() {
    int& view=section_view_[static_cast<int>(active_section_)];
    const auto source=session_.run_id + "/" + std::to_string(view) + "/";
    if (!diagnostic_key_.starts_with(source)) {
        diagnostic_key_.clear();
        diagnostic_title_.clear();
        diagnostic_kind_=0;
        diagnostic_filter_[0]=0;
    }
    ImGui::BeginChild("##diagnostics");
    ImGui::TextColored(DebuggerBright(),view ? "Studio events" : "Error codes");
    ImGui::TextWrapped("Debug run    %s",session_.run_id.empty()?"No run selected":session_.run_id.c_str());
    ImGui::SetNextItemWidth(std::min(280.f,ImGui::GetContentRegionAvail().x));
    ImGui::InputTextWithHint("##find","Search messages, nodes or sources",diagnostic_filter_,sizeof(diagnostic_filter_));
    SameLineIfFits(160.f);
    ImGui::SetNextItemWidth(140.f);
    std::vector<const char*> options = view
        ? std::vector<const char*>{"All statuses", "failed", "blocked", "passed", "ready", "started"}
        : std::vector<const char*>{"All severities", "error", "warning", "info"};
    if (view) {
        for (const auto& event : session_.studio_events) {
            if (!event.status.empty() &&
                std::find(options.begin(), options.end(), event.status) == options.end()) {
                options.push_back(event.status.c_str());
            }
        }
    }
    if (diagnostic_kind_ >= static_cast<int>(options.size())) diagnostic_kind_ = 0;
    ImGui::Combo("##severity", &diagnostic_kind_, options.data(), static_cast<int>(options.size()));
    SameLineIfFits(72.f);
    if (ui::GhostButton("Clear")) { diagnostic_kind_=0; diagnostic_filter_[0]=0; }
    ImGui::Separator();
    int count=0, total=0;
    bool visible=false;
    auto row=[&](const std::string& name,const std::string& status,const std::string& message,
                 const std::string& context,int node) {
        const auto key=source+std::to_string(total++);
        const auto title=name+"    "+status;
        if (diagnostic_kind_ && status!=options[diagnostic_kind_]) return;
        if (!ContainsIgnoreCase(title+" "+message+" "+context,diagnostic_filter_)) return;
        ++count;
        ImGui::PushID(total);
        ImGui::PushStyleColor(ImGuiCol_Text,status=="warning" ? DebuggerWarning() :
            status=="error" || status=="failed" || status=="blocked" ? DebuggerDanger() : DebuggerInfo());
        const bool clicked=ImGui::Selectable(title.c_str(),key==diagnostic_key_);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s",title.c_str(),context.c_str());
        if (clicked || diagnostic_key_.empty() || diagnostic_key_==source) {
            diagnostic_key_=key;
            diagnostic_title_=title;
            diagnostic_body_=message;
            diagnostic_source_=context;
            diagnostic_node_=node;
        }
        visible |= key==diagnostic_key_;
        if (!message.empty()) ImGui::TextWrapped("%s",message.c_str());
        ImGui::Separator();
        ImGui::PopID();
    };
    if (view) {
        for (const auto& e:session_.studio_events)
            row(e.action,e.status,e.message,"Time    "+(e.timestamp.empty()?"Unknown":e.timestamp)+
                "\nRun    "+e.run_id+"\nGraph    "+std::to_string(e.graph_hash)+"\nSelection    "+
                (e.selected_node_id<0?"None":std::to_string(e.selected_node_id)),
                e.graph_hash==session_.graph_hash && e.run_id==session_.run_id ? e.selected_node_id : -1);
    } else for (const auto& record:session_.traces) {
        if (record.phase!="ErrorCodeTimeline" || !JsonBool(record.payload,"error_code_timeline",false)) continue;
        const auto entries=record.payload.find("entries");
        if (entries==record.payload.end() || !entries->is_array()) continue;
        for (const auto& e:*entries) {
            const auto run=JsonString(e,"source_run_id");
            const auto node=JsonString(e,"node_name");
            row(std::to_string(int(JsonNumber(e,"ordinal")))+"    "+JsonString(e,"code")+"    "+JsonString(e,"phase"),
                JsonString(e,"severity"),(node.empty()?"":node+"    ")+JsonString(e,"message"),
                JsonString(e,"symbolic_name")+"\nSource    "+JsonString(e,"source")+"\nRun    "+run+
                "\nSubsystem    "+JsonString(e,"subsystem")+"\nComponent    "+JsonString(e,"component"),
                run==session_.run_id ? int(JsonNumber(e,"node_id",-1)) : -1);
        }
        if (JsonBool(record.payload,"timeline_truncated",false))
            ImGui::TextColored(DebuggerWarning(),"Limited to %.0f records",JsonNumber(record.payload,"entry_limit"));
        break;
    }
    if (diagnostic_key_.empty()) diagnostic_key_=source;
    if (!total) ImGui::TextWrapped("No records captured for this view.");
    else ImGui::TextDisabled("%d of %d records",count,total);
    if (!visible && !diagnostic_title_.empty()) ImGui::TextWrapped("Selection hidden by filters.");
    if (!inspector_beside_workspace_) RenderEvidenceInspector();
    ImGui::EndChild();
}
void StudioDebuggerPanel::RenderTextPayloadInspector(const DebugTraceRecord& trace) {
    if (!IsPreprocessingTrace(trace) || trace.payload.empty()) {
        return;
    }

    const auto& payload = trace.payload;
    ImGui::Separator();
    ImGui::Text("Text preprocessing");

    if (JsonHas(payload, "dataset")) {
        ImGui::Text("Dataset: %s", JsonString(payload, "dataset").c_str());
    }
    if (JsonHas(payload, "sample_index")) {
        ImGui::Text("Sample index: %.0f", JsonNumber(payload, "sample_index"));
    }

    if (JsonHas(payload, "raw_text_preview")) {
        ImGui::Text("Raw text");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextWrapped("%s", JsonString(payload, "raw_text_preview").c_str());
        ImGui::PopTextWrapPos();
    }
    if (JsonHas(payload, "normalized_preview")) {
        ImGui::Text("Normalized / decoded");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextWrapped("%s", JsonString(payload, "normalized_preview").c_str());
        ImGui::PopTextWrapPos();
    }

    if (JsonHas(payload, "token_count")) {
        ImGui::Text("Token count: %.0f", JsonNumber(payload, "token_count"));
    }
    const std::string tokens = JsonArrayPreview(payload, "tokens_preview", 28);
    if (!tokens.empty()) {
        ImGui::Text("Tokens");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextWrapped("%s", tokens.c_str());
        ImGui::PopTextWrapPos();
    }

    if (JsonHas(payload, "vocab_size")) {
        ImGui::Text("Vocab size: %.0f", JsonNumber(payload, "vocab_size"));
    }
    if (JsonHas(payload, "vocab_file")) {
        const std::string vocab_file = JsonString(payload, "vocab_file");
        ImGui::Text("Vocab file: %s", vocab_file.empty() ? "(in-memory / generated)" : vocab_file.c_str());
    }
    if (JsonHas(payload, "vocab_hits") || JsonHas(payload, "vocab_misses")) {
        ImGui::Text("Vocab hits: %.0f  misses: %.0f",
                    JsonNumber(payload, "vocab_hits"),
                    JsonNumber(payload, "vocab_misses"));
    }
    if (JsonHas(payload, "unknown_token_count") || JsonHas(payload, "unknown_token_ratio")) {
        ImGui::Text("Unknown tokens: %.0f  ratio: %.2f%%",
                    JsonNumber(payload, "unknown_token_count"),
                    JsonNumber(payload, "unknown_token_ratio") * 100.0);
    }
    const std::string missing = JsonArrayPreview(payload, "missing_tokens_preview", 20);
    if (!missing.empty()) {
        ImGui::Text("Missing tokens");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextWrapped("%s", missing.c_str());
        ImGui::PopTextWrapPos();
    }
    const std::string token_ids = JsonArrayPreview(payload, "token_ids_preview", 48);
    if (!token_ids.empty()) {
        ImGui::Text("Token ids");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextWrapped("%s", token_ids.c_str());
        ImGui::PopTextWrapPos();
    }

    if (JsonHas(payload, "max_length") || JsonHas(payload, "final_sequence_length")) {
        ImGui::Text("Sequence length: %.0f / max %.0f",
                    JsonNumber(payload, "final_sequence_length"),
                    JsonNumber(payload, "max_length"));
    }
    if (JsonHas(payload, "pad_count") || JsonHas(payload, "pad_ratio")) {
        ImGui::Text("Padding: %.0f tokens  ratio: %.2f%%",
                    JsonNumber(payload, "pad_count"),
                    JsonNumber(payload, "pad_ratio") * 100.0);
    }
    if (JsonHas(payload, "padded") || JsonHas(payload, "truncated")) {
        const bool padded = JsonBool(payload, "padded");
        const bool truncated = JsonBool(payload, "truncated");
        ImVec4 trunc_color = truncated
            ? DebuggerWarning()
            : DebuggerSuccess();
        ImGui::Text("Padded: %s", padded ? "yes" : "no");
        ImGui::SameLine();
        ImGui::TextColored(trunc_color, "Truncated: %s", truncated ? "yes" : "no");
    }
    if (JsonHas(payload, "note")) {
        ImGui::TextWrapped("Note: %s", JsonString(payload, "note").c_str());
    }
}

void StudioDebuggerPanel::RenderTraceDiagnosis(const DebugTraceRecord& trace) {
    std::string meaning;
    std::string likely_cause;
    std::string next_adjustment;

    const auto& payload = trace.payload;

    if (trace.status == "shape_mismatch") {
        meaning = "The runtime tensor shape does not match the graph/compiler prediction.";
        likely_cause = "A layer parameter, preprocessing output length, recurrent direction setting, or graph connection is producing a different shape than expected.";
        next_adjustment = "Inspect the input/output shapes here, then check the upstream node and the layer configuration that consumes this tensor.";
    } else if (trace.phase == "GraphSnapshot") {
        meaning = "The debugger captured an immutable copy of the Studio graph at run start.";
        likely_cause = "This prevents later UI edits from being confused with the graph that produced this debug run.";
        next_adjustment = "Use this snapshot as the source of truth when comparing trace rows, run history, or future graph-node execution.";
    } else if (trace.phase == "Compile") {
        meaning = "Compile checks whether the Studio graph can be converted into an executable training configuration.";
        if (trace.status == "failed") {
            likely_cause = "The graph has invalid wiring, missing required parameters, incompatible layer settings, or a compiler exception.";
            next_adjustment = "Inspect compile issues first; do not run Local Debug or Smoke Run until compile passes.";
        } else {
            likely_cause = "The graph compiled into a training configuration.";
            next_adjustment = "Continue to Preflight to verify dataset and preprocessing readiness.";
        }
    } else if (trace.phase == "Preflight") {
        meaning = "Preflight checks cheap graph/data readiness before model execution.";
        if (trace.status == "blocked") {
            likely_cause = "A required dataset, vocabulary, shape, label/loss setting, or preprocessing setting is not ready.";
            next_adjustment = "Fix the listed preflight issues before running Smoke Run or full training.";
        } else {
            likely_cause = "The graph and data path passed the lightweight readiness checks.";
            next_adjustment = "Run Smoke Run for real-data validation before long training.";
        }
    } else if (trace.status == "nan" || trace.status == "failed") {
        meaning = "This trace reached an invalid or failed execution state.";
        likely_cause = "The model may have non-finite values, invalid labels, an unsupported runtime path, or a backend exception.";
        next_adjustment = "Check the payload, loss trace, and Runtime lens before running a long training job again.";
    } else if (trace.status == "zero") {
        meaning = "A gradient trace reported zero gradient.";
        likely_cause = "The parameter may be disconnected, saturated by an activation, blocked by the loss path, or using bookkeeping that did not attach gradients.";
        next_adjustment = "Inspect adjacent forward traces and confirm the loss receives the expected prediction and target tensors.";
    } else if (trace.phase == "TextVocabulary") {
        const double unknown_ratio = JsonNumber(payload, "unknown_token_ratio", 0.0);
        meaning = "Vocabulary maps tokenizer output into integer ids for the embedding layer.";
        if (unknown_ratio > 0.20) {
            likely_cause = "Many tokens are not present in the vocabulary, so the embedding sees too many unknown ids.";
            next_adjustment = "Rebuild the vocabulary from the training corpus, increase vocab size, lower min_word_freq, or inspect tokenizer settings.";
        } else if (unknown_ratio > 0.05) {
            likely_cause = "Some tokens are missing from the vocabulary, but this single sample is not necessarily enough to change settings.";
            next_adjustment = "Use Smoke Run aggregate stats before changing vocab size or min_word_freq.";
        } else {
            likely_cause = "Vocabulary coverage looks acceptable for this selected sample.";
            next_adjustment = "Continue checking padding, sequence length, and gradient flow.";
        }
    } else if (trace.phase == "TextPadding") {
        const bool truncated = JsonBool(payload, "truncated", false);
        const double pad_ratio = JsonNumber(payload, "pad_ratio", 0.0);
        meaning = "Padding/truncation turns variable text lengths into a fixed sequence length.";
        if (truncated) {
            likely_cause = "The selected text is longer than max_length, so information was cut before embedding/GRU.";
            next_adjustment = "Increase max_length or inspect whether the important sentiment signal appears after the truncation point.";
        } else if (pad_ratio > 0.80) {
            likely_cause = "This selected sample is much shorter than max_length.";
            next_adjustment = "Do not change max_length from one sample alone; inspect aggregate smoke padding before reducing it.";
        } else {
            likely_cause = "Sequence length handling looks acceptable for this selected sample.";
            next_adjustment = "Continue to embedding/GRU shape and gradient traces.";
        }
    } else if (trace.phase == "TextTokenizer") {
        meaning = "Tokenizer converts raw text into tokens before vocabulary lookup.";
        likely_cause = "If tokens look wrong, the tokenizer type, lowercasing, punctuation handling, or source text column may be wrong.";
        next_adjustment = "Compare raw text to token preview and confirm the selected tokenizer matches the dataset language/style.";
    } else if (trace.phase == "RuntimeSlowPath") {
        meaning = "This trace ranks bounded, already-recorded stage timings to identify the largest observed host-side path.";
        likely_cause = "A dominant stage can reflect data preparation, host wait, kernel launch/JIT work, synchronization elsewhere, or the workload itself.";
        next_adjustment = "Inspect the candidate source and scope, then reproduce with a fixed Release fixture before making a performance change.";
    } else if (trace.phase == "TrainingStallAnalysis") {
        meaning = "This trace checks bounded canonical debug and training evidence for common reasons learning may stall.";
        likely_cause = JsonBool(payload, "has_suspected_stall_cause", false)
            ? "One or more evidence-backed heuristics crossed its recorded threshold. Unobserved checks remain unknown, not healthy."
            : "No observed check crossed its threshold, although unavailable evidence can still hide a cause.";
        next_adjustment = "Open the findings below, address suspected causes first, and collect a short controlled training trace for unobserved checks.";
    } else if (trace.phase == "ErrorCodeTimeline") {
        meaning = "This trace orders canonical coded diagnostics from the run trace spine and linked runtime evidence.";
        likely_cause = "Each row preserves the subsystem, phase, run, node, and source that reported the warning or error; entries without wall-clock time retain capture order only.";
        next_adjustment = "Open the Studio Events lens, start with the earliest error-severity row, and use its code and component to inspect the owning trace or node.";
    } else if (trace.phase == "SmokeRun.Loss") {
        const bool pred_bad = JsonBool(payload, "predictions_have_non_finite", false);
        meaning = "Smoke loss validates that real data reaches the loss function and produces finite scalar feedback.";
        if (pred_bad) {
            likely_cause = "Predictions contain NaN or Inf before or during loss computation.";
            next_adjustment = "Lower learning rate for train runs, inspect input ranges, and check the first layer producing non-finite values.";
        } else {
            likely_cause = "Loss is finite for the smoke batch.";
            next_adjustment = "Inspect gradients next; finite loss alone does not prove the model can learn.";
        }
    } else if (trace.phase == "SmokeRun.Backward") {
        const double grad_count = JsonNumber(payload, "gradient_tensor_count", 0.0);
        const double zero_grad_count = JsonNumber(payload, "zero_gradient_tensor_count", 0.0);
        meaning = "Backward trace checks whether trainable parameters receive gradients on real data.";
        if (grad_count <= 0.0) {
            likely_cause = "No gradient tensors were recorded, which suggests a disconnected loss path or gradient bookkeeping issue.";
            next_adjustment = "Check loss wiring, target dtype/shape, and parameter registration before full training.";
        } else if (zero_grad_count > 0.0) {
            likely_cause = "Some parameters have zero gradients on the smoke batch.";
            next_adjustment = "Inspect which layers are affected; if recurrent or embedding layers are zero, check sequence ids and loss connection.";
        } else {
            likely_cause = "Gradient coverage looks acceptable for this smoke batch.";
            next_adjustment = "Use a short training run to inspect loss trend before committing to long training.";
        }
    }

    if (meaning.empty()) {
        return;
    }

    ImGui::Separator();
    ImGui::Text("Diagnosis");
    ImGui::TextWrapped("What this means: %s", meaning.c_str());
    ImGui::TextWrapped("Likely cause: %s", likely_cause.c_str());
    ImGui::TextWrapped("Next adjustment: %s", next_adjustment.c_str());
}

void StudioDebuggerPanel::RenderSelectedTraceDetails() {
    if (!session_.traces.empty()) {
        const bool graph_level_trace = selected_trace_index_ >= 0 &&
            selected_trace_index_ < static_cast<int>(session_.traces.size()) &&
            session_.traces[selected_trace_index_].node_id < 0;
        (void)graph_level_trace;
        ImGui::BeginChild("StudioDebuggerUnifiedTraceDetails", ImVec2(0, 0), false);

        if (selected_trace_index_ < 0 ||
            selected_trace_index_ >= static_cast<int>(session_.traces.size())) {
            ImGui::TextWrapped("Select a trace row to inspect node details.");
            ImGui::EndChild();
            return;
        }

        const auto& trace = session_.traces[selected_trace_index_];
        if (trace.node_id < 0) {
            ImGui::Text("Diagnostic: %s",
                        trace.node_name.empty() ? "Graph" :
                            trace.node_name.c_str());
            ImGui::Text("Scope: Graph-wide (no node id)");
        } else {
            ImGui::Text("Node: %s",
                        trace.node_name.empty() ? "(unnamed)" :
                            trace.node_name.c_str());
            ImGui::Text("Node id: %d", trace.node_id);
        }
        ImGui::Text("Type: %s", trace.node_type.c_str());
        ImGui::Text("Phase: %s", trace.phase.c_str());
        ImGui::Text("Role: %s", DebugTraceRoleName(trace.role));
        ImGui::Text("Trace kind: %s", TraceSourceLabel(trace).c_str());
        ImGui::TextColored(TraceOutcomeColor(trace), "Outcome: %s", TraceOutcomeLabel(trace).c_str());
        ImGui::Text("Status: %s", trace.status.c_str());
        if (JsonHas(trace.payload, "diagnostic_phase")) {
            ImGui::Text("Diagnostic phase: %s",
                        JsonString(trace.payload, "diagnostic_phase").c_str());
        }
        if (JsonHas(trace.payload, "trace_producer")) {
            ImGui::Text("Producer: %s",
                        JsonString(trace.payload, "trace_producer").c_str());
        }
        const bool semantic_text_trace = trace.dtype == "text" &&
            JsonString(trace.payload, "backend") == "TextPreprocessing";
        const bool row_trace = trace.dtype == "rows" && trace.role == DebugTraceRole::PreprocessingOutput &&
            (trace.phase == "DataSplit" || trace.phase == "FillMissing" || trace.phase == "Normalize");
        if (row_trace) {
            ImGui::Separator();
            ImGui::TextUnformatted("Data preparation");
            const auto& history = session_.preparation;
            if (const auto* row = history ? history->At(history->selected) : nullptr) {
                ImGui::TextWrapped("Recorded row %zu    %s", history->selected, debug_prep::Part(row->part));
                if (trace.phase == "DataSplit") {
                    ImGui::TextWrapped("Train %zu    Validation %zu    Test %zu",
                                       history->train, history->validation, history->test);
                } else if (trace.phase == "FillMissing") {
                    ImGui::TextWrapped("Strategy    %s", history->strategy.c_str());
                    bool filled = false;
                    for (size_t j = 0; j < history->columns.size(); ++j) {
                        if (!row->missing[j]) continue;
                        ImGui::TextWrapped("%s    Missing to %.8g", history->columns[j].name.c_str(), row->values[j]);
                        filled = true;
                    }
                    if (!filled) ImGui::TextWrapped("No missing values in the recorded features of this row.");
                } else if (history->fitted) {
                    ImGui::TextWrapped("Normalization fitted on %zu Train rows.", history->fitted);
                } else {
                    ImGui::TextWrapped("Normalization uses configured parameters.");
                }
                if (ui::LinkButton("Open row history")) {
                    SelectSection(StudioDebuggerSection::Runtime);
                    section_view_[int(StudioDebuggerSection::Runtime)] = 2;
                    preparation_run_ = session_.run_id + "/ready";
                    preparation_filter_ = -1;
                    preparation_row_ = history->selected;
                    preparation_step_ = trace.phase == "DataSplit" ? 1 : trace.phase == "FillMissing" ? 2 : 4;
                    if (preparation_column_ < 0 || size_t(preparation_column_) >= history->columns.size())
                        preparation_column_ = 0;
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect this step for the original recorded row.");
            } else {
                ImGui::TextWrapped("%s", JsonString(trace.payload, "message").c_str());
            }
        } else if (semantic_text_trace && trace.phase == "TextTokenizer") {
            ImGui::Text("Input: raw text (tensor shape not applicable)");
            ImGui::Text("Output: %.0f tokens",
                        JsonNumber(trace.payload, "token_count"));
        } else if (semantic_text_trace &&
                   trace.phase == "TextVocabulary") {
            ImGui::Text("Input: tokens (semantic input shape not recorded)");
            ImGui::Text("Output: %.0f token IDs",
                        JsonNumber(trace.payload, "output_numel"));
        } else if (semantic_text_trace && trace.phase == "TextPadding") {
            ImGui::Text("Input: token IDs (semantic input shape not recorded)");
            ImGui::Text("Output: %.0f sequence positions (%.0f padding)",
                        JsonNumber(trace.payload, "final_sequence_length"),
                        JsonNumber(trace.payload, "pad_count"));
        } else if (trace.node_id < 0 && trace.input_shape.empty() &&
                   trace.output_shape.empty()) {
            ImGui::TextDisabled(
                "Tensor input/output shapes: not applicable to this trace.");
        } else {
            ImGui::Text("Input: %s", FormatShape(trace.input_shape).c_str());
            ImGui::Text("Output: %s", FormatShape(trace.output_shape).c_str());
        }
        if (!row_trace && !trace.dtype.empty()) {
            ImGui::Text("DType: %s", trace.dtype.c_str());
        }
        if (!row_trace || trace.duration_ms > 0) ImGui::Text("Duration: %.2f ms", trace.duration_ms);

        if (trace.phase == "NodeExplanation") {
            ImGui::Separator();
            ImGui::Text("Node explanation");
            ImGui::Text("Graph role: %s",
                        JsonString(trace.payload, "graph_role").c_str());
            ImGui::Text("Selected training path: %s",
                        JsonString(trace.payload,
                                   "training_path_status").c_str());
            ImGui::Text("Tensor evidence: %s",
                        JsonString(trace.payload,
                                   "data_evidence_scope").c_str());
            const std::string evidence_phase =
                JsonString(trace.payload, "data_evidence_phase");
            if (!evidence_phase.empty()) {
                ImGui::Text("Tensor evidence phase: %s",
                            evidence_phase.c_str());
            }
            ImGui::Text("Expected backend: %s",
                        JsonString(trace.payload,
                                   "backend_expected").c_str());
            ImGui::Text("Actual backend: %s",
                        JsonString(trace.payload,
                                   "backend_actual").c_str());
            ImGui::Text("Backend evidence: %s",
                        JsonString(trace.payload,
                                   "backend_evidence_scope").c_str());

            const auto render_neighbors = [&trace](const char* label,
                                                   const char* key) {
                const auto it = trace.payload.find(key);
                if (it == trace.payload.end() || !it->is_array() ||
                    it->empty()) {
                    ImGui::TextDisabled("%s: none", label);
                    return;
                }
                ImGui::Text("%s:", label);
                for (const auto& neighbor : *it) {
                    const int neighbor_id = neighbor.value("node_id", -1);
                    const std::string neighbor_name =
                        neighbor.value("node_name", std::string{});
                    ImGui::BulletText("%s (node %d)",
                        neighbor_name.empty() ? "Unnamed" :
                            neighbor_name.c_str(),
                        neighbor_id);
                }
            };
            render_neighbors("Upstream", "upstream_nodes");
            render_neighbors("Downstream", "downstream_nodes");

            const std::string next_action = JsonString(
                trace.payload, "next_inspection_action");
            if (!next_action.empty()) {
                ImGui::TextWrapped("Inspect next: %s", next_action.c_str());
            }
        }

        if (trace.phase == "TrainingStallAnalysis") {
            ImGui::Separator();
            ImGui::Text("Training stall checks");
            ImGui::Text("Suspected: %.0f  Not detected: %.0f  Unobserved: %.0f",
                        JsonNumber(trace.payload, "suspected_count"),
                        JsonNumber(trace.payload, "not_detected_count"),
                        JsonNumber(trace.payload, "unobserved_count"));
            const auto findings = trace.payload.find("findings");
            if (findings != trace.payload.end() && findings->is_array()) {
                for (const auto& finding : *findings) {
                    if (!finding.is_object()) {
                        continue;
                    }
                    const std::string label =
                        finding.value("label", std::string{"Unknown check"});
                    const std::string status =
                        finding.value("status", std::string{"unobserved"});
                    const std::string detail =
                        finding.value("detail", std::string{});
                    ImGui::BulletText("%s: %s", label.c_str(), status.c_str());
                    if (!detail.empty()) {
                        ImGui::Indent();
                        ImGui::TextWrapped("%s", detail.c_str());
                        ImGui::Unindent();
                    }
                }
            }
        }

        if (trace.phase == "ArtifactConsistency") {
            ImGui::Separator();
            ImGui::Text("Export/import consistency");
            ImGui::Text("Action: %s",
                        JsonString(trace.payload,
                                   "artifact_action").c_str());
            ImGui::Text("Format: %s",
                        JsonString(trace.payload,
                                   "artifact_kind").c_str());
            ImGui::TextWrapped("Artifact: %s",
                JsonString(trace.payload, "artifact_path").c_str());
            const std::string outcome = JsonString(
                trace.payload, "consistency_outcome", "unobserved");
            ImGui::TextColored(
                outcome == "compatible"
                    ? DebuggerSuccess()
                    : (outcome == "unobserved" || outcome == "warning"
                        ? DebuggerWarning()
                        : DebuggerDanger()),
                "Consistency: %s", outcome.c_str());
            ImGui::Text("Inspection: %s (%s)",
                JsonBool(trace.payload, "inspection_available", false)
                    ? "available"
                    : "unobserved",
                JsonString(trace.payload,
                           "inspection_scope",
                           "unobserved").c_str());
            ImGui::Text("Graph hash: %s",
                JsonString(trace.payload, "graph_hash_hex").c_str());

            if (JsonBool(trace.payload,
                         "graph_fingerprints_comparable", false)) {
                ImGui::Text("Packaged graph: %s",
                    JsonBool(trace.payload,
                             "graph_fingerprints_match", false)
                        ? "matches source"
                        : "MISMATCH");
            } else {
                ImGui::TextDisabled(
                    "Packaged graph comparison: unobserved");
            }

            const auto render_asset = [&trace](const char* label,
                                                const char* expected_key,
                                                const char* present_key,
                                                bool required = true) {
                if (!JsonBool(trace.payload, expected_key, false)) {
                    return;
                }
                const bool present = JsonBool(
                    trace.payload, present_key, false);
                ImGui::TextColored(
                    present
                        ? DebuggerSuccess()
                        : (required
                            ? DebuggerDanger()
                            : DebuggerWarning()),
                    "%s: %s", label, present ? "present" : "missing");
            };
            render_asset("Manifest", "manifest_expected",
                         "manifest_present");
            render_asset("Training config", "training_config_expected",
                         "training_config_present");
            render_asset("Weights manifest", "weights_manifest_expected",
                         "weights_manifest_present");
            render_asset("Graph", "graph_expected", "graph_present");
            render_asset("Tokenizer config", "tokenizer_config_required",
                         "tokenizer_config_present");
            render_asset("Tokenizer vocabulary",
                         "tokenizer_vocabulary_required",
                         "tokenizer_vocabulary_present");
            render_asset("Optimizer state", "optimizer_state_expected",
                         "optimizer_state_present", false);
            render_asset("Training history", "training_history_expected",
                         "training_history_present", false);

            if (JsonBool(trace.payload,
                         "parameter_counts_comparable", false)) {
                ImGui::Text("Parameters: expected %.0f, observed %.0f (%s)",
                    JsonNumber(trace.payload, "expected_parameter_count"),
                    JsonNumber(trace.payload, "observed_parameter_count"),
                    JsonBool(trace.payload,
                             "parameter_counts_match", false)
                        ? "match"
                        : "MISMATCH");
            } else if (JsonBool(trace.payload,
                                "observed_parameter_count_available", false)) {
                ImGui::Text("Parameters observed: %.0f",
                    JsonNumber(trace.payload, "observed_parameter_count"));
            }
            if (JsonBool(trace.payload, "layer_counts_comparable", false)) {
                ImGui::Text("Layers: expected %.0f, observed %.0f (%s)",
                    JsonNumber(trace.payload, "expected_layer_count"),
                    JsonNumber(trace.payload, "observed_layer_count"),
                    JsonBool(trace.payload, "layer_counts_match", false)
                        ? "match"
                        : "MISMATCH");
            } else if (JsonBool(trace.payload,
                                "observed_layer_count_available", false)) {
                ImGui::Text("Layers observed: %.0f",
                    JsonNumber(trace.payload, "observed_layer_count"));
            }

            const std::string observed_input = JsonString(
                trace.payload, "observed_input_contract");
            const std::string observed_output = JsonString(
                trace.payload, "observed_output_contract");
            if (!observed_input.empty()) {
                ImGui::TextWrapped("Input contract: %s",
                                   observed_input.c_str());
            }
            if (!observed_output.empty()) {
                ImGui::TextWrapped("Output contract: %s",
                                   observed_output.c_str());
            }

            const auto warnings = trace.payload.find("package_warnings");
            if (warnings != trace.payload.end() && warnings->is_array() &&
                !warnings->empty()) {
                ImGui::Text("Package warnings:");
                for (const auto& warning : *warnings) {
                    if (warning.is_string()) {
                        ImGui::BulletText("%s",
                            warning.get_ref<const std::string&>().c_str());
                    }
                }
            }
            ImGui::TextDisabled(
                "Inventory only; raw graph, manifest, tokenizer, weights, and tensors are not stored.");
        }

        const bool has_numeric_summary =
            JsonBool(trace.payload, "numeric_summary_available", false);
        const bool has_shape_check = JsonBool(
            trace.payload,
            "prediction_target_shape_check_available",
            false);
        if (has_numeric_summary || has_shape_check) {
            ImGui::Separator();
            ImGui::Text("Bounded numerics");
            if (has_numeric_summary) {
                ImGui::Text("Subject: %s",
                            JsonString(trace.payload,
                                       "numeric_subject",
                                       "tensor").c_str());
                ImGui::Text("Elements: %.0f  finite: %.0f  NaN: %.0f  Inf: %.0f",
                            JsonNumber(trace.payload, "numeric_element_count"),
                            JsonNumber(trace.payload, "numeric_finite_count"),
                            JsonNumber(trace.payload, "numeric_nan_count"),
                            JsonNumber(trace.payload, "numeric_inf_count"));
                if (JsonHas(trace.payload, "numeric_min")) {
                    ImGui::Text("Min: %.6g  Max: %.6g  Mean: %.6g",
                                JsonNumber(trace.payload, "numeric_min"),
                                JsonNumber(trace.payload, "numeric_max"),
                                JsonNumber(trace.payload, "numeric_mean"));
                    ImGui::Text("Max |x|: %.6g  L2: %.6g",
                                JsonNumber(trace.payload, "numeric_max_abs"),
                                JsonNumber(trace.payload, "numeric_l2_norm"));
                }
                ImGui::Text("Zero ratio: %.2f%%",
                            JsonNumber(trace.payload, "numeric_zero_ratio") *
                                100.0);
                const bool exploding = JsonBool(
                    trace.payload, "numeric_exploding_values", false);
                ImGui::TextColored(
                    exploding
                        ? DebuggerDanger()
                        : DebuggerSuccess(),
                    "Exploding-value candidates: %.0f (|x| >= %.6g)",
                    JsonNumber(trace.payload, "numeric_exploding_count"),
                    JsonNumber(trace.payload,
                               "numeric_exploding_abs_threshold"));
                if (JsonBool(trace.payload,
                             "saturation_summary_available", false)) {
                    ImGui::Text("Saturation candidates: %.0f / %.0f (%.2f%%)",
                        JsonNumber(trace.payload,
                                   "saturation_candidate_count"),
                        JsonNumber(trace.payload,
                                   "saturation_observation_count"),
                        JsonNumber(trace.payload,
                                   "saturation_candidate_ratio") * 100.0);
                    ImGui::TextWrapped("Definition: %s",
                        JsonString(trace.payload,
                                   "saturation_definition").c_str());
                    if (JsonBool(trace.payload,
                                 "dead_relu_candidate", false)) {
                        ImGui::TextColored(
                            DebuggerWarning(),
                            "Dead ReLU / zero-output candidate");
                    }
                    if (JsonBool(trace.payload,
                                 "softmax_saturation_candidate", false)) {
                        ImGui::TextColored(
                            DebuggerWarning(),
                            "Softmax saturation candidate");
                    }
                }
            }
            if (has_shape_check) {
                const bool compatible = JsonBool(
                    trace.payload,
                    "prediction_target_shapes_compatible",
                    false);
                ImGui::TextColored(
                    compatible
                        ? DebuggerSuccess()
                        : DebuggerDanger(),
                    "Prediction/target shape contract: %s",
                    compatible ? "compatible" : "mismatch");
                ImGui::TextWrapped("%s",
                    JsonString(trace.payload,
                               "prediction_target_shape_reason").c_str());
            }
            ImGui::TextDisabled(
                "Summary only; tensor values are not stored in the trace.");
        }

        if (JsonHas(trace.payload, "backend_status")) {
            ImGui::Separator();
            ImGui::Text("Backend decision audit");
            ImGui::Text("Requested: %s",
                        JsonString(trace.payload, "backend_requested").c_str());
            ImGui::Text("Intended: %s",
                        JsonString(trace.payload, "backend_intended").c_str());
            ImGui::Text("Actual: %s",
                        JsonString(trace.payload, "backend_actual").c_str());
            ImGui::Text("Evidence: %s",
                        JsonString(trace.payload,
                                   "backend_evidence_scope").c_str());
            ImGui::Text("Status: %s",
                        JsonString(trace.payload, "backend_status").c_str());
            ImGui::TextWrapped("Reason: %s",
                JsonString(trace.payload, "backend_reason_code").c_str());
            if (JsonHas(trace.payload, "backend_fallback") &&
                !JsonString(trace.payload, "backend_fallback").empty()) {
                ImGui::Text("Fallback path: %s",
                    JsonString(trace.payload, "backend_fallback").c_str());
            }
            if (!JsonBool(trace.payload,
                          "backend_cost_estimate_available", false)) {
                ImGui::TextWrapped("Cost estimate: unavailable (%s)",
                    JsonString(trace.payload,
                               "backend_cost_estimate_reason").c_str());
            }
            if (JsonHas(trace.payload, "backend_explanation")) {
                ImGui::TextWrapped("Explanation: %s",
                    JsonString(trace.payload,
                               "backend_explanation").c_str());
            }
            if (JsonHas(trace.payload, "backend_suggested_action")) {
                ImGui::TextWrapped("Suggested action: %s",
                    JsonString(trace.payload,
                               "backend_suggested_action").c_str());
            }
        }

        if (IsGradientTrace(trace) &&
            JsonHas(trace.payload, "parameter_name")) {
            ImGui::Separator();
            ImGui::Text("Gradient health");
            if (!JsonBool(trace.payload, "gradient_check_available", true))
                ImGui::TextWrapped("Gradient check unavailable. %s",
                                   JsonString(trace.payload, "gradient_check_reason").c_str());
            if (JsonBool(trace.payload, "score_shift"))
                ImGui::TextWrapped("A shared output bias cancels from the risk comparison.");
            if (JsonBool(trace.payload, "penalty_only"))
                ImGui::TextWrapped("Penalty-only update. Regularization moved this parameter.");
            if (JsonHas(trace.payload, "parameter_name")) {
                ImGui::Text("Parameter: %s",
                            JsonString(trace.payload, "parameter_name").c_str());
            }
            ImGui::Text("Parameter norm: %.4e",
                        JsonNumber(trace.payload, "parameter_l2_norm"));
            ImGui::Text("Gradient norm: %.4e",
                        JsonNumber(trace.payload, "gradient_l2_norm"));
            ImGui::Text("Gradient / parameter: %.4e",
                        JsonNumber(trace.payload, "grad_parameter_ratio"));
            if (JsonBool(trace.payload, "update_observed", false)) {
                ImGui::Text("Update norm: %.4e",
                            JsonNumber(trace.payload, "update_l2_norm"));
                ImGui::Text("Update / parameter: %.4e",
                            JsonNumber(trace.payload,
                                       "update_parameter_ratio"));
            } else {
                ImGui::TextDisabled("Optimizer update was not observed.");
            }
            if (JsonHas(trace.payload, "missing_gradient_reason") &&
                !JsonString(trace.payload,
                            "missing_gradient_reason").empty()) {
                ImGui::TextWrapped("Missing gradient: %s",
                    JsonString(trace.payload,
                               "missing_gradient_reason").c_str());
            }
        }

        if (!trace.issues.empty()) {
            ImGui::Separator();
            ImGui::Text("Trace issues");
            for (const auto& issue : trace.issues) {
                ImGui::PushStyleColor(ImGuiCol_Text, LevelColor(issue.level));
                if (!issue.error_code.empty()) {
                    ImGui::TextUnformatted(issue.error_code.c_str());
                    ImGui::SameLine();
                }
                ImGui::TextWrapped("%s", issue.message.c_str());
                ImGui::PopStyleColor();
            }
        }

        bool has_recommendation = false;
        for (const auto& rec : session_.recommendations) {
            if (rec.node_id != trace.node_id &&
                !(rec.node_id < 0 && trace.status != "ok" && trace.status != "passed")) {
                continue;
            }
            if (!has_recommendation) {
                ImGui::Separator();
                ImGui::Text("Related recommendations");
                has_recommendation = true;
            }
            ImGui::PushStyleColor(ImGuiCol_Text, RecommendationColor(rec.severity));
            ImGui::Text("%s", DebugRecommendationSeverityName(rec.severity));
            ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::TextWrapped("[%s] %s", rec.category.c_str(), rec.title.c_str());
            if (!rec.action.empty()) {
                ImGui::TextWrapped("  Next: %s", rec.action.c_str());
            }
        }

        RenderTraceDiagnosis(trace);
        if (!row_trace) RenderTextPayloadInspector(trace);
        RenderBatchInspection(trace);
        RenderSlowPathInspection(trace);

        if (!trace.payload.empty()) {
            ImGui::Separator();
            if (ImGui::TreeNode("Raw payload JSON")) {
                const std::string payload = trace.payload.dump(2);
                ImGui::TextWrapped("%s", payload.c_str());
                ImGui::TreePop();
            }
        }

        ImGui::EndChild();
        return;
    }

    const auto& traces = session_.debug_result.layer_traces;
    ImGui::Text("Selected trace");
    ImGui::BeginChild("StudioDebuggerTraceDetails", ImVec2(0, 0), false);

    if (traces.empty() || selected_trace_index_ < 0 ||
        selected_trace_index_ >= static_cast<int>(traces.size())) {
        ImGui::TextDisabled("Select a trace row to inspect it.");
        ImGui::EndChild();
        return;
    }

    const auto& trace = traces[selected_trace_index_];
    ImGui::Text("Name: %s", trace.name.c_str());
    ImGui::Text("Node id: %d", trace.node_id);
    if (const auto* metadata = NodeMetadataRegistry::Instance().GetMetadata(trace.type)) {
        ImGui::Text("Type: %s", metadata->name.c_str());
    } else {
        ImGui::Text("Type: node type %d", static_cast<int>(trace.type));
    }
    ImGui::Text("Input predicted: %s",
                FormatShape(trace.predicted_input_shape).c_str());
    ImGui::Text("Input actual: %s",
                FormatShape(trace.actual_input_shape).c_str());
    ImGui::Text("Output predicted: %s",
                FormatShape(trace.predicted_shape).c_str());
    ImGui::Text("Output actual: %s",
                FormatShape(trace.actual_shape).c_str());
    ImGui::Text("Duration: %.2f ms", trace.forward_ms);

    if (!trace.has_shape_mismatch()) {
        ImGui::TextColored(DebuggerSuccess(), "Shape match");
    } else {
        ImGui::TextColored(
            DebuggerWarning(),
            "Shape mismatch: %s%s",
            ShapeMismatchKindName(trace.shape_mismatch),
            trace.is_first_shape_mismatch ? " (first divergence)" : "");
        if (trace.upstream_node_id >= 0) {
            ImGui::Text("Upstream: %s [node %d]",
                        trace.upstream_node_name.c_str(),
                        trace.upstream_node_id);
        }
    }

    if (trace.has_nan) {
        ImGui::TextColored(DebuggerDanger(), "NaN detected");
    }
    if (trace.has_inf) {
        ImGui::TextColored(DebuggerDanger(), "Inf detected");
    }

    if (trace.node_id >= 0 && focus_node_callback_) {
        if (ui::SecondaryButton("Show on canvas", CanFocusRecorded(trace.node_id), "Requires a matching recorded graph and project")) {
            focus_node_callback_(trace.node_id);
        }
    }

    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderIssueList() {
    if (session_.issues.empty()) {
        ImGui::TextDisabled("No issues reported.");
        return;
    }

    ImGui::Text("Issues");
    ImGui::BeginChild("StudioDebuggerIssues", ImVec2(0, 0), false);
    for (const auto& issue : session_.issues) {
        ImGui::PushStyleColor(ImGuiCol_Text, LevelColor(issue.level));
        ImGui::TextUnformatted(issue.node_name.empty() ? "[issue]" : issue.node_name.c_str());
        ImGui::PopStyleColor();
        ImGui::SameLine();
        if (!issue.error_code.empty()) {
            ImGui::TextDisabled("%s", issue.error_code.c_str());
            ImGui::SameLine();
        }
        ImGui::TextWrapped("%s", issue.message.c_str());
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderRecommendations() {
    ImGui::Text("Recommendations");
    ImGui::BeginChild("StudioDebuggerRecommendations", ImVec2(0, 0), false);

    if (session_.recommendations.empty()) {
        ImGui::TextDisabled("No immediate debugger recommendations.");
        ImGui::EndChild();
        return;
    }

    for (int i = 0; i < static_cast<int>(session_.recommendations.size()); ++i) {
        const auto& rec = session_.recommendations[i];
        ImGui::PushID(i);
        ImGui::PushStyleColor(ImGuiCol_Text, RecommendationColor(rec.severity));
        ImGui::Text("%s", DebugRecommendationSeverityName(rec.severity));
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::Text("[%s] %s", rec.category.c_str(), rec.title.c_str());

        if (rec.node_id >= 0 && focus_node_callback_) {
            ImGui::SameLine();
            if (ui::SecondaryButton("Show on canvas", CanFocusRecorded(rec.node_id), "Requires a matching recorded graph and project")) {
                focus_node_callback_(rec.node_id);
            }
        }

        if (!rec.detail.empty()) {
            ImGui::TextWrapped("  %s", rec.detail.c_str());
        }
        if (!rec.action.empty()) {
            ImGui::TextWrapped("  Next: %s", rec.action.c_str());
        }
        ImGui::Spacing();
        ImGui::PopID();
    }

    ImGui::EndChild();
}

} // namespace cyxwiz
