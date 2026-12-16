// DataInputDialog memory and audit tabs.

#include "node_config_dialog.h"
#include "ui_buttons.h"
#include "ui_tokens.h"

#include <string>
#include <utility>
#include <vector>

namespace gui {

namespace {

// Images (3) and recordings (4) are files, not a table with columns.
bool HasColumns(int loaded_backend) { return loaded_backend != 3 && loaded_backend != 4; }

}  // namespace

void DataInputDialog::RenderMemoryTab() {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();

    ImGui::Spacing();
    ImGui::TextUnformatted("Memory");
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::Text("Current Status:");
    ImGui::SameLine(120);

    switch (data_load_state_) {
        case DataLoadState::InMemory: {
            const bool disk_backed = (loaded_backend_ == 2);
            if (disk_backed) {
                ImGui::TextColored(t.info, "On disk (Parquet)");
                ImGui::SameLine();
                ImGui::TextDisabled("- %s on disk", FormatBytes(loaded_memory_bytes_).c_str());
            } else if (loaded_backend_ == 3) {
                ImGui::TextColored(t.success, "Lazy-loaded");
                ImGui::SameLine();
                ImGui::TextDisabled("- decoded once at the Resize size into cache/images when training starts");
            } else if (loaded_backend_ == 4) {
                ImGui::TextColored(t.success, "Lazy-loaded");
                ImGui::SameLine();
                ImGui::TextDisabled("- prepared once into cache/audio when training starts");
            } else if (loaded_memory_is_estimate_) {
                ImGui::TextColored(t.success, "Lazy-loaded");
                ImGui::SameLine();
                ImGui::TextDisabled("- ~%s if fully cached (estimated)",
                                    FormatBytes(loaded_memory_bytes_).c_str());
                ImGui::TextDisabled("  Current RAM is loader cache plus active batches; this is not reserved RAM.");
            } else {
                ImGui::TextColored(t.success, "In Memory");
                ImGui::SameLine();
                ImGui::TextDisabled("- %s", FormatBytes(loaded_memory_bytes_).c_str());
            }

            ImGui::Text("Rows:");
            ImGui::SameLine(120);
            ImGui::Text("%lld", static_cast<long long>(loaded_rows_));
            if (HasColumns(loaded_backend_)) {
                ImGui::SameLine(200);
                ImGui::Text("Columns:");
                ImGui::SameLine(280);
                ImGui::Text("%lld", static_cast<long long>(loaded_cols_));
            }

            if (disk_backed) {
                ImGui::TextDisabled("  Training reads pages lazily via memory-mapped I/O. "
                                    "RAM use bounded by the OS page cache, not the file size.");
            }

            ImGui::Spacing();

            if (cyxwiz::ui::DangerButton("Unload from memory", true, nullptr, cyxwiz::ui::ButtonSize::Small))
                UnloadDataset();
            ImGui::SameLine();
            ImGui::TextDisabled("frees it until the next Apply or run");
            break;
        }
        case DataLoadState::OnDisk:
            ImGui::TextColored(t.info, "On Disk (streaming)");
            break;
        case DataLoadState::NotLoaded:
        default:
            ImGui::TextColored(t.pending, "Not Loaded");
            ImGui::TextDisabled("Click Apply to load data");
            break;
    }

    if (file_size_ > 0 && data_load_state_ != DataLoadState::InMemory) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        UpdateRAMEstimate();
        ImGui::TextColored(t.info,
                           "File size on disk: %.1f MB", estimated_ram_mb_);
        ImGui::TextDisabled("   This is file size, not a RAM reservation. Actual RAM depends on loader mode.");
        ImGui::TextDisabled("   In-memory tabular loads may shrink after integer compaction; lazy loaders decode batches on demand.");
    }

    // Only the table loader can write a Parquet copy.
    if (file_category_ != FileCategory::Tabular && file_category_ != FileCategory::TimeSeries && !IsTextFileSource()) return;

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextUnformatted("Advanced");
    ImGui::Spacing();
    if (ImGui::Checkbox("Force disk-backed cache", &force_disk_backed_)) {
        has_changes_ = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip(
            "Normally the engine loads small CSVs directly into RAM and spills\n"
            "larger-than-RAM CSVs to a Parquet cache on disk. This checkbox\n"
            "forces the disk-backed cache path even for small files - useful\n"
            "for testing or benchmarking the lazy load code path. Takes effect\n"
            "on the next Apply.");
    }
    ImGui::TextDisabled("   When on, the next Apply writes a Parquet cache in the system temp dir.");
}

namespace {

int ReadIntParam(const gui::MLNode* node, const char* key, int fallback = 0) {
    if (!node) return fallback;
    auto it = node->parameters.find(key);
    if (it == node->parameters.end() || it->second.empty()) return fallback;
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

ImVec4 AuditSeverityColor(cyxwiz::DatasetAuditSeverity severity,
                          const ImVec4& warn_color,
                          const ImVec4& err_color,
                          const ImVec4& ok_color) {
    if (severity == cyxwiz::DatasetAuditSeverity::Error) return err_color;
    if (severity == cyxwiz::DatasetAuditSeverity::Warning) return warn_color;
    return ok_color;
}

}  // namespace

void DataInputDialog::RenderAuditTab() {
    // The status vocabulary's colours, from the theme.
    const auto& t = cyxwiz::ui::CurrentTokens();
    const ImVec4 ok_color = t.success;
    const ImVec4 warn_color = t.warning;
    const ImVec4 err_color = t.error;

    ImGui::Spacing();
    ImGui::TextUnformatted("Dataset audit");
    ImGui::Separator();
    ImGui::Spacing();

    if (!node_) {
        ImGui::TextDisabled("No node is selected.");
        return;
    }

    const int errors = ReadIntParam(node_, "audit_errors");
    const int warnings = ReadIntParam(node_, "audit_warnings");
    const bool has_audit_result =
        errors > 0 || warnings > 0 || !audit_issues_.empty();
    const bool loaded = data_load_state_ == DataLoadState::InMemory &&
                        !loaded_dataset_name_.empty();
    if (!loaded && !has_audit_result) {
        ImGui::TextDisabled("No loaded dataset to audit.");
        ImGui::TextDisabled("Click Apply to load data and run the audit.");
        return;
    }

    if (errors > 0) {
        ImGui::TextColored(err_color, "Failed");
    } else if (warnings > 0) {
        ImGui::TextColored(warn_color, "Warnings");
    } else {
        ImGui::TextColored(ok_color, "Passed");
    }

    ImGui::Spacing();
    if (!loaded && errors > 0) {
        ImGui::TextDisabled("Dataset was not accepted by the audit.");
    }
    ImGui::Text("Dataset: %s", loaded_dataset_name_.c_str());
    ImGui::Text("Rows / samples: %lld", static_cast<long long>(loaded_rows_));
    if (loaded_cols_ > 0 && HasColumns(loaded_backend_)) {
        ImGui::Text("Columns: %lld", static_cast<long long>(loaded_cols_));
    }
    if (loaded_backend_ > 0) {
        ImGui::Text("Read by: %s", BackendSummary());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    if (ImGui::BeginTable("DatasetAuditSummary", 2,
        ImGuiTableFlags_RowBg,
        ImVec2(0, 0))) {
        ImGui::TableSetupColumn("Check", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Count", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableHeadersRow();

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Errors");
        ImGui::TableSetColumnIndex(1);
        if (errors > 0) ImGui::TextColored(err_color, "%d", errors);
        else ImGui::Text("%d", errors);

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Warnings");
        ImGui::TableSetColumnIndex(1);
        if (warnings > 0) ImGui::TextColored(warn_color, "%d", warnings);
        else ImGui::Text("%d", warnings);

        ImGui::EndTable();
    }

    ImGui::Spacing();
    if (errors == 0 && warnings == 0) {
        ImGui::TextDisabled("Metadata and table-level audit checks found no issues.");
    } else {
        ImGui::TextDisabled("Current-session issue details:");
        ImGui::Spacing();
        if (audit_issues_.empty()) {
            ImGui::TextDisabled("No issue details are available for this session.");
        } else if (ImGui::BeginTable("DatasetAuditIssues", 3,
            ImGuiTableFlags_RowBg |
            ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY,
            ImVec2(0, 240.0f))) {
            ImGui::TableSetupColumn("Severity", ImGuiTableColumnFlags_WidthFixed, 90.0f);
            ImGui::TableSetupColumn("Code", ImGuiTableColumnFlags_WidthFixed, 210.0f);
            ImGui::TableSetupColumn("Details", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();

            for (size_t i = 0; i < audit_issues_.size(); ++i) {
                const cyxwiz::DatasetAuditIssue& issue = audit_issues_[i];
                const ImVec4 severity_color =
                    AuditSeverityColor(issue.severity, warn_color, err_color, ok_color);

                ImGui::PushID(static_cast<int>(i));
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(severity_color, "%s", cyxwiz::ToString(issue.severity));

                ImGui::TableSetColumnIndex(1);
                ImGui::TextWrapped("%s", issue.code.c_str());

                ImGui::TableSetColumnIndex(2);
                const bool open = ImGui::TreeNodeEx(
                    "##issue",
                    ImGuiTreeNodeFlags_SpanAvailWidth |
                    ImGuiTreeNodeFlags_DefaultOpen);
                ImGui::SameLine();
                ImGui::TextWrapped("%s", issue.message.c_str());
                if (open) {
                    if (!issue.examples.empty()) {
                        ImGui::Spacing();
                        ImGui::TextDisabled("Examples");
                        for (const auto& example : issue.examples) {
                            ImGui::Bullet();
                            ImGui::TextWrapped("%s", example.c_str());
                        }
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
    }
}

} // namespace gui
