#include "test_errors_by_value.h"

#include "../../core/arrow_dataset.h"
#include "../../core/async_task_manager.h"
#include "../../core/data_registry.h"
#include "../../core/parquet_backed_dataset.h"
#include "../icons.h"
#include "../ui_tokens.h"

#include <arrow/api.h>
#include <imgui.h>

#include <algorithm>
#include <cstdio>

namespace cyxwiz {

namespace {

std::string Measure(double x, bool classifier) {
    char buf[32];
    if (classifier) std::snprintf(buf, sizeof(buf), "%.1f%%", x * 100.0);
    else std::snprintf(buf, sizeof(buf), "%.4g", x);
    return buf;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace

std::vector<std::string> TestedTableColumns(const std::string& source) {
    std::shared_ptr<arrow::Schema> schema;
    if (const auto memory = DataRegistry::Instance().GetArrowDataset(source)) {
        if (const auto table = memory->GetArrowTable()) schema = table->schema();
    } else if (const auto disk = DataRegistry::Instance().GetParquetBackedDataset(source)) {
        schema = disk->GetSchema();
    }
    std::vector<std::string> columns;
    if (schema)
        for (const auto& field : schema->fields())
            if (!arrow::is_nested(field->type()->id()) && field->type()->id() != arrow::Type::BINARY &&
                field->type()->id() != arrow::Type::LARGE_BINARY)
                columns.push_back(field->name());
    return columns;
}

bool GatherTestedColumn(const std::string& source, const std::string& column, const std::vector<int64_t>& row_ids,
                        LambdaTask& task, studio::GatheredColumn& out, std::string& error, bool exact_integers) {
    studio::ColumnGatherer gatherer(row_ids, exact_integers);
    bool ok = true;
    if (const auto memory = DataRegistry::Instance().GetArrowDataset(source)) {
        const auto table = memory->GetArrowTable();
        ok = table && gatherer.Add(table->GetColumnByName(column), error);
    } else if (const auto disk = DataRegistry::Instance().GetParquetBackedDataset(source)) {
        const int groups = disk->GetNumRowGroups();
        for (int g = 0; ok && g < groups && !gatherer.Complete(); ++g) {
            if (task.ShouldStop()) {
                error = "Cancelled.";
                return false;
            }
            task.ReportProgress(static_cast<float>(g) / static_cast<float>(std::max(1, groups)),
                                "row group " + std::to_string(g + 1) + " of " + std::to_string(groups));
            ok = gatherer.Add(disk->ReadRowGroupColumn(g, column), error);
        }
    } else {
        error = "'" + source + "' is no longer loaded; load it again to read its columns";
        return false;
    }
    if (ok) ok = gatherer.Finish(out, error);
    if (!ok && error.empty()) error = "the column could not be read";
    return ok;
}

ErrorsByValueView::~ErrorsByValueView() { CancelTask(); }

void ErrorsByValueView::CancelTask() {
    // A completed task can already have a callback in the main-thread queue.
    // Retire this request even when the manager can no longer cancel the task.
    request_.reset();
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    task_ = 0;
}

void ErrorsByValueView::SetRows(const std::shared_ptr<arrow::Table>& rows) {
    CancelTask();
    row_errors_ = rows ? std::make_shared<const studio::TestRowErrors>(studio::RowErrorsFromPredictions(rows)) : nullptr;
    column_.clear();
    slices_ = {};
    error_.clear();
    columns_.clear();
}

void ErrorsByValueView::SliceBy(const std::string& column) {
    CancelTask();
    column_ = column;
    slices_ = {};
    error_.clear();
    auto slices = std::make_shared<studio::ErrorSlices>();
    request_ = std::make_shared<int>(0);
    std::weak_ptr<int> request = request_;
    task_ = AsyncTaskManager::Instance().RunAsync(
        "Error by " + column,
        [rows = row_errors_, column, slices](LambdaTask& task) {
            studio::GatheredColumn values;
            std::string error;
            if (!GatherTestedColumn(rows->source_dataset, column, rows->row_ids, task, values, error)) {
                if (task.ShouldStop()) task.MarkCancelled();
                else task.MarkFailed(error);
                return;
            }
            if (!task.ShouldStop()) *slices = studio::SliceErrors(values, rows->errors);
        },
        nullptr,
        [this, request, slices](bool success, const std::string& message) {
            if (request.expired()) return;
            task_ = 0;
            if (success) slices_ = std::move(*slices);
            else if (message.empty()) column_.clear();
            else error_ = message;
        },
        request_);
}

void ErrorsByValueView::Render() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!row_errors_) return;
    if (!row_errors_->ok) {
        Wrapped(t.text_dim, "Not available: " + row_errors_->error + ". Test again to record the rows.");
        return;
    }
    // The tested table's columns that can be sliced (not lists or bytes), read
    // while it is loaded; the list fills in when it is loaded again.
    if (columns_.empty()) columns_ = TestedTableColumns(row_errors_->source_dataset);
    if (columns_.empty()) {
        Wrapped(t.text_dim, "The tested table '" + row_errors_->source_dataset +
                                "' is not loaded; load it (its Data Input) to slice the error by its columns.");
        return;
    }
    Wrapped(t.text_dim, "The error of the test rows grouped by the values of a column of '" + row_errors_->source_dataset +
                            "', joined by each row's dataset row.");
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Column");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(std::min(280.0f, ImGui::GetContentRegionAvail().x * 0.6f));
    if (ImGui::BeginCombo("##slice_column", column_.empty() ? "Choose a column" : column_.c_str())) {
        for (const auto& c : columns_)
            if (ImGui::Selectable(c.c_str(), c == column_)) SliceBy(c);
        ImGui::EndCombo();
    }
    if (column_.empty()) return;
    if (task_) {
        ImGui::TextColored(t.text_dim, "%s Reading '%s'...", ICON_FA_SPINNER, column_.c_str());
        return;
    }
    if (!error_.empty()) {
        Wrapped(t.error, error_);
        return;
    }
    const bool classifier = row_errors_->classifier;
    if (ImGui::BeginTable("##by_value", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings)) {
        ImGui::TableSetupColumn(slices_.binned ? "range" : "value");
        ImGui::TableSetupColumn("test rows");
        ImGui::TableSetupColumn(classifier ? "wrong" : "mean |error|");
        ImGui::TableHeadersRow();
        for (const auto& s : slices_.slices) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(s.value.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%lld", static_cast<long long>(s.rows));
            ImGui::TableNextColumn();
            // Above the overall error by a quarter or more stands out.
            ImGui::TextColored(s.error > slices_.overall * 1.25 && s.error > 0.0 ? t.warning : t.text, "%s",
                               Measure(s.error, classifier).c_str());
        }
        ImGui::EndTable();
    }
    if (slices_.measured_rows < row_errors_->errors.size())
        Wrapped(t.text_dim, std::to_string(row_errors_->errors.size() - slices_.measured_rows) +
                                " rows excluded because no target was measured.");
    Wrapped(t.text_faint, "Overall " + Measure(slices_.overall, classifier) + " over " +
                              std::to_string(slices_.measured_rows) + " test rows." +
                              (slices_.binned ? " Numbers are grouped in ranges of about equal rows." : "") +
                              " A value with few rows can differ by chance.");
}

}  // namespace cyxwiz
