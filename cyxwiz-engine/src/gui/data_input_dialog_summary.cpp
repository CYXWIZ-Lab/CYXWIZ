// DataInputDialog data strip: what the node loads and how far it got, above
// the tabs (TOFIX129 B-2; words from core/data_input_presentation).

#include "../core/audio_manifest.h"
#include "../core/cloud_dataset_file_format.h"
#include "../core/data_registry.h"
#include "data_input_columns_page.h"
#include "node_config_dialog.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/data_input_presentation.h"

#include <chrono>
#include <string>

namespace gui {

void DataInputDialog::RenderDataStrip() {
    namespace view = cyxwiz::data_input_view;
    const auto& t = cyxwiz::ui::CurrentTokens();

    view::StripInput in;
    in.source = CurrentSourcePath();
    const bool table = file_category_ == FileCategory::Tabular || file_category_ == FileCategory::TimeSeries;
    in.kind = table && in.source == file_path_ ? std::string(GetFileTypeName()) + " table" : CurrentSourceLabel();
    in.file_size = file_size_;
    in.loading = is_loading_async_;
    if (in.loading) {
        in.loading_message = apply_status_message_;
        while (!in.loading_message.empty() && in.loading_message.back() == '.') in.loading_message.pop_back();
        const auto running = std::chrono::steady_clock::now() - apply_started_at_;
        in.loading_seconds = std::chrono::duration<double>(running).count();
    }
    in.loaded = data_load_state_ == DataLoadState::InMemory && !loaded_dataset_name_.empty();
    in.dataset_name = loaded_dataset_name_;
    in.rows = loaded_rows_;
    in.cols = loaded_cols_;
    in.classes = loaded_classes_;
    in.backend = static_cast<view::Backend>(loaded_backend_);
    in.usable = columns_page_->View().usable;
    in.all_usable = columns_page_->View().all_usable;
    in.checking = columns_page_->Checking();
    if (in.loaded && in.backend == view::Backend::AudioFolder) {
        // A copy: a load on another thread may replace the entry.
        const auto entry = cyxwiz::DataRegistry::Instance().CopyAudioDatasetEntry(loaded_dataset_name_);
        if (entry && entry->manifest)
            in.left_out = static_cast<int64_t>(entry->manifest->rows.size() - entry->num_samples);
    }
    if (file_category_ == FileCategory::TimeSeries && node_) {
        const auto time = node_->parameters.find("time_column");
        if (time != node_->parameters.end()) in.time_column = time->second;
    }
    in.bytes = loaded_memory_bytes_;
    in.bytes_estimate = loaded_memory_is_estimate_;
    in.load_seconds = last_load_elapsed_ms_ >= 0.0f ? last_load_elapsed_ms_ / 1000.0 : -1.0;
    if (node_) {
        const auto count = [this](const char* key) {
            const auto it = node_->parameters.find(key);
            try { return it == node_->parameters.end() ? -1 : std::stoi(it->second); } catch (...) { return -1; }
        };
        in.audit_errors = count("audit_errors");
        in.audit_warnings = count("audit_warnings");
    }
    if (!in.loading && !apply_success_ && !apply_status_message_.empty()) {
        in.failed = true;
        in.failure = apply_status_message_;
    }
    if (CloudSourceChosen()) {
        // The live choice when there is one, else what the graph remembers.
        std::string name = cloud_remembered_.file_name, dataset = cloud_remembered_.dataset_name;
        uint64_t size = cloud_remembered_.size_bytes;
        for (const auto& f : cloud_files_) {
            if (f.id != cloud_selected_file_) continue;
            name = f.name;
            size = static_cast<uint64_t>(f.size_bytes);
            for (const auto& d : cloud_datasets_) {
                if (d.id == cloud_selected_dataset_) dataset = d.name;
            }
        }
        in.cloud = true;
        in.source = name;
        in.kind = name.empty() ? std::string() : cyxwiz::CloudFileFormatWord(name) + " table";
        in.file_size = size;
        in.cloud_dataset = dataset;
        in.loaded = false;
    }
    in.hub = HubProviderName();
    in.hub_downloading = HubDownloading();
    const view::Strip strip = view::BuildStrip(in);

    const ImVec4 tone = strip.tone == view::LoadTone::Loaded    ? t.success
                        : strip.tone == view::LoadTone::Loading ? t.accent_text
                        : strip.tone == view::LoadTone::Failed  ? t.error
                                                                : t.warning;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(strip.title.c_str());
    ImGui::SameLine(0.0f, t.space_lg);
    ImGui::TextColored(tone, "%s", strip.state.c_str());
    if (!strip.detail.empty()) {
        ImGui::SameLine(0.0f, t.space_md);
        ImGui::TextColored(t.text_dim, "%s", strip.detail.c_str());
    }
    if (!strip.facts.empty()) {
        cyxwiz::ui::FlowRow row;
        for (const auto& fact : strip.facts) {
            const std::string text = fact.value + " " + fact.label;
            row.Next(ImGui::CalcTextSize(text.c_str()).x);
            ImGui::TextUnformatted(fact.value.c_str());
            ImGui::SameLine(0.0f, 4.0f);
            ImGui::TextColored(t.text_dim, "%s", fact.label.c_str());
        }
        if (!strip.usable.empty()) {
            row.Next(ImGui::CalcTextSize(strip.usable.c_str()).x);
            ImGui::TextColored(strip.all_usable ? t.success : t.warning, "%s", strip.usable.c_str());
            cyxwiz::ui::Tooltip(strip.all_usable ? "Every row can be trained on." : "The Columns tab says which cells cannot be read, and why.");
        }
    }
    if (!strip.note.empty())
        ImGui::TextColored(strip.note_warns ? t.warning : t.text_faint, "%s", strip.note.c_str());
    ImGui::PopTextWrapPos();
}

} // namespace gui
