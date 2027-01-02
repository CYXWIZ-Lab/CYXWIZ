// The Data Loader's dialog: the Checkpoints tab, with where the weights start
// from and what a weights file gives the graph.

#include "../core/file_dialogs.h"
#include "../core/live_graph_compile.h"
#include "../core/project_manager.h"
#include "../core/weight_file.h"
#include "../core/weight_match.h"
#include "data_loader_dialog.h"
#include "data_loader_widgets.h"
#include "icons.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <algorithm>
#include <filesystem>
#include <thread>

namespace gui {

using data_loader_ui::Field;

namespace {
constexpr const char* kCheckpoint = "initialize_from_checkpoint";
constexpr const char* kWeightsFile = "initialize_from_weights_file";
}  // namespace

// What the worker fills: the weights file read and matched to the graph.
struct DataLoaderDialog::WeightsProbe {
    std::atomic<bool> done{false};
    bool ok = false;
    std::string error;
    std::string file_name;
    cyxwiz::weight_match::Report report;
};

void DataLoaderDialog::LoadStartFrom() {
    start_from_ = !settings_.Text(kWeightsFile).empty() ? 2 : !settings_.Text(kCheckpoint).empty() ? 1 : 0;
    weights_probe_key_.clear();
    weights_view_ready_ = false;
    weights_error_.clear();
}

void DataLoaderDialog::KeepOneStart() {
    for (const auto& [choice, key] : {std::pair{1, kCheckpoint}, std::pair{2, kWeightsFile}}) {
        if (start_from_ == choice && !settings_.Text(key).empty()) continue;
        const auto saved = node_->parameters.find(key);
        if (saved != node_->parameters.end() && !saved->second.empty()) settings_.Remove(key);
        else settings_.Set(key, "");  // as it is without one
    }
}

void DataLoaderDialog::RenderCheckpoints() {
    Tick("Save the best validation checkpoint", "save_best_checkpoint");
    ImGui::TextDisabled("Saved whenever the validation loss improves.");
    Whole("Early stop patience", "early_stopping_patience", 0, 100000, "validation checks without improvement; 0 = off");
    Whole("Keep resume checkpoints", "keep_resume_checkpoints", 0, 100,
          "saved at each epoch end; Train > Resume a run... continues one; 0 = none");
    Whole("Checkpoint every (minutes)", "resume_checkpoint_every_minutes", 0, 1440,
          "inside a long epoch, so a crash costs minutes; 0 = only at epoch ends");
    Field("Checkpoint folder");
    std::string folder = settings_.Text("checkpoint_dir");
    if (cyxwiz::ui::TextField("##checkpoint_dir", &folder)) settings_.Set("checkpoint_dir", folder);
    ImGui::TextDisabled("Empty uses the project's checkpoints folder (.cyxwiz/checkpoints without a project).");
    RenderStartFrom();
}

// Start from: one choice, so a run cannot ask for a checkpoint and a file at once.
void DataLoaderDialog::RenderStartFrom() {
    static const char* const kChoices[] = {"Random weights", "A checkpoint of an earlier run", "A weights file"};
    Field("Start from");
    ImGui::SetNextItemWidth(320);
    ImGui::Combo("##start_from", &start_from_, kChoices, 3);
    const float browse = cyxwiz::ui::ButtonWidth("Browse...", cyxwiz::ui::ButtonSize::Regular);
    const float width = ImGui::GetContentRegionAvail().x - 190.0f - browse - ImGui::GetStyle().ItemSpacing.x;
    const char* hint = "Every layer starts from random weights.";
    if (start_from_ == 1) {
        Field("Checkpoint");
        std::string path = settings_.Text(kCheckpoint);
        if (cyxwiz::ui::TextField("##checkpoint", &path, width)) settings_.Set(kCheckpoint, path);
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...##checkpoint", true, nullptr, cyxwiz::ui::ButtonSize::Regular)) {
            // Start in the project's checkpoints folder when nothing is chosen yet.
            std::string start = path;
            if (start.empty()) {
                const std::string& root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
                if (!root.empty()) start = (std::filesystem::path(root) / "checkpoints").string();
            }
            if (auto picked = cyxwiz::FileDialogs::SelectFolder("Choose a checkpoint or run folder (.../train-<id>)",
                                                                start.empty() ? nullptr : start.c_str()))
                settings_.Set(kCheckpoint, *picked);
        }
        hint = "A checkpoint folder from an earlier run (e.g. .../train-<id>/best-0007), or the run's folder (its best). Its weights are this model's "
               "starting point and every layer keeps training on this data. Optimizer, schedule, epochs and seed "
               "start fresh. Layer names, shapes and the tokenizer must match.";
    } else if (start_from_ == 2) {
        Field("Weights file");
        std::string path = settings_.Text(kWeightsFile);
        if (cyxwiz::ui::TextField("##weights_file", &path, width)) settings_.Set(kWeightsFile, path);
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...", true, nullptr, cyxwiz::ui::ButtonSize::Regular)) {
            if (auto picked = cyxwiz::FileDialogs::OpenFile("Choose a weights file",
                                                            {{"Weight files", "pth,pt,safetensors"}, {"All Files", "*"}},
                                                            path.empty() ? nullptr : path.c_str()))
                settings_.Set(kWeightsFile, *picked);
        }
        hint = "A PyTorch state-dict (.pth, .pt) or a .safetensors file. A layer takes the entries named after its "
               "node (node conv1 takes conv1.weight). The file is only read, never run. Optimizer, schedule, epochs "
               "and seed start fresh.";
        RenderWeightsCard();
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", hint);
    ImGui::PopTextWrapPos();
    if (start_from_ == 2 && weights_report_open_ && weights_view_ready_) RenderWeightsReport();
}

// "What the file gives this graph": read and matched off the UI thread
// whenever the file or the compiled graph changes.
void DataLoaderDialog::RenderWeightsCard() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    namespace fs = std::filesystem;
    const cyxwiz::LiveGraphCompile* live = node_editor_ ? node_editor_->GetLiveCompile() : nullptr;
    std::string resolved = settings_.Text(kWeightsFile);
    const bool has_path = !resolved.empty();
    const bool compiled = live && live->ParametersCounted() && !live->WeightSlots().empty();

    // The path as the run resolves it (relative to the project).
    if (has_path && !fs::path(resolved).is_absolute()) {
        const std::string& root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
        if (!root.empty()) resolved = (fs::path(root) / resolved).lexically_normal().string();
    }
    // The file as it is now (size and write time) and the compile it is matched to.
    std::string key = resolved + "|" + std::to_string(live ? live->ResultSerial() : 0);
    if (has_path) {
        std::error_code ec;
        const auto size = fs::file_size(resolved, ec);
        const auto written = ec ? fs::file_time_type{} : fs::last_write_time(resolved, ec);
        if (!ec) key += "|" + std::to_string(size) + "|" + std::to_string(static_cast<long long>(written.time_since_epoch().count()));
    }
    if (has_path && compiled && key != weights_probe_key_ && (!weights_probe_ || weights_probe_->done)) {
        weights_probe_key_ = key;
        weights_view_ready_ = false;
        weights_error_.clear();
        auto probe = std::make_shared<WeightsProbe>();
        probe->file_name = fs::path(resolved).filename().string();
        weights_probe_ = probe;
        std::thread([probe, resolved, slots = live->WeightSlots()] {
            cyxwiz::weight_file::WeightFile file;
            // Names, shapes and types only: the card needs the words, not the values.
            probe->ok = cyxwiz::weight_file::Read(resolved, file, probe->error, false);
            if (probe->ok) {
                probe->report = cyxwiz::weight_match::Match(file, slots);
                probe->report.tensors.clear();
            }
            probe->done = true;
        }).detach();
    }
    if (weights_probe_ && weights_probe_->done && !weights_view_ready_ && weights_error_.empty()) {
        if (weights_probe_->ok) {
            weights_view_ = cyxwiz::BuildWeightReportView(weights_probe_->report, weights_probe_->file_name);
            weights_view_ready_ = true;
            if (weights_view_.loaded == 0)
                weights_error_ = "No layer of this graph matches the file, so a run would stop. A layer takes the "
                                 "entries named after its node.";
        } else {
            weights_error_ = weights_probe_->error;
        }
    }

    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
    if (ImGui::BeginChild("##weights_card", ImVec2(0, 0),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding)) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "What the file gives this graph");
        if (!has_path) {
            ImGui::TextColored(t.text_dim, "Choose a file to see which layers take their weights.");
        } else if (!compiled) {
            ImGui::TextColored(t.text_dim, "The match is shown once the graph compiles (it is still compiling, has an "
                                           "error, or has no layer with weights).");
        } else if (weights_probe_ && !weights_probe_->done) {
            ImGui::TextColored(t.running, "Reading the file...");
        } else {
            if (weights_view_ready_) {
                ImGui::TextColored(t.text_dim, "%s", weights_view_.file_line.c_str());
                if (weights_view_.loaded > 0) {
                    ImGui::TextColored(t.success, ICON_FA_CIRCLE_CHECK);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(weights_view_.loaded_line.c_str());
                }
                for (const auto& line : weights_view_.fresh_lines) {
                    ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(line.c_str());
                }
                if (!weights_view_.unused_line.empty())
                    ImGui::TextColored(t.text_dim, "%s", weights_view_.unused_line.c_str());
            }
            if (!weights_error_.empty()) {
                ImGui::TextColored(t.caution, ICON_FA_TRIANGLE_EXCLAMATION);
                ImGui::SameLine();
                ImGui::TextUnformatted(weights_error_.c_str());
            }
            if (weights_view_ready_ &&
                cyxwiz::ui::LinkButton(weights_report_open_ ? "Hide the match report" : "Match report"))
                weights_report_open_ = !weights_report_open_;
        }
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

// One row per layer of the graph, and the file's entries no layer took.
void DataLoaderDialog::RenderWeightsReport() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    const struct { const char* label; size_t count; } chips[] = {
        {"All layers", weights_view_.layers}, {"Loaded", weights_view_.loaded},
        {"Starts fresh", weights_view_.fresh}, {"In the file only", weights_view_.file_only}};
    for (int i = 0; i < 4; ++i) {
        if (i) ImGui::SameLine();
        const std::string count = std::to_string(chips[i].count);
        const std::string id = std::string("##weights_filter_") + std::to_string(i);
        if (cyxwiz::ui::FilterChip(id.c_str(), chips[i].label, count.c_str(), weights_report_filter_ == i))
            weights_report_filter_ = i;
    }
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg;
    const float height = std::max(160.0f, ImGui::GetContentRegionAvail().y - ImGui::GetTextLineHeightWithSpacing() * 3.0f);
    if (ImGui::BeginTable("##weights_report", 5, flags, ImVec2(0, height))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Node", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Layer", ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableSetupColumn("Entries in the file", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        ImGui::TableSetupColumn("Shape in the graph", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthStretch, 2.6f);
        ImGui::TableHeadersRow();
        for (const auto& row : weights_view_.rows) {
            if (!cyxwiz::WeightReportRowShown(row, weights_report_filter_)) continue;
            ImGui::TableNextRow();
            const auto cell = [](const std::string& text) {
                ImGui::TableNextColumn();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextUnformatted(text.c_str());
                ImGui::PopTextWrapPos();
            };
            cell(row.node);
            cell(row.layer);
            cell(row.entries);
            cell(row.shapes);
            ImGui::TableNextColumn();
            const ImVec4 colour = row.kind == cyxwiz::WeightReportRow::Kind::Loaded
                                      ? t.success
                                      : row.kind == cyxwiz::WeightReportRow::Kind::Fresh ? t.warning : t.text_dim;
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(colour, "%s", row.result.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndTable();
    }
    ImGui::TextColored(t.text_dim, "Convolution kernels are stored [out, in, h, w] in a PyTorch file and [h, w, in, out] "
                                   "here; the loader turns them.");
}

}  // namespace gui
