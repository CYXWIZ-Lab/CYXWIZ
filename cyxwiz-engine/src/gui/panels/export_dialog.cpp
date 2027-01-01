#include "export_dialog.h"
#include "../icons.h"
#include "../../core/file_dialogs.h"
#include <imgui.h>
#include <imgui_stdlib.h>
#include "../../core/training_manager.h"
#include <spdlog/spdlog.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/optimizer.h>
#include "../../core/training_executor.h"
#include "../ui_buttons.h"
#include "../ui_platform.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/guarded_extension_module.h"
#include "../../core/model_export_presentation.h"
#include "../../core/project_manager.h"
#include <algorithm>
#include <cfloat>
#include <filesystem>
#include <stdexcept>

namespace cyxwiz {

namespace {
#ifdef CYXWIZ_HAS_ONNX_EXPORT
constexpr bool kOnnxBuilt = true;
#else
constexpr bool kOnnxBuilt = false;
#endif
}  // namespace

ExportDialog::ExportDialog()
    : Panel("Export Model", false) {
}

ExportDialog::~ExportDialog() {
    // Wait for export thread to finish
    if (export_thread_ && export_thread_->joinable()) {
        export_thread_->join();
    }
}

void ExportDialog::Open(ModelFormat initial_format) {
    is_open_ = true;
    // Reopened during an export: its progress stays on screen.
    if (IsExporting()) return;
    show_result_ = false;
    export_progress_ = 0;
    export_total_ = 0;
    selected_format_ = initial_format;
    unavailable_ = model_export::UnavailableReason(initial_format, kOnnxBuilt, OnnxWritable());
    include_training_history_ = true;
    include_graph_ = graph_ && !graph_->json.empty();
    const std::string path = graph_ ? graph_->path : std::string{};
    output_path_ = model_export::DefaultPath(ProjectManager::Instance().GetProjectRoot(), path, selected_format_);
    model_name_ = model_export::DefaultName(trained_metadata_.model_name, path);
    author_ = trained_metadata_.author;
    description_ = trained_metadata_.description;
}

void ExportDialog::Close() {
    is_open_ = false;
}

void ExportDialog::SetModelData(
    std::shared_ptr<IExecutableModel> model,
    std::shared_ptr<const Optimizer> optimizer,
    std::shared_ptr<const TrainingMetrics> metrics,
    std::shared_ptr<const ModelExportGraph> graph,
    ExportOptions trained_metadata,
    std::optional<ProcessDeviceSelection> model_device
) {
    if (IsExporting()) return;
    model_ = std::move(model);
    // Inspect module kinds once per run snapshot. Shape and parameter
    // validation stays on the export worker.
    has_extension_ = false;
    if (model_) {
        for (size_t i = 0; i < model_->LayerCount(); ++i) {
            if (dynamic_cast<const GuardedExtensionModule*>(model_->LayerModule(i))) {
                has_extension_ = true;
                break;
            }
        }
    }
    onnx_writable_ = !has_extension_ && (LayerStack() || model_->HeadCount() == 1);
    onnx_input_ = model_ ? ModelExporter::DescribeOnnxInput(*model_) : ModelExporter::OnnxInput{};
    model_device_ = model_device;
    optimizer_ = std::move(optimizer);
    metrics_ = std::move(metrics);
    graph_ = std::move(graph);
    trained_metadata_ = std::move(trained_metadata);
}

bool ExportDialog::LayerStack() const {
    return !model_ || model_->AsSequentialModel() != nullptr;
}


void ExportDialog::Render() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (completion_pending_.exchange(false)) {
        show_result_ = true;
        if (export_complete_callback_) {
            try {
                static const std::string empty_graph;
                export_complete_callback_(last_result_, export_options_, graph_ ? graph_->hash : 0,
                                          graph_ ? graph_->json : empty_graph, optimizer_ != nullptr, metrics_ != nullptr);
            } catch (const std::exception& e) {
                spdlog::warn("Could not inspect the model export: {}", e.what());
                inspection_failed_ = true;
            } catch (...) {
                spdlog::warn("Could not inspect the model export");
                inspection_failed_ = true;
            }
        }
        is_exporting_ = false;
    }
    if (!is_open_) {
        if (!IsExporting() && model_) {
            // A hidden panel must not keep a previous run's weights resident.
            SetModelData(nullptr, nullptr, nullptr, nullptr);
            export_options_ = {};
        }
        return;
    }

    ImGui::SetNextWindowSize(ImVec2(560, 460), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    if (ImGui::Begin("Export model###export_model", &is_open_, ImGuiWindowFlags_NoCollapse)) {
        if (is_exporting_) {
            RenderProgress();
        } else if (show_result_) {
            const bool ok = last_result_.success;
            ImGui::TextColored(ok ? t.success : t.error,
                               ok ? ICON_FA_CIRCLE_CHECK " Exported" : ICON_FA_CIRCLE_XMARK " The export failed");
            ImGui::Spacing();
            if (ok) {
                std::vector<ui::KeyValue> rows;
                for (const auto& [key, value] : model_export::ResultRows(last_result_)) rows.push_back({key, value});
                ui::FactsTable("##export_result", rows);
                if (inspection_failed_)
                    ImGui::TextColored(t.warning, "The file was exported but its inspection failed.");
            } else {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextUnformatted(last_result_.error_message.c_str());
                ImGui::PopTextWrapPos();
            }
            ImGui::Spacing();
            if (ok && ui::SecondaryButton("Show in folder", true, nullptr, ui::ButtonSize::Small))
                ui::ShowInFileManager(last_result_.output_path);
            const float right = ui::ButtonWidth("Close", ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x +
                                ui::ButtonWidth(ok ? "Export another" : "Try again", ui::ButtonSize::Regular);
            ui::SameLineRight(right);
            if (ui::SecondaryButton(ok ? "Export another" : "Try again", true, nullptr, ui::ButtonSize::Regular))
                show_result_ = false;
            ImGui::SameLine();
            if (ui::PrimaryButton("Close")) Close();
        } else if (!model_) {
            ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION " No trained model");
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "Train the graph first; the trained model is what gets exported.");
            ImGui::PopTextWrapPos();
            ImGui::Spacing();
            if (ui::PrimaryButton("Close")) Close();
        } else if (!unavailable_.empty()) {
            ImGui::TextWrapped("%s", unavailable_.c_str());
            if (ui::SecondaryButton("Choose another format", true, nullptr, ui::ButtonSize::Regular))
                Open(ModelFormat::CyxModel);
            ImGui::SameLine();
            if (ui::PrimaryButton("Close")) Close();
        } else {
            const float footer_h = ui::ButtonHeight(ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.y * 2.0f;
            ImGui::BeginChild("##export_form", ImVec2(0.0f, -footer_h));
            RenderFormatSelection();
            RenderOptions();
            RenderMetadata();
            ImGui::EndChild();
            RenderButtons();
        }
    }
    ImGui::End();
}

void ExportDialog::RenderFormatSelection() {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto choices = model_export::AvailableFormats(kOnnxBuilt, OnnxWritable());
    std::vector<const char*> labels;
    int selected = 0;
    for (size_t i = 0; i < choices.size(); ++i) {
        labels.push_back(choices[i].label.c_str());
        if (choices[i].format == selected_format_) selected = static_cast<int>(i);
    }
    ImGui::TextColored(t.text_dim, "Format");
    if (ui::SegmentedControl("##export_format", labels.data(), static_cast<int>(labels.size()), &selected)) {
        selected_format_ = choices[static_cast<size_t>(selected)].format;
        output_path_ = model_export::WithExtension(output_path_, selected_format_);
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", choices[static_cast<size_t>(selected)].description.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
}

void ExportDialog::RenderOptions() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "File");
    const float browse = ui::ButtonWidth("Browse...", ui::ButtonSize::Small);
    const float field = ImGui::GetContentRegionAvail().x - browse - ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetNextItemWidth((std::max)(120.0f, field));
    ImGui::InputText("##output_path", &output_path_);
    ImGui::SameLine();
    if (ui::SecondaryButton("Browse...", true, nullptr, ui::ButtonSize::Small)) {
        const std::filesystem::path current(output_path_);
        const std::string folder = current.has_parent_path() ? current.parent_path().string() : std::string();
        const std::string name = current.has_filename() ? current.filename().string()
                                                        : "model" + GetFormatExtension(selected_format_);
        const std::string extension = GetFormatExtension(selected_format_).substr(1);
        const auto path = FileDialogs::SaveFile("Export model", {{extension + " files", extension}, {"All Files", "*"}},
                                                folder.empty() ? nullptr : folder.c_str(), name.c_str());
        if (path) {
            output_path_ = model_export::WithExtension(*path, selected_format_);
        }
    }
    ImGui::Spacing();
    if (selected_format_ == ModelFormat::CyxModel) {
        ImGui::TextColored(t.text_dim, "Include");
        // A graph with branches, and an extension node, are rebuilt from
        // the graph: always included.
        const bool graph_required = !LayerStack() || has_extension_;
        const bool has_graph = graph_ && !graph_->json.empty();
        if (graph_required) include_graph_ = has_graph;
        ImGui::BeginDisabled(graph_required || !has_graph);
        ImGui::Checkbox("Graph", &include_graph_);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(!has_graph ? "This run has no captured graph. Export weights only or reload the checkpoint."
                              : !graph_required ? "The node graph, to open and edit it in CyxWiz."
                              : LayerStack()  ? "Always included: extension nodes are rebuilt from the graph."
                                              : "Always included: a graph with branches is rebuilt from its graph.");
        ImGui::SameLine();
        ImGui::Checkbox("Training history", &include_training_history_);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Loss and accuracy per epoch, with the run's own measure (a C-index) when it has one, "
                              "and the epoch the run judged best.");
    } else if (selected_format_ == ModelFormat::ONNX) {
        ImGui::TextColored(t.text_dim, "Opset version");
        ImGui::SetNextItemWidth(100);
        ImGui::InputInt("##opset", &opset_version_);
        opset_version_ = std::clamp(opset_version_, onnx_input_.minimum_opset, 20);
        if (onnx_input_.token_ids)
            ImGui::TextWrapped("Use Int32 token IDs with the trained sequence length. The batch size can vary.");
        else if (onnx_input_.attention || !LayerStack())
            ImGui::TextWrapped("Use fixed Float32 sample shapes. The batch size can vary.");
        if (model_ && model_->ReadsSequenceLengths()) {
            if (onnx_input_.token_ids && model_->TokenPadId())
                ImGui::TextWrapped("Attention reads up to the first padding ID (%lld). Right-pad shorter rows.",
                                   static_cast<long long>(*model_->TokenPadId()));
            else
                ImGui::TextWrapped("Padded attention needs one Int64 length per sample for each padded input.");
        }
    }
    ImGui::Spacing();
}

void ExportDialog::RenderMetadata() {
    const ui::Tokens& t = ui::CurrentTokens();
    const float width = ImGui::GetContentRegionAvail().x;
    ImGui::TextColored(t.text_dim, "Name");
    ImGui::SetNextItemWidth(width);
    ImGui::InputText("##model_name", &model_name_);
    ImGui::TextColored(t.text_dim, "Author (optional)");
    ImGui::SetNextItemWidth(width);
    ImGui::InputText("##author", &author_);
    ImGui::TextColored(t.text_dim, "Description (optional)");
    ImGui::InputTextMultiline("##description", &description_, ImVec2(width, 60));
}

void ExportDialog::RenderProgress() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text, ICON_FA_SPINNER " Exporting");
    const int progress = export_progress_.load();
    const int total = export_total_.load();
    ImGui::ProgressBar(total > 0 ? static_cast<float>(progress) / total : 0.0f, ImVec2(-FLT_MIN, 0));
    std::lock_guard<std::mutex> lock(status_mutex_);
    ImGui::TextColored(t.text_dim, "%s", export_status_.c_str());
}

void ExportDialog::RenderButtons() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (model_) ImGui::TextColored(t.text_dim, "%zu layers%s", model_->LayerCount(), LayerStack() ? "" : ", with branches");
    const bool can_export = !output_path_.empty() && model_ && !IsExporting();
    const float right = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x +
                        ui::ButtonWidth("Export", ui::ButtonSize::Regular);
    if (model_) ui::SameLineRight(right);
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) Close();
    ImGui::SameLine();
    if (ui::PrimaryButton("Export", can_export, "Choose a file to export to")) StartExport();
}

void ExportDialog::StartExport() {
    if (!model_ || IsExporting()) return;
    show_result_ = false;
    export_progress_ = 0;
    inspection_failed_ = false;
    export_total_ = 6;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        export_status_.clear();
    }

    // The dialog cannot switch runs until Render dispatches completion.
    // Share the immutable training document and read the selected options
    // in place instead of copying both into the worker and back again.
    export_options_ = trained_metadata_;
    export_options_.format = selected_format_;
    export_options_.include_optimizer_state = false;
    export_options_.include_training_history = include_training_history_;
    export_options_.include_graph = include_graph_;
    export_options_.compress = false;
    export_options_.onnx_opset_version = opset_version_;
    export_options_.quantization = Quantization::None;
    if (!model_name_.empty()) export_options_.model_name = model_name_;
    export_options_.author = author_;
    export_options_.description = description_;

    if (export_thread_ && export_thread_->joinable()) export_thread_->join();
    is_exporting_ = true;
    try {
        export_thread_ = std::make_unique<std::thread>([this] {
            try {
                if (selected_format_ == ModelFormat::CyxModel && (!LayerStack() || has_extension_) &&
                    (!graph_ || graph_->json.empty()))
                    throw std::runtime_error("This model requires its original training graph. Export weights only "
                                             "or reopen the trained run.");
                if (model_device_) {
                    // A new thread can start on a different ArrayFire backend.
                    const auto activation = Device(model_device_->type, model_device_->device_id).ActivateExact(false);
                    if (!activation.success)
                        throw std::runtime_error("Could not activate the trained model's device. " + activation.message);
                }
                const auto progress = [this](int current, int total, const std::string& status) {
                    export_progress_ = current;
                    export_total_ = total;
                    std::lock_guard<std::mutex> lock(status_mutex_);
                    export_status_ = status;
                };
                const std::string empty_graph;
                ModelExporter exporter;
                last_result_ = exporter.Export(*model_, optimizer_.get(), metrics_.get(),
                                               graph_ ? graph_->json : empty_graph, output_path_,
                                               export_options_, progress);
            } catch (const std::exception& e) {
                last_result_ = {};
                last_result_.error_message = e.what();
            } catch (...) {
                last_result_ = {};
                last_result_.error_message = "Unexpected error while exporting the trained model.";
            }
            if (last_result_.success) spdlog::info("Model exported successfully to {}", last_result_.output_path);
            else spdlog::error("Model export failed: {}", last_result_.error_message);
            completion_pending_ = true;
        });
    } catch (const std::exception& e) {
        last_result_ = {};
        last_result_.error_message = e.what();
        completion_pending_ = true;
    }
}

} // namespace cyxwiz
