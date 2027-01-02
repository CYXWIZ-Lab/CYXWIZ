// The Properties panel (TOFIX129 A7). Draws the PropertiesView of
// core/properties_presentation: header, Settings (the node's parameters with
// their truth on each row), the AS COMPILED and fusion cards, Advanced. The
// view is rebuilt only when the node, the graph, the compile or an edit
// changes; every other frame draws the cached one.
#include "../core/preference_presentation.h"
#include "properties.h"
#include "../core/dense_optimizer_node.h"
#include "../core/label_vocabulary.h"
#include "properties_contract.h"
#include "properties_node_editors.h"
#include "properties_parameter_rules.h"
#include "properties_rows.h"
#include "properties_sql_step.h"
#include "../core/data_studio_presentation.h"
#include "sql_workbench.h"
#include "properties_truth.h"
#include "../core/arrow_dataset.h"
#include "../core/audio_input_presentation.h"
#include "../core/fitted_step.h"
#include "../core/training_manager.h"
#include "../core/data_loader_facts.h"
#include "../core/data_registry.h"
#include "../core/extension_node_metadata.h"
#include "../core/file_dialogs.h"
#include "../core/fitted_state_link.h"
#include "../core/fitted_state_presentation.h"
#include "../core/live_graph_compile.h"
#include "../core/normalize_from_training.h"
#include "../core/normalize_statistics.h"
#include "../core/training_manager.h"
#include "../core/parquet_backed_dataset.h"
#include "../core/rl_graph_compile.h"
#include "../core/dashboard/dashboard_model.h"
#include "../core/plot/plot_model.h"
#include "../core/prepared_audio_set.h"
#include "plot/plot_image_source.h"
#include "plot/plot_window.h"
#include "../core/transformer_configuration_policy.h"
#include "icons.h"
#include "ui_buttons.h"
#include "ui_fonts.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "data_loader_dialog.h"
#include "node_editor.h"
#include "node_config_dialog.h"
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_stdlib.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace gui {

namespace {

using cyxwiz::properties_view::ChipKind;
using cyxwiz::properties_view::SettingsRoute;

std::string ParamOrEmpty(const MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

properties_truth::DatasetTruthFact BuildDatasetTruthFact(const MLNode& node) {
    properties_truth::DatasetTruthFact fact;
    fact.dataset_name = ParamOrEmpty(node, "dataset_name");
    if (fact.dataset_name.empty()) {
        fact.dataset_name = ParamOrEmpty(node, "dataset");
    }
    if (fact.dataset_name.empty()) {
        return fact;
    }

    auto& registry = cyxwiz::DataRegistry::Instance();
    if (const auto* text = registry.GetTextDatasetEntry(fact.dataset_name)) {
        fact.found = true;
        fact.backing_store = "TextDataset";
        fact.rows = text->num_samples;
        fact.has_labels = text->has_labels;
        fact.has_label_column_metadata = !text->label_column.empty();
        fact.label_column = text->label_column;
        fact.has_class_count = true;
        fact.class_count = text->num_classes;
        return fact;
    }

    if (auto arrow_dataset = registry.GetArrowDataset(fact.dataset_name)) {
        fact.found = true;
        fact.backing_store = "Arrow";
        fact.rows = static_cast<size_t>(std::max<int64_t>(0, arrow_dataset->GetNumRows()));
        fact.columns = arrow_dataset->GetColumnNames();
        fact.has_labels = !ParamOrEmpty(node, "label_column").empty() ||
                          !ParamOrEmpty(node, "text_label_column").empty();
        // The label's classes as the run's label policy reads them (TOFIX242
        // 2.7f): 1..3 is 3 classes, -1 / +1 is 2. Kept per table and column.
        std::string why_not;
        if (const auto classes = cyxwiz::LabelClassCount(arrow_dataset->GetArrowTable(), ParamOrEmpty(node, "label_column"),
                                                         &why_not)) {
            fact.has_class_count = true;
            fact.class_count = *classes;
        } else if (!why_not.empty()) {
            fact.message = "The label is not classes: " + why_not + ". It suits a regression loss.";
        }
        return fact;
    }

    if (auto parquet_dataset = registry.GetParquetBackedDataset(fact.dataset_name)) {
        fact.found = true;
        fact.backing_store = "Parquet";
        fact.rows = static_cast<size_t>(std::max<int64_t>(0, parquet_dataset->GetNumRows()));
        fact.columns = parquet_dataset->GetColumnNames();
        fact.has_labels = !ParamOrEmpty(node, "label_column").empty() ||
                          !ParamOrEmpty(node, "text_label_column").empty();
        return fact;
    }

    if (const auto* image = registry.GetImageDatasetEntry(fact.dataset_name)) {
        fact.found = true;
        fact.backing_store = "ImageDataset";
        fact.rows = image->num_images;
        fact.has_labels = true;
        fact.has_class_count = true;
        fact.class_count = image->num_classes;
        return fact;
    }

    if (const auto audio = registry.CopyAudioDatasetEntry(fact.dataset_name)) {
        fact.found = true;
        fact.backing_store = "AudioDataset";
        fact.rows = audio->num_samples;
        fact.has_labels = audio->labeled_subdirs || !audio->label_col.empty();
        fact.has_label_column_metadata = !audio->label_col.empty();
        fact.label_column = audio->label_col;
        fact.has_class_count = !audio->Unlabeled();
        fact.class_count = audio->num_classes;
        if (audio->Unlabeled()) fact.message = "The recordings have no labels.";
        return fact;
    }

    if (registry.HasDataset(fact.dataset_name)) {
        auto handle = registry.GetDataset(fact.dataset_name);
        if (handle.IsValid()) {
            const auto info = handle.GetInfo();
            fact.found = true;
            fact.backing_store = "Dataset";
            fact.rows = info.num_samples;
            fact.has_labels = info.num_classes > 0;
            fact.has_class_count = true;
            fact.class_count = info.num_classes;
            return fact;
        }
    }

    fact.message = "Dataset '" + fact.dataset_name + "' is not loaded.";
    return fact;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

// A section header in the panel: a tinted bar with a triangle, remembering
// its open state per panel (not per node).
bool Section(const char* label, bool& open) {
    ImGui::SetNextItemOpen(open, ImGuiCond_Always);
    const bool now_open = ImGui::CollapsingHeader(label);
    open = now_open;
    return now_open;
}

}  // namespace

Properties::Properties() : show_window_(true) {
}

Properties::~Properties() = default;

void Properties::SetSelectedNode(MLNode* node) {
    selected_node_ = node;
    selected_node_id_ = node ? node->id : -1;
}

bool Properties::ConfigureNode(MLNode* node) {
    if (!node) {
        return false;
    }
    // A Plot node opens its Plot window, owned by the node editor.
    if ((node->type == NodeType::Plot || node->type == NodeType::Dashboard) && node_editor_) {
        node_editor_->OpenNodeConfiguration(node->id);
        return true;
    }
    SetSelectedNode(node);
    show_window_ = true;
    if (node_editor_) node_editor_->Navigation().FocusInspector(StudioPage::Properties);

    auto& factory = NodeConfigDialogFactory::Instance();
    if (!factory.HasDialog(node->type)) {
        return false;
    }
    active_dialog_ = factory.CreateDialog(node);
    if (!active_dialog_) {
        return false;
    }
    dialog_node_id_ = node->id;
    active_dialog_->SetNodeEditor(node_editor_);
    if (auto* workbench = dynamic_cast<SqlWorkbenchDialog*>(active_dialog_.get())) {
        workbench->SetOpenTableCallback(open_table_);
    }
    if (auto* loader = dynamic_cast<DataLoaderDialog*>(active_dialog_.get())) loader->SetRunHooks(loader_hooks_);
    active_dialog_->Open();
    return true;
}

void Properties::ClearSelection() {
    SetSelectedNode(nullptr);
}

void Properties::ClearNodeReferences() {
    SetSelectedNode(nullptr);
    active_dialog_.reset();
    view_valid_ = false;
}

void Properties::SetBackendPlacementFacts(
    std::vector<properties_truth::BackendPlacementTruthFact> facts) {
    backend_placement_facts_ = std::move(facts);
    ++facts_serial_;
}

void Properties::ClearBackendPlacementFacts() {
    backend_placement_facts_.clear();
    ++facts_serial_;
}

// ---------------------------------------------------------------------------
// The view

void Properties::RefreshDatasetFacts() {
    // Registry probes (up to seven locks per Data Input) at most once a second.
    const auto now = std::chrono::steady_clock::now();
    if (facts_time_ != std::chrono::steady_clock::time_point{} && now - facts_time_ < std::chrono::seconds(1)) return;
    facts_time_ = now;
    std::vector<properties_truth::DatasetTruthFact> facts;
    if (node_editor_) {
        for (const auto& graph_node : node_editor_->GetNodes()) {
            if (graph_node.type != NodeType::DataInput) continue;
            auto fact = BuildDatasetTruthFact(graph_node);
            if (!fact.dataset_name.empty()) facts.push_back(std::move(fact));
        }
    } else if (selected_node_ && selected_node_->type == NodeType::DataInput) {
        facts.push_back(BuildDatasetTruthFact(*selected_node_));
    }
    // Only a change bumps the serial, so the view is not rebuilt every second.
    bool same = facts.size() == dataset_facts_.size();
    for (size_t i = 0; same && i < facts.size(); ++i) {
        const auto& a = facts[i];
        const auto& b = dataset_facts_[i];
        same = a.dataset_name == b.dataset_name && a.found == b.found && a.rows == b.rows &&
               a.columns.size() == b.columns.size() && a.backing_store == b.backing_store &&
               a.class_count == b.class_count && a.label_column == b.label_column;
    }
    if (!same) {
        dataset_facts_ = std::move(facts);
        ++facts_serial_;
    }
    // A run prepared recordings: a Voice Activity says what it kept of them.
    if (const uint64_t known = cyxwiz::KnownVoiceActivitySerial(); known != voice_activity_serial_) {
        voice_activity_serial_ = known;
        ++facts_serial_;
    }
}

void Properties::RefreshView(MLNode& node) {
    RefreshDatasetFacts();
    RefreshLoaderFacts(node);
    cyxwiz::properties_view::Key key;
    key.node_id = node.id;
    key.graph_revision = live_compile_ ? live_compile_->GraphRevision() : 0;
    key.compile_serial = live_compile_ ? live_compile_->ResultSerial() + (live_compile_->ParametersCounting() ? 1u << 20 : 0) +
                                             (live_compile_->ParametersCounted() ? 1u << 21 : 0) +
                                             (static_cast<uint64_t>(live_compile_->State()) << 24)
                                       : 0;
    key.edit_serial = edit_serial_;
    key.facts_serial = facts_serial_;
    if (view_valid_ && key == view_key_) return;

    BuildView(node, view_metadata_, view_);
    preference_tokenizer_ = -1;
    if (node.type == NodeType::PreferencePairLoss && node_editor_) {
        // Resolve the selected loss on a graph revision, never by array order.
        std::vector<std::pair<int, int>> edges;
        for (const auto& link : node_editor_->GetLinks()) edges.emplace_back(link.from_node, link.to_node);
        std::vector<int> tokenizers;
        for (const auto& candidate : node_editor_->GetNodes())
            if (candidate.type == NodeType::TextTokenizer) tokenizers.push_back(candidate.id);
        preference_tokenizer_ = cyxwiz::preference::UniqueTokenizer(node.id, edges, tokenizers);
    }
    view_key_ = key;
    view_valid_ = true;
}

// The settings view of `node` (its metadata kept in `metadata`: the view's
// rows point into it), from the graph, the compile and the dataset facts.
void Properties::BuildView(MLNode& node, std::optional<cyxwiz::NodeMetadata>& metadata_out, View& view_out) {
    metadata_out = cyxwiz::ResolveNodeMetadata(node);
    const cyxwiz::NodeMetadata* metadata = metadata_out ? &*metadata_out : nullptr;

    properties_truth::NodeTruthContext truth_context;
    if (node_editor_) {
        truth_context.nodes = &node_editor_->GetNodes();
        truth_context.links = &node_editor_->GetLinks();
    }
    if (!backend_placement_facts_.empty()) truth_context.backend_placements = &backend_placement_facts_;
    if (!dataset_facts_.empty()) truth_context.dataset_facts = &dataset_facts_;
    // Parameters the node type declares are current, not stale (TOFIX146).
    std::set<std::string> declared_parameters;
    if (metadata) {
        for (const auto& param : metadata->parameters) declared_parameters.insert(param.name);
    }
    truth_context.declared_parameters = &declared_parameters;

    cyxwiz::properties_view::Inputs in;
    in.node = &node;
    in.metadata = metadata;
    in.nodes = node_editor_ ? &node_editor_->GetNodes() : nullptr;
    std::vector<NodeLink> links;
    in.links = node_editor_ ? &node_editor_->LinksOn(node.id, links) : nullptr;
    in.truth = properties_truth::ResolveNodeTruth(node, truth_context);
    const std::string dataset_name = ParamOrEmpty(node, "dataset_name").empty() ? ParamOrEmpty(node, "dataset") : ParamOrEmpty(node, "dataset_name");
    for (const auto& fact : dataset_facts_) {
        if (fact.dataset_name == dataset_name) in.dataset = &fact;
    }
    in.has_dialog = ShouldShowOpenDialogButton(node.type);
    in.custom_editor = properties_contract::IsCustomPropertiesNode(metadata);
    in.dialog_only = properties_contract::IsDialogOnlyPropertiesNode(metadata);

    if (node.type == NodeType::DataLoader && loader_facts_ && loader_facts_node_ == node.id) {
        in.loader_data = &loader_facts_->Facts();
    }

    cyxwiz::CompiledNodeInputs compiled;
    if (node_editor_) {
        compiled.type_label = metadata ? metadata->name : std::string();
        if (live_compile_) {
            compiled.state = live_compile_->State();
            compiled.config = live_compile_->Config();
            compiled.layer_parameters = live_compile_->LayerParameters();
            compiled.parameters_counted = live_compile_->ParametersCounted();
            compiled.parameters_counting = live_compile_->ParametersCounting();
        }
        compiled.data_pipeline = node_editor_->GetExecutionMode() == gui::ExecutionMode::DuckDBPipeline;
        compiled.data_loaded = std::any_of(dataset_facts_.begin(), dataset_facts_.end(),
                                           [](const properties_truth::DatasetTruthFact& f) { return f.found; });
        in.compiled = &compiled;
    }

    view_out = cyxwiz::properties_view::Build(in);
}

void Properties::BuildSettingsRows(MLNode& node, SettingsRows& settings) {
    RefreshDatasetFacts();
    BuildView(node, settings.metadata, settings.view);
}

void Properties::RenderSettingsRows(MLNode& node, const SettingsRows& settings) {
    ImGui::PushID(node.id);
    RenderMetadataRows(node, settings.view);
    ImGui::PopID();
}

// ---------------------------------------------------------------------------
// Render

void Properties::Render() {
    if (!show_window_) return;

    // A node added since the editor named this one can have moved its list
    if (node_editor_ && selected_node_id_ >= 0) selected_node_ = node_editor_->GetNodeForConfiguration(selected_node_id_);

    if (ImGui::Begin("Properties", &show_window_)) {
        if (!selected_node_) {
            RenderEmpty();
        } else {
            MLNode& node = *selected_node_;
            RefreshView(node);
            shown_truth_keys_.clear();
            properties_rows::BeginFrame(&view_, &shown_truth_keys_, settings_details_open_.count(node.id) > 0);

            // Scope every widget below by node: parameter widgets are keyed by
            // parameter name, so without this two nodes of the same type share
            // widget IDs, and a text box still active when the selection
            // changes writes its buffer into the newly selected node.
            ImGui::PushID(node.id);
            const bool settings = !node_editor_ || node_editor_->Navigation().DrawInspector(*node_editor_, node);
            // SQL steps and subgraphs have their own views; an SQL step keeps
            // the generic sections under its Details (TOFIX146).
            const cyxwiz::NodeMetadata* metadata = view_metadata_ ? &*view_metadata_ : nullptr;
            if (!settings) {
                if (node_editor_->Navigation().InspectorPage() == StudioPage::Debugger)
                    RenderCompiledCard(node);
            } else if (node.type == NodeType::SQLQuery) {
                RenderSqlStep(node, metadata);
            } else if (node.type == NodeType::Subgraph) {
                RenderSubgraph(node, metadata);
            } else {
                RenderGenericSections(node);
            }
            ImGui::PopID();
            properties_rows::BeginFrame(nullptr, nullptr, false);
        }
    }
    ImGui::End();

    // Render active configuration dialog (if open)
    if (active_dialog_ && active_dialog_->IsOpen()) {
        // A node added while the dialog is open (a download adds Data Inputs)
        // can move the editor's node list.
        if (MLNode* node = node_editor_ ? node_editor_->GetNodeForConfiguration(dialog_node_id_) : nullptr)
            active_dialog_->RebindNode(node);
        if (!active_dialog_->Render()) {
            // Dialog was closed
            active_dialog_.reset();
        }
    }
}

void Properties::RenderGenericSections(MLNode& node) {
    RenderHeader(node);
    if (node.type == NodeType::PreferencePairLoss) RenderPreferenceSetup(node);
    RenderSettings(node);
    RenderInsideLayer();
    RenderLastRun(node);
    RenderWhatItDoes(node);
    RenderCompiledCard(node);
    RenderFusionCard(node);
    RenderAdvanced(node);
}

void Properties::RenderPreferenceSetup(const MLNode& node) {
    if (!ImGui::CollapsingHeader("Preference setup", ImGuiTreeNodeFlags_DefaultOpen)) return;
    const auto* cfg = live_compile_ && live_compile_->State() == cyxwiz::LiveCompileState::Compiled
                          ? live_compile_->Config() : nullptr;
    if (cfg && cfg->loss_node_id != node.id) cfg = nullptr;
    ImGui::PushTextWrapPos(0);
    auto* tokenizer = node_editor_ && preference_tokenizer_ >= 0
                          ? node_editor_->GetNodeForConfiguration(preference_tokenizer_) : nullptr;
    if (tokenizer && tokenizer->type == NodeType::TextTokenizer) {
        const auto response = ParamOrEmpty(*tokenizer, "target_text_col");
        const auto rejected = ParamOrEmpty(*tokenizer, "rejected_text_col");
        if (ParamOrEmpty(*tokenizer, "output_mode") != "causal_windows" || response.empty() || rejected.empty())
            ImGui::TextWrapped("In Tokenizer > Length, choose causal windows and set both response columns.");
        else
            ImGui::TextWrapped("Chosen   %s\nRejected   %s", response.c_str(), rejected.c_str());
        if (cyxwiz::ui::SecondaryButton("Edit tokenizer")) ConfigureNode(tokenizer);
    } else {
        ImGui::TextWrapped("Check the input for paired causal windows. No unique upstream tokenizer was found.");
    }
    std::string reference = ParamOrEmpty(node, "reference_checkpoint");
    if (reference.find_first_not_of(" \t\r\n") == std::string::npos)
        reference = cfg ? cfg->initialize_from_checkpoint : std::string{};
    if (reference.empty() && cfg && !cfg->initialize_from_weights_file.empty())
        ImGui::TextWrapped("The initial weights are frozen for this run. Set a Reference checkpoint "
                           "to reuse it for Resume and Run Test.");
    else if (reference.empty())
        ImGui::TextWrapped("Set Reference checkpoint or initialize from a Data Loader checkpoint. "
                           "Resume can recover the saved reference.");
    else
        ImGui::TextWrapped("Frozen reference   %s\nIdentity is checked when the run starts.", reference.c_str());
    if (cfg && cfg->is_valid) {
        const auto& sequence = cfg->sequence_batch;
        const double mib = cyxwiz::preference::LogitMiB(cfg->batch_size, sequence.max_sequence_length, cfg->output_size);
        if (mib > 0) {
            ImGui::TextWrapped("%d pairs per batch   /   %.2f MiB per FP32 logits tensor", cfg->batch_size, mib);
            cyxwiz::ui::Tooltip("Batch size times context times vocabulary. Model weights, gradients and "
                                "other activations use additional memory.");
        }
    }
    ImGui::PopTextWrapPos();
}

void Properties::RenderEmpty() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    cyxwiz::ui::EmptyState(ICON_FA_SLIDERS, "Select a node to edit its properties",
                           "Double-click a node to open its dialog, if it has one.");
    if (!node_editor_) return;
    // Keep the graph name and counts together when they fit (A7-4).
    const auto e = cyxwiz::properties_view::BuildEmpty(
        node_editor_->GetCurrentFilePath(), node_editor_->GetNodes().size(), node_editor_->GetLinks().size(),
        live_compile_ ? live_compile_->State() : cyxwiz::LiveCompileState::NotCompiled,
        live_compile_ ? live_compile_->Config() : nullptr, &node_editor_->GetNodes(),
        node_editor_->GetExecutionMode() == gui::ExecutionMode::DuckDBPipeline);
    if (e.nodes == 0) return;
    ImGui::Dummy(ImVec2(0.0f, t.space_xl));
    const float left = ImGui::GetCursorPosX();
    const float room = ImGui::GetContentRegionAvail().x;
    const auto center = [&](float width) { ImGui::SetCursorPosX(left + std::max(0.0f, (room - width) * 0.5f)); };
    const auto summary = [&](const std::string& text) {
        center(ImGui::CalcTextSize(text.c_str()).x);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", text.c_str());
        ImGui::PopTextWrapPos();
    };
    const auto counts = std::to_string(e.nodes) + (e.nodes == 1 ? " node, " : " nodes, ") +
                        std::to_string(e.links) + (e.links == 1 ? " link" : " links");
    const auto line = e.graph_name + " \xC2\xB7 " + counts;
    if (ImGui::CalcTextSize(line.c_str()).x <= room) {
        summary(line);
    } else {
        summary(e.graph_name);
        summary(counts);
    }
    if (e.status.empty()) return;
    const ImVec4 colour = e.kind == cyxwiz::CompiledStatusKind::Ok ? t.success
                          : e.kind == cyxwiz::CompiledStatusKind::Failed ? t.caution
                          : e.kind == cyxwiz::CompiledStatusKind::Pending ? t.running : t.pending;
    const float chip = cyxwiz::ui::ChipWidth(e.status.c_str());
    const float width = chip + (e.first_error.empty() ? 0.0f : t.space_sm + ImGui::CalcTextSize(e.first_error.c_str()).x);
    center(width <= room ? width : chip);
    cyxwiz::ui::Chip(e.status.c_str(), colour);
    if (!e.first_error.empty()) {
        if (width <= room) {
            ImGui::SameLine(0.0f, t.space_sm);
            ImGui::TextColored(t.text_dim, "%s", e.first_error.c_str());
        } else {
            summary(e.first_error);
        }
    }
}

// ---------------------------------------------------------------------------
// Header: icon, name, one muted line, the primary action and Actions.

void Properties::RenderHeader(MLNode& node) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto& h = view_.header;

    // Name: an input that looks like a heading; saved on Enter or when it
    // loses focus (not on every keystroke).
    if (cyxwiz::properties_view::NameFieldStale(name_field_, node)) {
        std::strncpy(name_buffer_, node.name.c_str(), sizeof(name_buffer_) - 1);
        name_buffer_[sizeof(name_buffer_) - 1] = '\0';
        name_field_ = {node.id, node.name};
    }
    if (!h.icon.empty()) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.accent_text, "%s", h.icon.c_str());
        ImGui::SameLine(0.0f, t.space_md);
    }
    {
        cyxwiz::ui::FontScope medium(cyxwiz::ui::Font::Medium);
        // Keep a single rename field and its normal keyboard and commit behaviour.
        // At rest, draw the full name over the same multi-line click target.
        const ImVec2 padding = ImGui::GetStyle().FramePadding;
        const float room = std::max(1.0f, ImGui::GetContentRegionAvail().x - 2 * padding.x);
        const float height = ImGui::CalcTextSize(name_buffer_, nullptr, false, room).y;
        const float extra = std::max(0.0f, height - ImGui::GetTextLineHeight());
        const bool wrap = extra > 0 && ImGui::GetActiveID() != ImGui::GetID("##node_name");
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(padding.x, padding.y + extra * 0.5f));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, t.bg_input);
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, t.bg_input);
        ImGui::PushStyleColor(ImGuiCol_Text, wrap ? ImVec4(0, 0, 0, 0) : t.text_bright);
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::InputText("##node_name", name_buffer_, sizeof(name_buffer_), ImGuiInputTextFlags_EnterReturnsTrue);
        const bool commit = ImGui::IsItemDeactivatedAfterEdit();
        ImGui::PopStyleColor(4);
        ImGui::PopStyleVar();
        if (wrap) {
            const ImVec2 at = ImGui::GetItemRectMin();
            ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(at.x + padding.x, at.y + padding.y), ImGui::GetColorU32(t.text_bright), name_buffer_, nullptr, room);
        }
        cyxwiz::ui::Tooltip("Click to rename; Enter or clicking away saves it");
        if (commit && node.name != name_buffer_) {
            node.name = name_buffer_;
            name_field_.copied = node.name;
            NotifyEdited();
        }
    }

    // Beside the item before it when there is room, else on the next line
    // (a narrow panel cut the status and the Actions button off).
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    auto beside = [&](float width, float gap) {
        if (ImGui::GetItemRectMax().x + gap + width <= right) ImGui::SameLine(0.0f, gap);
    };

    // type · category · #id · status · badge
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s \xC2\xB7 %s \xC2\xB7 #%d", h.type_name.c_str(), h.category.c_str(), h.id);
    ImGui::PopTextWrapPos();
    if (!h.implementation.empty()) {
        beside(h.implementation_kind == ChipKind::Ok ? ImGui::CalcTextSize(h.implementation.c_str()).x
                                                     : cyxwiz::ui::ChipWidth(h.implementation.c_str()),
               t.space_sm);
        if (h.implementation_kind == ChipKind::Ok) {
            ImGui::TextColored(t.text_faint, "%s", h.implementation.c_str());
        } else {
            cyxwiz::ui::Chip(h.implementation.c_str(), properties_rows::ChipColour(h.implementation_kind));
        }
        cyxwiz::ui::Tooltip("Implementation status of this node type");
    }
    if (!h.state.empty()) ImGui::TextColored(h.state_ok ? t.success : t.error, "%s", h.state.c_str());
    if (!h.badge.empty()) {
        beside(cyxwiz::ui::ChipWidth(h.badge.c_str()), t.space_sm);
        cyxwiz::ui::Chip(h.badge.c_str(), t.text_dim);
    }

    ImGui::Spacing();
    if (!h.primary_label.empty()) {
        if (cyxwiz::ui::PrimaryButton(h.primary_label.c_str(), true, nullptr, cyxwiz::ui::ButtonSize::Small)) {
            ConfigureNode(&node);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(h.primary_tip.c_str());
            ImGui::TextColored(t.text_dim, "%s", h.primary_tip_detail.c_str());
            ImGui::EndTooltip();
        }
        beside(cyxwiz::ui::ButtonWidth("Actions " ICON_FA_CARET_DOWN, cyxwiz::ui::ButtonSize::Small), t.space_md);
    }
    if (cyxwiz::ui::SecondaryButton("Actions " ICON_FA_CARET_DOWN)) ImGui::OpenPopup("##actions");
    RenderActionsMenu(node);
    ImGui::Spacing();
}

const cyxwiz::node_presets::Store& Properties::Presets() {
    if (!presets_loaded_) {
        presets_loaded_ = true;
        if (!presets_.Load(cyxwiz::node_presets::DefaultStoreFile(), &presets_error_)) {
            spdlog::warn("Properties: {}", presets_error_);
        }
    }
    return presets_;
}

void Properties::RenderActionsMenu(MLNode& node) {
    if (!ImGui::BeginPopup("##actions")) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    const std::string& type_name = view_.header.type_name;
    const auto presets = cyxwiz::node_presets::AllPresets(node.type, type_name, Presets());
    if (ImGui::BeginMenu("Apply preset", !presets.empty())) {
        for (const auto& preset : presets) {
            ImGui::PushID(preset.name.c_str());
            if (ImGui::MenuItem(preset.name.c_str())) {
                cyxwiz::node_presets::Apply(preset, node);
                NotifyEdited();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                for (const auto& [k, v] : preset.parameters) ImGui::Text("%s = %s", k.c_str(), v.c_str());
                if (!preset.builtin) ImGui::TextColored(t.text_dim, "Saved preset");
                ImGui::EndTooltip();
            }
            ImGui::PopID();
        }
        ImGui::EndMenu();
    }
    if (presets.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("No presets for %s yet: save the current settings as one", type_name.c_str());
    }
    if (ImGui::BeginMenu("Save current as preset...")) {
        ImGui::SetNextItemWidth(180.0f);
        const bool enter = ImGui::InputText("##preset_name", preset_name_buffer_, sizeof(preset_name_buffer_),
                                            ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if ((cyxwiz::ui::PrimaryButton("Save", preset_name_buffer_[0] != '\0', "Give the preset a name",
                                       cyxwiz::ui::ButtonSize::Small) || enter) && preset_name_buffer_[0] != '\0') {
            Presets();
            presets_.Put(type_name, preset_name_buffer_, cyxwiz::node_presets::ParametersToSave(node));
            if (!presets_.Save(cyxwiz::node_presets::DefaultStoreFile(), &presets_error_)) {
                spdlog::warn("Properties: {}", presets_error_);
            }
            preset_name_buffer_[0] = '\0';
            ImGui::CloseCurrentPopup();
        }
        if (!presets_error_.empty()) ImGui::TextColored(t.error, "%s", presets_error_.c_str());
        ImGui::EndMenu();
    }
    std::vector<cyxwiz::node_presets::Preset> saved = Presets().PresetsFor(type_name);
    if (ImGui::BeginMenu("Delete saved preset", !saved.empty())) {
        for (const auto& preset : saved) {
            if (ImGui::MenuItem(preset.name.c_str())) {
                presets_.Remove(type_name, preset.name);
                presets_.Save(cyxwiz::node_presets::DefaultStoreFile(), &presets_error_);
            }
        }
        ImGui::EndMenu();
    }
    ImGui::Separator();
    const bool has_defaults = view_metadata_ && !view_metadata_->parameters.empty();
    if (ImGui::MenuItem("Reset all settings to defaults", nullptr, false, has_defaults)) {
        for (const auto& param : view_metadata_->parameters) {
            if (param.default_value.empty()) node.parameters.erase(param.name);
            else node.parameters[param.name] = param.default_value;
        }
        NotifyEdited();
    }
    if (ImGui::MenuItem("Copy settings as JSON")) {
        nlohmann::ordered_json j;
        j["name"] = node.name;
        j["type"] = view_.header.type_name;
        j["parameters"] = node.parameters;
        ImGui::SetClipboardText(j.dump(2).c_str());
    }
    std::vector<std::string> unused;
    for (const auto& raw : view_.raw) {
        if (raw.cleanup_allowed) unused.push_back(raw.key);
    }
    if (ImGui::MenuItem("Remove unused keys", nullptr, false, !unused.empty())) {
        for (const auto& key : unused) node.parameters.erase(key);
        NotifyEdited();
    }
    if (unused.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Nothing to remove: every stored key maps to a setting");
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Show node in canvas", nullptr, false, node_editor_ != nullptr)) {
        node_editor_->FocusNode(node.id);
    }
    ImGui::EndPopup();
}

// ---------------------------------------------------------------------------
// Settings

void Properties::RenderSettings(MLNode& node) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (!Section("Settings", section_settings_open_)) return;

    const auto note = [&] {
        if (!view_.settings_note.empty()) Wrapped(view_.settings_note_warns ? t.warning : t.text_dim, view_.settings_note);
    };
    // "Everything else ..." of a dialog-only node comes after its facts
    if (view_.route != SettingsRoute::DialogOnly) note();
    switch (view_.route) {
        case SettingsRoute::Metadata:
            if (node.type == NodeType::PolicyHead || cyxwiz::IsRLLearnerNode(node.type))
                properties_node_editors::RenderRlNodeFacts(node, {node_editor_, [this]() { NotifyEdited(); }});
            RenderLoaderPins(node);
            RenderMetadataRows(node, view_);
            break;
        case SettingsRoute::Custom:
        case SettingsRoute::Fallback:
            RenderNodeProperties(node);
            break;
        case SettingsRoute::ViewSettings:
            RenderViewSettings(node);
            break;
        case SettingsRoute::DialogOnly:
            break;
    }

    // The data row (Data Input) and the truths no row claimed.
    const bool any_loose = std::any_of(view_.loose_truths.begin(), view_.loose_truths.end(),
                                       [this](const cyxwiz::properties_view::Truth* tr) { return !shown_truth_keys_.count(tr->canonical_key); });
    if (view_.data || any_loose) RenderLooseTruths(node);
    if (view_.route == SettingsRoute::DialogOnly) note();

    if (!view_.truths.empty()) {
        const bool open = settings_details_open_.count(node.id) > 0;
        if (properties_rows::Disclosure("Details##settings", open) != open) {
            if (open) settings_details_open_.erase(node.id);
            else settings_details_open_.insert(node.id);
        }
        cyxwiz::ui::Tooltip("Where each setting's value comes from and what the rules say about it");
    }
    ImGui::Spacing();
}

// "Inside this layer": the steps of a composite layer node (core/layer_inside_presentation).
void Properties::RenderInsideLayer() {
    const auto& inside = view_.inside;
    if (!inside.applies) return;
    if (!Section("Inside this layer", section_inside_open_)) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    cyxwiz::ui::BeginCard("inside_layer_card");
    if (ImGui::BeginTable("##inside", 4, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("##n", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("00").x);
        ImGui::TableSetupColumn("##step", ImGuiTableColumnFlags_WidthStretch, 2.2f);
        ImGui::TableSetupColumn("##output", ImGuiTableColumnFlags_WidthStretch, 1.5f);
        // Numbers do not wrap: the column is as wide as its widest one.
        float weights_width = std::max(ImGui::CalcTextSize("Weights").x, ImGui::CalcTextSize(inside.total.c_str()).x);
        for (const auto& step : inside.steps) weights_width = std::max(weights_width, ImGui::CalcTextSize(step.weights.c_str()).x);
        ImGui::TableSetupColumn("##weights", ImGuiTableColumnFlags_WidthFixed, weights_width);
        const auto right = [](const ImVec4& colour, const std::string& text) {
            const float room = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
            if (room > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + room);
            ImGui::TextColored(colour, "%s", text.c_str());
        };
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TableNextColumn();
        ImGui::TextColored(t.text_dim, "Step");
        ImGui::TableNextColumn();
        ImGui::TextColored(t.text_dim, "Output");
        ImGui::TableNextColumn();
        right(t.text_dim, "Weights");
        int number = 0;
        for (const auto& step : inside.steps) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "%d", ++number);
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(step.name.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(step.output.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TableNextColumn();
            if (!step.weights.empty()) right(t.text, step.weights);
        }
        if (!inside.total.empty()) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "Total");
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
            right(t.text, inside.total);
        }
        ImGui::EndTable();
    }
    Wrapped(t.text_dim, inside.note);
    cyxwiz::ui::EndCard();
    ImGui::Spacing();
}

// "What it does" (mockup M1): what an audio feature node or Normalize
// computes, gives, where and in which runs, and what it is checked against;
// a Data Loader's pins, one row each (mockup M2).
void Properties::RenderWhatItDoes(MLNode& node) {
    std::vector<cyxwiz::ui::KeyValue> facts;
    for (const auto& row : cyxwiz::audio_input_view::WhatItDoes(node, live_compile_ ? live_compile_->Config() : nullptr,
                                                                node_editor_ ? &node_editor_->GetNodes() : nullptr,
                                                                node_editor_ ? &node_editor_->GetLinks() : nullptr))
        facts.push_back({row.label, row.value});
    if (facts.empty() && view_.loader_pins)
        for (auto& [name, what] : cyxwiz::loader_view::PinFacts(view_.loader_pins->view)) facts.push_back({std::move(name), std::move(what)});
    if (facts.empty()) return;
    if (!Section("What it does", section_what_open_)) return;
    cyxwiz::ui::FactsTable("##what_it_does", facts);
    ImGui::Spacing();
}

void Properties::RenderLastRun(const MLNode& node) {
    // An SQL step shows its run in its own view and its Details table.
    if (node.type == NodeType::SQLQuery) return;
    const auto* found = FactsFor(node_editor_, node.id);
    if (!found) return;
    const auto& facts = *found;
    if (!facts.error.empty() || (facts.outcome.empty() && facts.pin_outputs.empty())) return;
    if (!Section("Last run", section_last_run_open_)) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    // Settings, inputs or a Data Split changed since: the figures are older.
    const bool out_of_date = node_editor_->NodeRunOutOfDate(node.id);
    if (out_of_date) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.warning, "Settings changed since this run: run the step again for current figures.");
        ImGui::PopTextWrapPos();
    }
    // One part of the summary a line ("Train C-index 0.732 (1,050 rows)").
    static const std::string kDot = " \xC2\xB7 ";
    ImGui::PushTextWrapPos(0.0f);
    for (size_t start = 0; start < facts.outcome.size();) {
        const size_t end = facts.outcome.find(kDot, start);
        const std::string part = facts.outcome.substr(start, end == std::string::npos ? std::string::npos : end - start);
        ImGui::TextColored(out_of_date ? t.text_dim : t.text, "%s", part.c_str());
        if (end == std::string::npos) break;
        start = end + kDot.size();
    }
    if (!facts.finished_at.empty()) ImGui::TextColored(t.text_dim, "at %s", facts.finished_at.c_str());
    ImGui::PopTextWrapPos();
    for (const auto& [pin, table] : facts.pin_outputs) {
        const std::string name = cyxwiz::studio::PinTableName(node, pin);
        ImGui::PushID(pin);
        // Off when the table is gone (released since the run).
        const bool open = open_table_ && RegisteredTable(table) != nullptr;
        if (cyxwiz::ui::LinkButton(("Open " + name + " table").c_str(), open)) open_table_(table, node.name + " \xC2\xB7 " + name);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            cyxwiz::ui::Tooltip(open ? ("The '" + name + "' output of this run, in the Table Viewer").c_str()
                                     : "The table is no longer held: run the step again");
        ImGui::PopID();
    }
    ImGui::Spacing();
}

// Normalize's statistics as a list with what each is for, and the state of
// the per-bin statistics under it (mockup M1).
void Properties::RenderNormalizeStatistics(MLNode& node, std::string& value, bool& changed) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (value.empty()) value = "same";
    ImGui::BeginGroup();
    for (const auto& choice : cyxwiz::audio_input_view::StatisticsChoices()) {
        ImGui::PushID(choice.word.c_str());
        if (ImGui::Selectable(choice.label.c_str(), value == choice.word)) {
            if (value != choice.word) changed = true;
            value = choice.word;
        }
        cyxwiz::ui::Tooltip(choice.hint.c_str());
        ImGui::Indent(t.space_sm);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", choice.hint.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Unindent(t.space_sm);
        ImGui::PopID();
    }
    const auto* config = live_compile_ ? live_compile_->Config() : nullptr;
    const size_t bins = config && config->preprocessing_domain == cyxwiz::PreprocessingDomain::Audio &&
                                config->input_shape.size() == 2
                            ? config->input_shape[1]
                            : 0;
    // A node ID can survive a rename or be reused in another graph.
    const auto info = value == "per_bin" ? cyxwiz::TrainingManager::Instance().GetActiveModelSnapshot().info : nullptr;
    const std::string state = cyxwiz::audio_input_view::NormalizeState(
        value, node.name, info && info->evaluation_config ? &*info->evaluation_config : nullptr, bins);
    ImGui::Spacing();
    cyxwiz::ui::BeginCard("##normalize_state");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(state.c_str());
    ImGui::PopTextWrapPos();
    cyxwiz::ui::EndCard();
    ImGui::EndGroup();
}

void Properties::RenderMetadataRows(MLNode& node, const View& view) {
    bool fitted_shown = false;
    for (const auto& group : view.groups) {
        if (group.name.empty()) {
            properties_rows::Rows rows("##flat");
            if (rows.ok) for (const auto& row : group.rows) RenderMetadataRow(node, row);
            continue;
        }
        if (group.name == "Fitted state" && cyxwiz::IsFitCapableNode(node.type)) {
            RenderFittedState(node, &group);
            fitted_shown = true;
            continue;
        }
        if (!ImGui::TreeNodeEx(group.name.c_str(), group.advanced ? 0 : ImGuiTreeNodeFlags_DefaultOpen)) continue;
        {
            // The rows, each note above the row it stands before, in line with the fields.
            properties_rows::Rows rows("##group");
            for (size_t row = 0, note = 0; rows.ok && row <= group.rows.size(); ++row) {
                for (; note < group.notes.size() && (group.notes[note].before_row <= row || row == group.rows.size()); ++note) {
                    using Tone = cyxwiz::properties_view::GroupNote::Tone;
                    const auto& t = cyxwiz::ui::CurrentTokens();
                    const Tone tone = group.notes[note].tone;
                    properties_rows::Note(group.notes[note].text.c_str(),
                                          tone == Tone::Warning ? t.warning : tone == Tone::Muted ? t.text_dim : t.text);
                }
                if (row == group.rows.size()) break;
                const auto& setting = group.rows[row];
                if (!setting.part.empty() && (row == 0 || setting.part != group.rows[row - 1].part)) properties_rows::Section(setting.part.c_str());
                RenderMetadataRow(node, setting);
            }
        }
        ImGui::TreePop();
    }
    // In Fit + Transform the state file row is hidden: the section stands alone.
    if (!fitted_shown && cyxwiz::IsFitCapableNode(node.type)) RenderFittedState(node, nullptr);
}

void Properties::RenderFittedState(MLNode& node, const cyxwiz::properties_view::SettingGroup* group) {
    namespace fv = cyxwiz::fitted_state_view;
    if (!node_editor_) return;
    constexpr size_t kStateSummariesKept = 64;
    const auto summary_of = [this](const std::string& path) -> std::optional<fv::StateSummary> {
        const double now = ImGui::GetTime();
        if (const auto cached = state_summaries_.find(path); cached != state_summaries_.end()) {
            // Not there yet (a run still writing it, a path being typed): again a second later.
            if (cached->second.summary || now - cached->second.read_at < 1.0) return cached->second.summary;
            state_summaries_.erase(cached);
        }
        if (state_summaries_.size() >= kStateSummariesKept) state_summaries_.clear();
        return state_summaries_.emplace(path, StateSummaryRead{fv::ReadStateSummary(path), now}).first->second.summary;
    };
    fv::Inputs in;
    in.node = &node;
    in.nodes = &node_editor_->GetNodes();
    in.links = &node_editor_->GetLinks();
    // The values the latest run saved or applied, whichever run it was (Execute
    // Pipeline, a Plot's run, the steps training runs).
    in.last_state = [nodes = in.nodes, &summary_of](int id) -> std::optional<fv::StateSummary> {
        const auto n = std::find_if(nodes->begin(), nodes->end(), [id](const MLNode& m) { return m.id == id; });
        if (n == nodes->end()) return std::nullopt;
        const std::string path = cyxwiz::LatestFittedState(id, n->type);
        if (path.empty()) return std::nullopt;
        return summary_of(path);
    };
    in.state_file = summary_of;
    const fv::View view = fv::Build(in);
    if (!view.applies) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (!ImGui::TreeNodeEx("Fitted state", ImGuiTreeNodeFlags_DefaultOpen)) return;
    {
        properties_rows::Rows rows("##fitted_state");
        if (rows.ok) {
            int link_id = 0;
            for (const auto& row : view.rows) {
                properties_rows::Label(row.label.c_str());
                if (row.link_node < 0) {
                    properties_rows::Value(row.text, t.text);
                } else {
                    // "From: Standard Scaler (State link)": the name opens that node.
                    ImGui::PushID(++link_id);
                    if (cyxwiz::ui::InlineLink(row.link_text.c_str())) node_editor_->FocusNode(row.link_node, true);
                    cyxwiz::ui::Tooltip("Show this node on the canvas");
                    ImGui::PopID();
                    if (!row.after.empty()) {
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::TextColored(t.text_dim, "%s", row.after.c_str());
                    }
                }
            }
            if (view.show_state_file && group)
                for (const auto& row : group->rows) RenderMetadataRow(node, row);
            if (!view.note.empty()) properties_rows::Note(view.note.c_str());
        }
    }
    if (!view.not_ready.empty()) cyxwiz::ui::NoticeLine(view.not_ready, t.warning);
    ImGui::TreePop();
}

size_t Properties::NormalizeChannels(const MLNode& node) const {
    const cyxwiz::TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    if (config && config->preprocessing.norm_node_id == node.id && config->preprocessing.norm_channels > 0)
        return config->preprocessing.norm_channels;
    std::vector<float> stored;
    const auto it = node.parameters.find("channel_mean");
    if (it != node.parameters.end() && cyxwiz::ParseChannelValues(it->second, stored)) return stored.size();
    return 3;
}

// One typed row per image channel (Normalize per channel, TOFIX178 1.4): as
// many as the images have where Normalize sits (from the compile), stored as
// "0.5282,0.4924,0.4528". ImageNet shows its values, not editable.
void Properties::RenderChannelRows(MLNode& node, const cyxwiz::properties_view::Setting& row) {
    const cyxwiz::ParameterDefinition& param = *row.param;
    const bool is_mean = param.name == "channel_mean";
    const auto stat = node.parameters.find("statistics");
    const bool imagenet = stat != node.parameters.end() && stat->second == "imagenet";
    const size_t channels = imagenet ? 3 : NormalizeChannels(node);
    std::vector<float> values;
    if (imagenet) values = is_mean ? cyxwiz::ImageNetChannelMean() : cyxwiz::ImageNetChannelStd();
    else cyxwiz::ParseChannelValues(row.value, values);
    const float fill = values.empty() ? (is_mean ? 0.0f : 1.0f) : values.back();
    values.resize(channels, fill);

    bool changed = false;
    const ImGuiStyle& style = ImGui::GetStyle();
    for (size_t c = 0; c < channels; ++c) {
        ImGui::PushID(static_cast<int>(c));
        const cyxwiz::TrainingConfiguration* compiled = live_compile_ ? live_compile_->Config() : nullptr;
        static const std::vector<std::string> kNoNames;
        const auto& names = compiled && compiled->preprocessing.norm_node_id == node.id
                                ? compiled->preprocessing.norm_channel_names
                                : kNoNames;
        const std::string label = std::string(is_mean ? "Mean " : "Std ") + cyxwiz::ChannelName(c, channels, names);
        properties_rows::Label(label.c_str(), false,
                               imagenet ? "torchvision's ImageNet value; pick Per channel to change it"
                                        : param.description.c_str());
        const float width = ImGui::GetContentRegionAvail().x;
        const bool step_buttons = width >= 2.0f * (ImGui::GetFrameHeight() + style.ItemInnerSpacing.x) +
                                               ImGui::CalcTextSize("0.0000").x + 2.0f * style.FramePadding.x;
        ImGui::SetNextItemWidth(width);
        if (ImGui::InputFloat("##value", &values[c], step_buttons && !imagenet ? 0.01f : 0.0f,
                              step_buttons && !imagenet ? 0.1f : 0.0f, "%.4f",
                              imagenet ? ImGuiInputTextFlags_ReadOnly : 0))
            changed = true;
        if (c == 0) properties_rows::Status(param.name.c_str());
        ImGui::PopID();
    }
    if (imagenet && !is_mean)
        properties_rows::Note("torchvision's values, for models pretrained on ImageNet. To change one, pick Per "
                              "channel; the numbers carry over.");
    if (changed && !imagenet) {
        node.parameters[param.name] = cyxwiz::FormatChannelValues(values);
        node.parameters["statistics_source"].clear();  // typed values: no longer the measured ones
        NotifyEdited();
    }
    if (!row.validation_error.empty()) properties_rows::Note(row.validation_error.c_str());
    // Where Use in Normalize took the values from, under the std rows.
    const auto source = node.parameters.find("statistics_source");
    if (!imagenet && !is_mean && source != node.parameters.end() && !source->second.empty()) {
        properties_rows::Note(("From Data Studio: " + source->second).c_str());
        properties_rows::Note("Typed numbers stay fixed. If the split or the steps before Normalize change, measure "
                              "again, or choose From the training rows.");
        const cyxwiz::TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
        if (open_profile_ && config && !config->dataset_name.empty() &&
            cyxwiz::ui::LinkButton("Measure again in Data Studio"))
            open_profile_(config->dataset_name);
    }
}

void Properties::RenderMetadataRow(MLNode& node, const cyxwiz::properties_view::Setting& row) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const cyxwiz::ParameterDefinition& param = *row.param;
    if (param.type == "channels") {
        ImGui::PushID(param.name.c_str());
        RenderChannelRows(node, row);
        ImGui::PopID();
        return;
    }
    if (param.type == "kernel") {
        ImGui::PushID(param.name.c_str());
        RenderKernelRows(node, row);
        ImGui::PopID();
        return;
    }
    ImGui::PushID(param.name.c_str());
    if (node.type == NodeType::DataLoader && param.name == cyxwiz::loader_keys::kStopAfterSteps) {
        RenderStopAfter(node, row);
        ImGui::PopID();
        return;
    }
    // A setting that does nothing for the data at hand is dimmed, with why.
    if (row.locked) ImGui::BeginDisabled();

    std::string tip = param.description;
    // The full name first when the row shows a shortened one.
    if (row.full_label != row.label) tip = row.full_label + (tip.empty() ? "" : "\n" + tip);
    if (!param.default_value.empty()) tip += std::string(tip.empty() ? "" : "\n") + "Default: " + param.default_value;
    tip += std::string(tip.empty() ? "" : "\n") + (param.required ? "Required" : "Optional");
    // Widgets work on a copy; the node is written only on a change.
    std::string value = row.value;
    bool changed = false;
    // A changed value gets a reset arrow: after the label when it fits there,
    // so the editor keeps its width (and a number its - / + steps), else
    // beside the editor. A fixed value is never reset here.
    const bool has_reset = row.differs_from_default && param.type != "fixed";
    const std::string reset_tip = "Reset to default: " + param.default_value;
    bool reset_in_label = false;
    if (has_reset) {
        if (properties_rows::LabelWithReset(row.label.c_str(), row.required, tip.c_str(), reset_tip.c_str(),
                                            &reset_in_label)) {
            value = param.default_value;
            changed = true;
        }
    } else {
        properties_rows::Label(row.label.c_str(), row.required, tip.c_str());
    }
    const properties_rules::NumericRange range = properties_rules::ParseNumericRange(param.validation);
    // LinkButton pads 2 px on each side.
    const char* reset_label = ICON_FA_ROTATE_LEFT "##reset";
    const float reset_width = has_reset && !reset_in_label
                                  ? ImGui::CalcTextSize(reset_label, nullptr, true).x + 4.0f + t.space_sm
                                  : 0.0f;
    const float editor_width = ImGui::GetContentRegionAvail().x - reset_width;
    // The -/+ step buttons only when the number keeps room beside them; in a
    // narrow panel they would leave no space for the value itself. A whole
    // number needs room for its own digits (two at least), a decimal for four
    // places.
    const ImGuiStyle& style = ImGui::GetStyle();
    const char* digits = param.type == "int" ? (value.size() > 2 ? value.c_str() : "00") : "0.0000";
    const bool step_buttons = editor_width >= 2.0f * (ImGui::GetFrameHeight() + style.ItemInnerSpacing.x) +
                                                  ImGui::CalcTextSize(digits).x + 2.0f * style.FramePadding.x;

    if (param.type == "fixed") {
        // Set by the engine (a contract version): shown, never edited here.
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(row.differs_from_default ? t.caution : t.text_dim, "%s", value.c_str());
        const std::string why = row.differs_from_default ? "Unsupported value; expected " + param.default_value
                                                         : std::string("Set by the engine; not editable");
        cyxwiz::ui::Tooltip(why.c_str());
        properties_rows::Status(param.name.c_str());
        ImGui::PopID();
        return;
    }

    if (param.type == "int") {
        int int_val = 0;
        properties_rules::TryParseIntStrict(value, int_val);
        ImGui::SetNextItemWidth(editor_width);
        // A typed field with - / + (owner 2026-10-21: no sliders), kept in range.
        if (ImGui::InputInt("##value", &int_val, step_buttons ? 1 : 0)) {
            if (range.has_range) int_val = std::clamp(int_val, static_cast<int>(range.min_value), static_cast<int>(range.max_value));
            value = std::to_string(int_val);
            changed = true;
        }
    } else if (param.type == "float" && cyxwiz::IsSupportedOptimizerNodeType(node.type)) {
        // Preserve scientific notation and values outside Float32 until the
        // optimizer parser can diagnose them, including a rate below 1e-45.
        double number = 0.0;
        if (!properties_rules::TryParseDoubleStrict(value, number)) number = 0.0;
        double step = step_buttons ? 0.01 : 0.0;
        const double magnitude = std::abs(number);
        if (magnitude > 0.0 && magnitude < step)
            step = std::pow(10.0, std::floor(std::log10(magnitude)));
        ImGui::SetNextItemWidth(editor_width);
        if (ImGui::InputDouble("##value", &number, step, step * 10.0, "%.15g")) {
            if (range.has_range) number = std::clamp(number, range.min_value, range.max_value);
            value = properties_rules::FormatOptimizerSetting(number);
            changed = true;
        }
    } else if (param.type == "float") {
        double parsed = 0.0;
        properties_rules::TryParseDoubleStrict(value, parsed);
        float float_val = static_cast<float>(parsed);
        ImGui::SetNextItemWidth(editor_width);
        char buf[32];
        // A typed field with - / + (owner 2026-10-21: no sliders). The step
        // follows the range (0.01 up to 1, 0.1 up to 10, 1 beyond) and a value
        // smaller than that steps by its own magnitude (epsilon 1e-5 by 1e-5),
        // so one press never jumps it by orders of magnitude. A ranged value
        // stays in its range.
        const double span = range.has_range ? range.max_value - range.min_value : 0.0;
        float step = !range.has_range || span <= 1.0 ? 0.01f : span <= 10.0 ? 0.1f : 1.0f;
        // A 0 in a range that starts above 0 steps by the range's start.
        const float magnitude = float_val != 0.0f ? std::fabs(float_val)
                                : range.has_range && range.min_value > 0.0 ? static_cast<float>(range.min_value)
                                                                           : 0.0f;
        const bool tiny = magnitude > 0.0f && magnitude < step;
        if (tiny) step = std::pow(10.0f, std::floor(std::log10(magnitude)));
        const char* format = range.has_range && span <= 10.0 && !tiny ? "%.4f" : "%.6g";
        if (ImGui::InputFloat("##value", &float_val, step_buttons ? step : 0.0f, step_buttons ? step * 10.0f : 0.0f,
                              format)) {
            if (range.has_range)
                float_val = std::clamp(float_val, static_cast<float>(range.min_value), static_cast<float>(range.max_value));
            // Stored with %g, whatever is shown: small values such as
            // var_smoothing 1e-9 or epsilon 1e-5 keep their digits.
            std::snprintf(buf, sizeof(buf), "%.6g", float_val);
            value = buf;
            changed = true;
        }
    } else if (param.type == "bool") {
        bool bool_val = (value == "true" || value == "1");
        if (ImGui::Checkbox("##value", &bool_val)) {
            value = bool_val ? "true" : "false";
            changed = true;
        }
    } else if (node.type == NodeType::Normalize && param.name == "statistics") {
        RenderNormalizeStatistics(node, value, changed);
    } else if ((param.type == "enum" || param.type == "dropdown") && !param.enum_values.empty()) {
        int current = -1;  // a stored value that is none of the choices: no choice is lit, and any of them can be set
        for (size_t i = 0; i < param.enum_values.size(); ++i) {
            if (param.enum_values[i] == value) current = static_cast<int>(i);
        }
        // The words for each value when the setting has them, else the value.
        const auto shown = [&param](size_t i) {
            return param.enum_labels.size() == param.enum_values.size() ? param.enum_labels[i].c_str()
                                                                         : param.enum_values[i].c_str();
        };
        // Two or three choices side by side as a toggle when all their words
        // fit the row (owner 2026-11-14 for two); more, or too long, stay a
        // dropdown. Decided on the whole row, so a click that moves off the
        // default (a reset button beside it) keeps the toggle: it flows onto
        // two lines there.
        const char* words[3] = {nullptr, nullptr, nullptr};
        const size_t choices = param.enum_values.size();
        const bool few = choices == 2 || choices == 3;
        for (size_t i = 0; few && i < choices; ++i) words[i] = shown(i);
        if (few && cyxwiz::ui::SegmentedControlWidth(words, static_cast<int>(choices)) <= ImGui::GetContentRegionAvail().x) {
            if (cyxwiz::ui::SegmentedControl("##value", words, static_cast<int>(choices), &current, editor_width)) {
                value = param.enum_values[static_cast<size_t>(current)];
                changed = true;
            }
        } else {
            ImGui::SetNextItemWidth(editor_width);
            const char* preview = current >= 0 ? shown(static_cast<size_t>(current)) : value.empty() ? shown(0) : value.c_str();
            if (ImGui::BeginCombo("##value", preview)) {
                for (size_t i = 0; i < param.enum_values.size(); ++i) {
                    if (ImGui::Selectable(shown(i), static_cast<int>(i) == current)) {
                        value = param.enum_values[i];
                        changed = true;
                    }
                }
                ImGui::EndCombo();
            }
        }
    } else if (param.type == "column") {
        // A column of the data reaching the node (TOFIX178 S0-e); empty keeps
        // the Data Input's label, or means what the parameter says.
        const auto columns = !row.columns.empty() ? row.columns
                             : node_editor_       ? node_editor_->InputColumns(node.id) : std::vector<std::string>{};
        const char* kSourceLabel = cyxwiz::ColumnParameterEmptyChoice(node.type, param.name);
        ImGui::SetNextItemWidth(editor_width);
        if (!columns.empty()) {
            if (ImGui::BeginCombo("##value", value.empty() ? kSourceLabel : value.c_str())) {
                if (ImGui::Selectable(kSourceLabel, value.empty())) {
                    value.clear();
                    changed = true;
                }
                for (const auto& column : columns) {
                    if (ImGui::Selectable(column.c_str(), column == value)) {
                        value = column;
                        changed = true;
                    }
                }
                ImGui::EndCombo();
            }
        } else {
            char buf[256];
            std::strncpy(buf, value.c_str(), sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            if (ImGui::InputTextWithHint("##value", kSourceLabel, buf, sizeof(buf))) {
                value = buf;
                changed = true;
            }
            cyxwiz::ui::Tooltip("Execute Pipeline lists the columns the steps before this node make");
        }
    } else if (param.type == "file" || param.type == "directory" || param.type == "folder") {
        const bool folder = param.type != "file";
        char buf[512];
        std::strncpy(buf, value.c_str(), sizeof(buf) - 1);
        buf[sizeof(buf) - 1] = '\0';
        // A folder icon instead of a "Browse" label leaves the path its width
        // in a narrow panel; hovering the path shows all of it.
        const char* browse_label = ICON_FA_FOLDER_OPEN "##browse";
        const float browse = cyxwiz::ui::ButtonWidth(browse_label, cyxwiz::ui::ButtonSize::Small);
        ImGui::SetNextItemWidth(std::max(40.0f, editor_width - browse - t.space_sm));
        // A State file typed or picked is kept from now on (fitted_state_link.h),
        // whichever run comes next.
        const auto keep_named = [&param](const std::string& path) {
            if (param.name != "state_path") return;
            gui::MLNode named;
            named.parameters["state_path"] = path;
            cyxwiz::KeepNamedFittedStateFiles({named});
        };
        if (ImGui::InputTextWithHint("##value", param.name == "state_path" ? "No state file" : "", buf, sizeof(buf))) {
            value = buf;
            changed = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) keep_named(value);
        if (!value.empty()) cyxwiz::ui::Tooltip(value.c_str());
        ImGui::SameLine(0.0f, t.space_sm);
        const bool browse_clicked = cyxwiz::ui::SecondaryButton(browse_label);
        cyxwiz::ui::Tooltip(folder ? "Choose a folder" : "Choose a file");
        if (browse_clicked) {
            std::optional<std::string> picked;
            if (folder) {
                picked = cyxwiz::FileDialogs::SelectFolder("Select Folder", value.empty() ? nullptr : value.c_str());
            } else {
                picked = cyxwiz::FileDialogs::OpenFile(
                    param.name == "state_path" ? "Load Fitted State" : "Select File",
                    param.name == "state_path"
                        ? cyxwiz::FileDialogs::FilterList{{"CyxWiz Fitted State", "cyxstate.json"}, {"JSON", "json"}}
                        : properties_rules::FileParameterFilters(param),
                    value.empty() ? nullptr : value.c_str());
            }
            if (picked) {
                value = *picked;
                changed = true;
                keep_named(value);
            }
        }
    } else {
        const bool multiline = param.type == "multiline" || param.type == "text";
        const bool password = param.type == "password";
        ImGui::SetNextItemWidth(editor_width);
        // Of any length: a Row Filter can name hundreds of files.
        changed |= multiline ? ImGui::InputTextMultiline("##value", &value, ImVec2(editor_width, ImGui::GetTextLineHeight() * 4.0f))
                             : ImGui::InputText("##value", &value, password ? ImGuiInputTextFlags_Password : 0);
    }

    if (has_reset && !reset_in_label) {
        ImGui::SameLine(0.0f, t.space_sm);
        if (cyxwiz::ui::LinkButton(reset_label)) {
            value = param.default_value;
            changed = true;
        }
        cyxwiz::ui::Tooltip(reset_tip.c_str());
    }

    if (changed) {
        // Normalize to Per channel: the rows start from what it used (ImageNet's
        // values, or its one mean / std for each channel).
        if (node.type == NodeType::Normalize && param.name == "statistics" && value == "per_channel") {
            const auto before = node.parameters.find("statistics");
            const bool from_imagenet = before != node.parameters.end() && before->second == "imagenet";
            const size_t channels = from_imagenet ? 3 : NormalizeChannels(node);
            const auto number = [&node](const char* key, float fallback) {
                const auto it = node.parameters.find(key);
                double parsed = fallback;
                if (it != node.parameters.end()) properties_rules::TryParseDoubleStrict(it->second, parsed);
                return static_cast<float>(parsed);
            };
            std::vector<float> stored;
            if (from_imagenet || !cyxwiz::ParseChannelValues(node.parameters["channel_mean"], stored)) {
                node.parameters["channel_mean"] = cyxwiz::FormatChannelValues(
                    from_imagenet ? cyxwiz::ImageNetChannelMean() : std::vector<float>(channels, number("mean", 0.0f)));
                node.parameters["channel_std"] = cyxwiz::FormatChannelValues(
                    from_imagenet ? cyxwiz::ImageNetChannelStd() : std::vector<float>(channels, number("std", 1.0f)));
            }
        }
        node.parameters[param.name] = value;
        if (node.type == NodeType::Normalize && param.name == "statistics") node.parameters["statistics_source"].clear();
        // Architecture preset <-> block fields (TransformerDecoder, tofix112).
        cyxwiz::ApplyTransformerPresetEdit(node.type, node.parameters, param.name);
        NotifyEdited();
    }
    properties_rows::Status(param.name.c_str());
    if (row.locked) ImGui::EndDisabled();
    if (!row.validation_error.empty()) properties_rows::Note(row.validation_error.c_str());
    if (!row.meaningless.empty()) properties_rows::Note(row.meaningless.c_str());
    ImGui::PopID();
    // Normalize from the training rows: under Per, what the last run measured.
    if (node.type == NodeType::Normalize && param.name == "per") RenderNormalizeRun(node);
}

// Normalize from the training rows (TOFIX253 Part B): the values the trained
// model keeps, or the card before the first run.
void Properties::RenderNormalizeRun(const MLNode& node) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    properties_rows::Note(cyxwiz::kNormalizeFromTrainingNote);
    const cyxwiz::TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    const bool images = config && config->preprocessing_domain == cyxwiz::PreprocessingDomain::Image;
    // The active model's information is replaced, never changed, when a model
    // becomes active or its decision is edited: which one it is says when to
    // build. Compared by owner, so a replaced (expired) model never passes for
    // no model, nor for a new one at the same address.
    auto model = cyxwiz::TrainingManager::Instance().GetActiveModelSnapshot().info;
    const bool same_model =
        !normalize_run_.model.owner_before(model) && !model.owner_before(normalize_run_.model) &&
        normalize_run_.model.lock() == model;
    if (!normalize_run_.view || !same_model || normalize_run_.node != node.id || normalize_run_.images != images) {
        const cyxwiz::GraphPreprocessingConfig* last =
            model && model->evaluation_config ? &model->evaluation_config->preprocessing : nullptr;
        normalize_run_.view =
            std::make_shared<const cyxwiz::NormalizeRunView>(cyxwiz::BuildNormalizeRunView(last, node.id, images));
        normalize_run_.model = std::move(model);
        normalize_run_.node = node.id;
        normalize_run_.images = images;
    }
    const cyxwiz::NormalizeRunView& view = *normalize_run_.view;
    if (!view.measured) {
        properties_rows::Note(view.card.c_str());
        return;
    }
    properties_rows::Section("USED BY THE LAST RUN");
    const auto row_text = [](const std::array<std::string, 3>& row) {
        return "mean " + row[1] + " \xC2\xB7 std " + row[2];
    };
    const size_t listed = std::min(view.rows.size(), cyxwiz::kNormalizeRunRowsShown);
    for (size_t r = 0; r < listed; ++r) {
        properties_rows::Label(view.rows[r][0].c_str());
        properties_rows::Value(row_text(view.rows[r]), t.text);
    }
    if (!view.more.empty()) {
        // The rest in a scrolled list that draws only the rows in sight.
        const bool open = normalize_rows_open_.count(node.id) > 0;
        properties_rows::Label("");
        ImGui::TextColored(t.text_dim, "%s", view.more.c_str());
        ImGui::SameLine(0.0f, t.space_sm);
        if (cyxwiz::ui::LinkButton(open ? "Show fewer##normalize_rows" : "Show all##normalize_rows")) {
            if (open) {
                normalize_rows_open_.erase(node.id);
            } else {
                normalize_rows_open_.insert(node.id);
            }
        }
        if (open) {
            properties_rows::Label("All");
            const float line = ImGui::GetTextLineHeightWithSpacing();
            const size_t lines = std::min<size_t>(view.rows.size(), 14);
            const ImVec2 size(0.0f, line * static_cast<float>(lines) + line * 0.5f);
            if (ImGui::BeginChild("##normalize_all_rows", size)) {
                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(view.rows.size()), line);
                while (clipper.Step()) {
                    for (int r = clipper.DisplayStart; r < clipper.DisplayEnd; ++r) {
                        const auto& row = view.rows[static_cast<size_t>(r)];
                        ImGui::TextColored(t.text_dim, "%s", row[0].c_str());
                        ImGui::SameLine(0.0f, t.space_sm);
                        ImGui::TextColored(t.text, "mean %s \xC2\xB7 std %s", row[1].c_str(), row[2].c_str());
                    }
                }
            }
            ImGui::EndChild();
        }
    }
    properties_rows::Note(view.footer.c_str());
    // One value on columns of very different spreads: a note, not an error.
    if (!view.note.empty()) {
        properties_rows::Label("Note");
        properties_rows::Value(view.note, t.warning);
    }
}

void Properties::RenderLooseTruths(MLNode& node) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    properties_rows::Rows rows("##loose");
    if (!rows.ok) return;
    if (view_.data) {
        const auto& d = *view_.data;
        properties_rows::Label("Data", false, d.loaded ? d.store.c_str() : nullptr);
        ImGui::AlignTextToFramePadding();
        properties_rows::Value(d.label, t.text_bright);
        ImGui::TableSetColumnIndex(2);
        if (d.loaded) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.success, "%s", ICON_FA_CIRCLE_CHECK);
            cyxwiz::ui::Tooltip(("Loaded as " + d.store).c_str());
        } else {
            // An icon, not a chip: a chip widened the status column and left the
            // file name a few characters wide in a narrow panel.
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.pending, "%s", ICON_FA_CLOCK);
            cyxwiz::ui::Tooltip(d.note.c_str());
            properties_rows::Note("Not loaded");
        }
        if (!d.detail.empty()) properties_rows::Note(d.detail.c_str());
    }
    for (const auto* truth : view_.loose_truths) {
        if (shown_truth_keys_.count(truth->canonical_key)) continue;
        ImGui::PushID(truth->canonical_key.c_str());
        if (truth->quick_editable && !truth->canonical_key.empty()) {
            properties_rows::Label(truth->label.c_str());
            char buf[256];
            std::strncpy(buf, truth->value.c_str(), sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            ImGui::InputText("##effective", buf, sizeof(buf), ImGuiInputTextFlags_EnterReturnsTrue);
            if (ImGui::IsItemDeactivatedAfterEdit() && truth->value != buf) {
                properties_truth::WriteCanonicalAndAliases(node, truth->canonical_key, buf);
                NotifyEdited();
            }
            properties_rows::Status(truth->canonical_key.c_str());
        } else {
            properties_rows::ReadOnly(truth->label.c_str(), truth->value, truth->canonical_key.c_str());
        }
        ImGui::PopID();
    }
}

void Properties::RenderNodeProperties(MLNode& node) {
    properties_node_editors::RenderNodeProperties(
        node,
        properties_node_editors::RenderNodePropertiesContext{
            node_editor_,
            [this]() { NotifyEdited(); }
        });
}

// Plot and Dashboard nodes: the settings saved by their window, in words, with
// the saved text under Details (read-only). They are changed in the window.
void Properties::RenderViewSettings(MLNode& node) {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    const bool plot = node.type == NodeType::Plot;
    const char* key = plot ? "plot_spec" : "dashboard_spec";
    auto it = node.parameters.find(key);
    const std::string json = it != node.parameters.end() ? it->second : std::string();
    std::vector<std::pair<std::string, std::string>> rows;
    std::string problem;
    bool image_plot = false;
    if (plot) {
        cyxwiz::plot::PlotSpec spec;
        if (json.empty() || cyxwiz::plot::SpecFromJson(json, spec, &problem)) {
            // On images (TOFIX137): the image kind and its settings.
            const auto images = node_editor_ ? node_editor_->PlotImageInfoOf(node.id) : NodeEditor::PlotImageInfo{};
            if (images.images) {
                const auto* entry = cyxwiz::DataRegistry::Instance().GetImageDatasetEntry(images.dataset);
                rows = cyxwiz::plot::ImageSpecSummary(spec, images.gallery, cyxwiz::plot::UserImageDefaults(),
                                                      entry ? entry->ShownClassNames() : std::vector<std::string>());
                image_plot = true;
            } else {
                rows = cyxwiz::plot::SpecSummary(spec, cyxwiz::plot::UserBoundaryDefaults());
            }
        }
    } else {
        cyxwiz::dashboard::DashboardSpec spec;
        if (json.empty() || cyxwiz::dashboard::DashboardFromJson(json, spec, &problem)) rows = cyxwiz::dashboard::DashboardSummary(spec);
    }
    ImGui::PushTextWrapPos(0.0f);
    if (!problem.empty()) {
        ImGui::TextColored(t.warning, "The saved settings could not be read: %s", problem.c_str());
        ImGui::TextColored(t.text_dim, "Opening the %s starts from the defaults.", plot ? "Plot window" : "Dashboard");
    } else if (json.empty() && plot && !image_plot) {
        ImGui::TextColored(t.text_dim, "Not set up yet: open the Plot window to pick the plot type and columns.");
    }
    if (!rows.empty() && ImGui::BeginTable("##view_settings", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("##k", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Widgets ").x + 8.0f);
        ImGui::TableSetupColumn("##v", ImGuiTableColumnFlags_WidthStretch);
        for (const auto& [k, v] : rows) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextColored(t.text_dim, "%s", k.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", v.c_str());
        }
        ImGui::EndTable();
    }
    ImGui::TextColored(t.text_faint, "Data is read when the %s opens; only these settings are saved in the graph.",
                       plot ? "plot" : "dashboard");
    ImGui::PopTextWrapPos();
    if (!json.empty() && ImGui::TreeNode("Details##view_settings_json")) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "Saved as %s (set by the %s, read-only here)", key, plot ? "Plot window" : "Dashboard");
        ImGui::PopTextWrapPos();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_window);
        ImGui::BeginChild("##json", ImVec2(-1, ImGui::GetTextLineHeight() * 8), ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::PopStyleColor();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(json.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndChild();
        if (cyxwiz::ui::SecondaryButton("Copy", true, nullptr, cyxwiz::ui::ButtonSize::Small)) ImGui::SetClipboardText(json.c_str());
        ImGui::TreePop();
    }
}

// ---------------------------------------------------------------------------
// Advanced: position, connections, one raw-parameter table.

void Properties::RenderAdvanced(MLNode& node) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    if (!Section("Advanced", section_advanced_open_)) return;

    std::vector<cyxwiz::ui::KeyValue> facts;
    if (view_.has_position) {
        char pos[64];
        std::snprintf(pos, sizeof(pos), "(%.1f, %.1f)", view_.position_x, view_.position_y);
        facts.push_back({"Position", pos});
    }
    facts.push_back({"Connections", std::to_string(view_.links_in) + " in, " + std::to_string(view_.links_out) + " out"});
    cyxwiz::ui::KeyValueTable("##advanced_facts", facts, 1);

    if (view_.raw.empty()) return;
    ImGui::Spacing();
    ImGui::TextUnformatted("Raw parameters");
    ImGui::SameLine(0.0f, t.space_sm);
    ImGui::TextColored(t.text_dim, "what the graph file stores for this node");
    const float remove_width = cyxwiz::ui::ButtonWidth("Remove", cyxwiz::ui::ButtonSize::Small);
    // Keys are identifiers: size their column to the longest one (up to
    // 40% of the panel) rather than breaking them mid-word.
    float key_width = 0.0f;
    for (const auto& raw : view_.raw) key_width = std::max(key_width, ImGui::CalcTextSize(raw.key.c_str()).x);
    key_width = std::min(key_width + t.space_sm, ImGui::GetContentRegionAvail().x * 0.4f);
    if (ImGui::BeginTable("##raw", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, key_width);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Maps to", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("##remove", ImGuiTableColumnFlags_WidthFixed, remove_width);
        ImGui::TableNextRow();
        for (int c = 0; c < 3; ++c) {
            ImGui::TableSetColumnIndex(c);
            ImGui::TextColored(t.text_dim, "%s", c == 0 ? "Key" : c == 1 ? "Value" : "Maps to");
        }
        std::string remove_key;
        for (const auto& raw : view_.raw) {
            ImGui::PushID(raw.key.c_str());
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(raw.key.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_bright, "%s", raw.value.c_str());
            ImGui::PopTextWrapPos();
            if (!raw.value_note.empty()) {
                ImGui::TextColored(t.text_dim, "%s", raw.value_note.c_str());
                if (cyxwiz::ui::LinkButton("Copy full value")) ImGui::SetClipboardText(raw.value_full.c_str());
            }
            ImGui::TableSetColumnIndex(2);
            ImGui::PushTextWrapPos(0.0f);
            if (!raw.maps_to.empty()) ImGui::TextUnformatted(raw.maps_to.c_str());
            else ImGui::TextColored(t.text_faint, "%s", raw.cleanup_allowed ? "nothing (unused)" : "not mapped by the current rules");
            for (const auto& chip : raw.chips) {
                if (chip.kind == ChipKind::Ok) continue;
                properties_rows::Chip(chip);
            }
            if (!raw.cleanup_reason.empty()) ImGui::TextColored(t.text_dim, "%s", raw.cleanup_reason.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TableSetColumnIndex(3);
            if (raw.cleanup_allowed && cyxwiz::ui::DangerButton("Remove")) remove_key = raw.key;
            ImGui::PopID();
        }
        ImGui::EndTable();
        if (!remove_key.empty()) {
            node.parameters.erase(remove_key);
            NotifyEdited();
        }
    }
}

} // namespace gui
