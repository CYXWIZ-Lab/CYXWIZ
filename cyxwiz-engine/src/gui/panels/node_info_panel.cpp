#include "node_info_panel.h"
#include "../python_bundle_ui.h"
#include "../icons.h"
#include "../node_editor.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/node_metadata_registry.h"
#include "../../core/extension_node_registry.h"
#include "../../plugin/plugin_manager.h"
#include <imgui.h>
#include <algorithm>

namespace cyxwiz {

namespace {

const SupportAxisDefinition* FindSupportState(const NodeMetadata* metadata) {
    if (!metadata) return nullptr;
    auto it = std::find_if(
        metadata->support_axes.begin(),
        metadata->support_axes.end(),
        [](const SupportAxisDefinition& axis) {
            return axis.name == "Support State";
        });
    return it != metadata->support_axes.end() ? &*it : nullptr;
}

const SupportAxisDefinition* FindSupportAxis(const NodeMetadata* metadata,
                                             const char* axis_name) {
    if (!metadata) return nullptr;
    auto it = std::find_if(
        metadata->support_axes.begin(),
        metadata->support_axes.end(),
        [axis_name](const SupportAxisDefinition& axis) {
            return axis.name == axis_name;
        });
    return it != metadata->support_axes.end() ? &*it : nullptr;
}

ImVec4 SupportStateColor(const std::string& state) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (state == "real") return t.success;
    if (state == "partial") return t.warning;
    if (state == "blocked") return t.error;
    return t.pending;
}

std::string SupportStateLabel(const std::string& state) {
    if (state == "real") return "Real";
    if (state == "partial") return "Partial";
    if (state == "blocked") return "Blocked";
    return state.empty() ? "Unknown" : state;
}

std::string SupportAxisValueLabel(const std::string& value) {
    if (value == "real") return "Real";
    if (value == "partial") return "Partial";
    if (value == "blocked") return "Blocked";
    if (value == "none") return "None";
    if (value == "training_backend") return "Training backend";
    if (value == "pipeline_executor") return "Pipeline executor";
    if (value == "pipeline_operator_factory") return "Pipeline operator factory";
    if (value == "ui_only") return "UI-only";
    if (value == "rl_trainer") return "RL trainer";
    if (value == "reinforcement_learning") return "Reinforcement learning";
    if (value == "classic_ml") return "Classic ML";
    if (value == "deep_learning") return "Deep learning";
    if (value == "model_layer") return "Model layer";
    if (value == "activation") return "Activation";
    if (value == "loss") return "Loss";
    if (value == "optimizer") return "Optimizer";
    if (value == "regression") return "Regression";
    if (value == "multiclass_classification") return "Multiclass classification";
    if (value == "binary_classification") return "Binary classification";
    if (value == "supported") return "Supported";
    if (value == "unsupported") return "Unsupported";
    if (value == "fail_closed") return "Fail closed";
    if (value == "hard_fail") return "Hard fail";

    std::string label = value.empty() ? std::string("Unknown") : value;
    std::replace(label.begin(), label.end(), '_', ' ');
    return label;
}

// A section that folds (Blender-style): a chevron and the label; a click
// toggles `open`. `link`: drawn as a link in the accent text colour (the
// "More about this node" line under the brief); otherwise a section heading.
void Disclosure(const char* id, const char* label, bool* open, bool link) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::PushID(id);
    const float icon_w = ImGui::CalcTextSize(ICON_FA_CHEVRON_DOWN).x;
    const float gap = t.space_sm;
    const float wrap = std::max(1.0f, ImGui::GetContentRegionAvail().x - icon_w - gap);
    const ImVec2 label_size = ImGui::CalcTextSize(label, nullptr, false, wrap);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const ImVec2 size(icon_w + gap + label_size.x, label_size.y);
    if (ImGui::InvisibleButton("##disclosure", size)) *open = !*open;
    const bool hovered = ImGui::IsItemHovered();
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec4 text = link ? t.accent_text : t.text_bright;
    const float icon_scale = 0.75f;
    const float icon_px = ImGui::GetFontSize() * icon_scale;
    dl->AddText(ImGui::GetFont(), icon_px,
                ImVec2(at.x, at.y + (ImGui::GetTextLineHeight() - icon_px) * 0.5f),
                ui::ToU32(link ? t.accent_text : t.text_dim), *open ? ICON_FA_CHEVRON_DOWN : ICON_FA_CHEVRON_RIGHT);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + icon_w + gap, at.y),
                ui::ToU32(text), label, nullptr, wrap);
    if (link && hovered) {
        const float y = at.y + label_size.y;
        dl->AddLine(ImVec2(at.x + icon_w + gap, y), ImVec2(at.x + icon_w + gap + label_size.x, y),
                    ui::ToU32(t.accent_text));
    }
    ImGui::PopID();
}

// The header's labels follow one another and wrap to a new line instead of
// running past the panel's edge (frontend skill; the approved mock wraps).
void SameLineOrWrap(const std::string& text) {
    if (ImGui::GetItemRectSize().y > ImGui::GetTextLineHeight()) return;
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(text.c_str()).x) ImGui::NewLine();
}

bool ShouldShowSupportReason(const SupportAxisDefinition& axis) {
    if (axis.reason.empty()) return false;
    if (!axis.supported) return true;
    return axis.name == "Runtime" ||
           axis.name == "Compile" ||
           axis.name == "Training" ||
           axis.name == "Materializer";
}

} // namespace

NodeInfoPanel::NodeInfoPanel() : Panel("Info") {
    visible_ = true;
}

void NodeInfoPanel::Render() {
    if (!visible_) return;

    ImGui::SetNextWindowSize(ImVec2(320, 450), ImGuiCond_FirstUseEver);

    if (ImGui::Begin(GetName(), &visible_)) {
        RenderBody();
    }
    ImGui::End();
}

void NodeInfoPanel::RenderBody(const gui::MLNode* instance) {
    // An explicit inspector target takes precedence over a browser hover.
    // Keep the browser's pin and the standalone Info window independent.
    const auto explicit_extension = instance && !instance->extension_type_id.empty()
                                        ? BuildExtensionView(instance->extension_type_id)
                                        : std::optional<ExtensionView>{};
    {
        // A hover preview wins while it lasts (the browser may render after
        // this panel, so last frame's hover still counts); otherwise the
        // pinned node stays.
        const bool previewing_extension =
            preview_extension_ && ImGui::GetFrameCount() - preview_extension_frame_ <= 1 &&
            (!pinned_extension_ || pinned_extension_->type_id != preview_extension_->type_id);
        const bool previewing = !instance && (previewing_extension ||
                                (preview_metadata_ &&
                                 ImGui::GetFrameCount() - preview_frame_ <= 1 &&
                                 preview_type_ != selected_type_));
        const ExtensionView* extension = instance ? (explicit_extension ? &*explicit_extension : nullptr)
                                         : previewing_extension ? &*preview_extension_
                                         : (!previewing && pinned_extension_) ? &*pinned_extension_
                                                                              : nullptr;
        if (extension) {
            metadata_ = &extension->metadata;
            facts_ = &extension->facts;
        } else {
            metadata_ = instance ? NodeMetadataRegistry::Instance().GetMetadata(instance->type)
                                 : previewing ? preview_metadata_ : pinned_metadata_;
            facts_ = nullptr;
        }
        if (metadata_) {
            ImGui::PushTextWrapPos(0.0f);
            if (previewing) {
                ImGui::TextDisabled(ICON_FA_EYE " Preview - click the node to keep it here");
            } else if (instance || canvas_node_id_ >= 0) {
                ImGui::TextDisabled(ICON_FA_CIRCLE_CHECK " Selected node #%d", instance ? instance->id : canvas_node_id_);
            } else {
                ImGui::TextDisabled(ICON_FA_CIRCLE_CHECK " Selected node");
            }
            // The canvas node's own values over the type's defaults (TOFIX249).
            values_ = nullptr;
            const gui::MLNode* node = instance ? instance :
                                      !previewing && !extension && canvas_node_id_ >= 0 && node_lookup_
                                          ? node_lookup_(canvas_node_id_)
                                          : nullptr;
            if (node && node->type == metadata_->type) {
                node_values_.clear();
                for (const auto& param : metadata_->parameters) node_values_[param.name] = param.default_value;
                for (const auto& [key, value] : node->parameters) node_values_[key] = value;
                values_ = &node_values_;
            }

            RenderHeader();
            ImGui::PopTextWrapPos();
            ImGui::Separator();
            // Shown at once: the brief and How it works; everything longer
            // under "More about this node", closed (owner 2026-12-06).
            if (!metadata_->brief_description.empty()) {
                ImGui::Spacing();
                ImGui::TextWrapped("%s", metadata_->brief_description.c_str());
            }
            ImGui::Spacing();
            Disclosure("more", "More about this node", &more_open_, true);
            if (more_open_) RenderMore();

            if (!extension && NodeInfoExplainer::Has(metadata_->type)) {
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                Disclosure("how", "How it works", &how_open_, false);
                if (how_open_) {
                    std::map<std::string, std::string> defaults;
                    if (!values_) {
                        for (const auto& param : metadata_->parameters) defaults[param.name] = param.default_value;
                    }
                    explainer_.Render(metadata_->type, values_ ? *values_ : defaults, values_ == nullptr);
                }
            }
        } else {
            RenderPlaceholder();
        }
    }
    if (instance) {
        metadata_ = pinned_metadata_;
        facts_ = nullptr;
        values_ = nullptr;
    }
}

const char* NodeInfoPanel::GetIcon() const {
    return ICON_FA_CIRCLE_INFO;
}

void NodeInfoPanel::SetSelectedNode(NodeType type) {
    from_canvas_ = false;
    canvas_node_id_ = -1;
    pinned_extension_.reset();
    selected_type_ = type;
    pinned_metadata_ = type != NodeType::Unknown
                           ? NodeMetadataRegistry::Instance().GetMetadata(type)
                           : nullptr;
    metadata_ = pinned_metadata_;
}

std::optional<NodeInfoPanel::ExtensionView> NodeInfoPanel::BuildExtensionView(const std::string& type_id) {
    const auto descriptor = ExtensionNodeRegistry::Instance().Find(type_id);
    if (!descriptor) return std::nullopt;
    ExtensionProviderInfo provider;
    if (const auto* plugin = plugin::PluginManager::Instance().GetLoadedPlugin(descriptor->provider_id)) {
        provider.name = plugin->manifest.name;
        provider.version = plugin->manifest.version.ToString();
        provider.author = plugin->manifest.author;
    }
    ExtensionView view;
    view.type_id = type_id;
    view.metadata = descriptor->metadata;
    // The engine's plug icon, as the catalog uses for plugin nodes.
    if (view.metadata.icon.empty()) view.metadata.icon = ICON_FA_PLUG;
    const ExtensionPythonState python = python_ui::StateOf(descriptor->provider_id);
    view.facts = BuildExtensionInfoFacts(*descriptor, provider, &python);
    return view;
}

void NodeInfoPanel::SetSelectedExtension(const std::string& type_id) {
    from_canvas_ = false;
    canvas_node_id_ = -1;
    pinned_extension_ = BuildExtensionView(type_id);
    selected_type_ = NodeType::Unknown;
    pinned_metadata_ = nullptr;
}

void NodeInfoPanel::ShowCanvasNode(NodeType type, int node_id) {
    SetSelectedNode(type);
    from_canvas_ = true;
    canvas_node_id_ = node_id;
}

void NodeInfoPanel::ShowCanvasExtension(const std::string& type_id) {
    SetSelectedExtension(type_id);
    from_canvas_ = true;
}

void NodeInfoPanel::CanvasNodeRemoved() {
    if (from_canvas_) ClearSelection();
}

void NodeInfoPanel::PreviewExtension(const std::string& type_id) {
    if (!preview_extension_ || preview_extension_->type_id != type_id) {
        preview_extension_ = BuildExtensionView(type_id);
    }
    preview_extension_frame_ = ImGui::GetFrameCount();
}

void NodeInfoPanel::RenderProvidedBy() {
    if (!facts_ || facts_->provided_by.empty()) return;
    ImGui::TextUnformatted("Provided by");
    if (ImGui::BeginTable("##provided_by", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthStretch, 0.3f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.7f);
        for (const auto& [key, value] : facts_->provided_by) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", key.c_str());
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(value.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndTable();
    }
}

void NodeInfoPanel::PreviewNode(NodeType type) {
    if (type != preview_type_) {
        preview_type_ = type;
        preview_metadata_ = type != NodeType::Unknown
                                ? NodeMetadataRegistry::Instance().GetMetadata(type)
                                : nullptr;
    }
    preview_frame_ = ImGui::GetFrameCount();
}

void NodeInfoPanel::ClearSelection() {
    from_canvas_ = false;
    canvas_node_id_ = -1;
    pinned_extension_.reset();
    selected_type_ = NodeType::Unknown;
    pinned_metadata_ = nullptr;
    metadata_ = nullptr;
}

void NodeInfoPanel::RenderHeader() {
    if (!metadata_) return;
    const ui::Tokens& t = ui::CurrentTokens();

    // Icon and name
    ImGui::PushFont(ImGui::GetIO().Fonts->Fonts[0]); // Use default font (with icons)

    // Large icon
    ImGui::PushStyleColor(ImGuiCol_Text, t.accent_text);
    ImGui::SetWindowFontScale(1.5f);
    ImGui::TextUnformatted(metadata_->icon.c_str());
    ImGui::SetWindowFontScale(1.0f);
    ImGui::PopStyleColor();

    ImGui::SameLine();

    // Name
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 4);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_bright);
    ImGui::Text("%s", metadata_->name.c_str());
    ImGui::PopStyleColor();

    ImGui::PopFont();

    // Category badge
    if (facts_) {
        // Extension node: its plugin's own category, and what kind of node it is.
        ImGui::TextDisabled("%s", facts_->category_line.c_str());
        std::string chips;
        for (const auto& chip : facts_->chips) {
            if (!chips.empty()) chips += "  |  ";
            chips += chip;
        }
        ImGui::PushStyleColor(ImGuiCol_Text, t.accent_text);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(chips.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        return;
    }
    ImGui::TextDisabled("%s", GetCategoryDisplayName(metadata_->category).c_str());

    if (const auto* workflow_lane = FindSupportAxis(metadata_, "Workflow Lane")) {
        const std::string label = SupportAxisValueLabel(workflow_lane->value);
        SameLineOrWrap(std::string(ICON_FA_ROUTE " ") + label);
        ImGui::PushStyleColor(ImGuiCol_Text, t.series[0]);
        ImGui::Text("%s %s", ICON_FA_ROUTE, label.c_str());
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && !workflow_lane->reason.empty()) {
            ImGui::SetTooltip("%s", workflow_lane->reason.c_str());
        }
    }

    if (const auto* training_role = FindSupportAxis(metadata_, "Training Role")) {
        const std::string label = SupportAxisValueLabel(training_role->value);
        SameLineOrWrap(std::string(ICON_FA_MICROCHIP " ") + label);
        ImGui::PushStyleColor(ImGuiCol_Text, t.series[3]);
        ImGui::Text("%s %s", ICON_FA_MICROCHIP, label.c_str());
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && !training_role->reason.empty()) {
            ImGui::SetTooltip("%s", training_role->reason.c_str());
        }
    }

    if (const auto* task_type = FindSupportAxis(metadata_, "Task Type")) {
        const std::string label = SupportAxisValueLabel(task_type->value);
        SameLineOrWrap(std::string(ICON_FA_BULLSEYE " ") + label);
        ImGui::PushStyleColor(ImGuiCol_Text, t.series[1]);
        ImGui::Text("%s %s", ICON_FA_BULLSEYE, label.c_str());
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && !task_type->reason.empty()) {
            ImGui::SetTooltip("%s", task_type->reason.c_str());
        }
    }

    if (const auto* owner = FindSupportAxis(metadata_, "Implementation Owner")) {
        const std::string label = SupportAxisValueLabel(owner->value);
        SameLineOrWrap(std::string(ICON_FA_CODE_BRANCH " ") + label);
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
        ImGui::Text("%s %s", ICON_FA_CODE_BRANCH, label.c_str());
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && !owner->reason.empty()) {
            ImGui::SetTooltip("%s", owner->reason.c_str());
        }
    }

    if (const auto* support_state = FindSupportState(metadata_)) {
        SameLineOrWrap(std::string(ICON_FA_CIRCLE_CHECK " ") + SupportStateLabel(support_state->value));
        ImGui::PushStyleColor(
            ImGuiCol_Text,
            SupportStateColor(support_state->value));
        ImGui::Text("%s %s",
                    support_state->supported
                        ? ICON_FA_CIRCLE_CHECK
                        : ICON_FA_TRIANGLE_EXCLAMATION,
                    SupportStateLabel(support_state->value).c_str());
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered() && !support_state->reason.empty()) {
            ImGui::SetTooltip("%s", support_state->reason.c_str());
        }
    }

    // Status badge (if template or deprecated)
    if (metadata_->IsTemplate()) {
        SameLineOrWrap(ICON_FA_CLOCK " Coming Soon");
        ImGui::PushStyleColor(ImGuiCol_Text, t.pending);
        ImGui::Text("%s Coming Soon", ICON_FA_CLOCK);
        ImGui::PopStyleColor();
    } else if (metadata_->IsDeprecated()) {
        SameLineOrWrap(ICON_FA_TRIANGLE_EXCLAMATION " Deprecated");
        ImGui::PushStyleColor(ImGuiCol_Text, t.warning);
        ImGui::Text("%s Deprecated", ICON_FA_TRIANGLE_EXCLAMATION);
        ImGui::PopStyleColor();
    }
}

// Everything longer than the brief, in today's order: the help text, support,
// pins, parameters, the example and (extension nodes) who provides it.
void NodeInfoPanel::RenderMore() {
    if (!metadata_) return;
    ImGui::Indent(ImGui::GetStyle().IndentSpacing * 0.5f);
    if (!metadata_->help_text.empty()) {
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
        ImGui::TextWrapped("%s", metadata_->help_text.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::Spacing();
    if (!metadata_->support_axes.empty()) RenderSupport();
    RenderPorts();
    RenderParameters();
    if (!metadata_->example_usage.empty()) RenderExamples();
    if (facts_) RenderProvidedBy();
    ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.5f);
}

void NodeInfoPanel::RenderSupport() {
    if (!metadata_ || metadata_->support_axes.empty()) return;
    const ui::Tokens& t = ui::CurrentTokens();

    ImGui::Text("%s Support", ICON_FA_CIRCLE_INFO);
    ImGui::Indent(16.0f);

    for (const auto& axis : metadata_->support_axes) {
        const ImVec4 color = axis.supported
            ? t.success
            : t.error;
        const char* icon = axis.supported
            ? ICON_FA_CIRCLE_CHECK
            : ICON_FA_TRIANGLE_EXCLAMATION;

        ImGui::PushStyleColor(ImGuiCol_Text, color);
        ImGui::TextUnformatted(icon);
        ImGui::PopStyleColor();

        ImGui::SameLine();
        ImGui::Text("%s", axis.name.c_str());
        ImGui::SameLine();
        const std::string axis_value = SupportAxisValueLabel(axis.value);
        ImGui::TextDisabled("%s", axis_value.c_str());

        if (ShouldShowSupportReason(axis)) {
            ImGui::Indent(18.0f);
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
            ImGui::TextWrapped("%s", axis.reason.c_str());
            ImGui::PopStyleColor();
            ImGui::Unindent(18.0f);
        }
    }

    ImGui::Unindent(16.0f);
    ImGui::Spacing();
}

void NodeInfoPanel::RenderPorts() {
    if (!metadata_) return;

    // Inputs
    if (!metadata_->inputs.empty()) {
        ImGui::Text("%s Inputs", ICON_FA_RIGHT_TO_BRACKET);
        ImGui::Indent(16.0f);

        for (const auto& port : metadata_->inputs) {
            ImU32 color = GetPinTypeColor(port.type);
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(color));
            ImGui::Text("%s", ICON_FA_CIRCLE);
            ImGui::PopStyleColor();

            ImGui::SameLine();
            ImGui::Text("%s", port.name.c_str());

            ImGui::SameLine();
            ImGui::TextDisabled("(%s)", ::gui::PinTypeName(port.type));

            if (!port.required) {
                ImGui::SameLine();
                ImGui::TextDisabled("[optional]");
            }

            if (!port.description.empty()) {
                ImGui::Indent(16.0f);
                ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
                ImGui::TextWrapped("%s", port.description.c_str());
                ImGui::PopStyleColor();
                ImGui::Unindent(16.0f);
            }
        }

        ImGui::Unindent(16.0f);
        ImGui::Spacing();
    }

    // Outputs
    if (!metadata_->outputs.empty()) {
        ImGui::Text("%s Outputs", ICON_FA_RIGHT_FROM_BRACKET);
        ImGui::Indent(16.0f);

        for (const auto& port : metadata_->outputs) {
            ImU32 color = GetPinTypeColor(port.type);
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(color));
            ImGui::Text("%s", ICON_FA_CIRCLE);
            ImGui::PopStyleColor();

            ImGui::SameLine();
            ImGui::Text("%s", port.name.c_str());

            ImGui::SameLine();
            ImGui::TextDisabled("(%s)", ::gui::PinTypeName(port.type));

            if (!port.description.empty()) {
                ImGui::Indent(16.0f);
                ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
                ImGui::TextWrapped("%s", port.description.c_str());
                ImGui::PopStyleColor();
                ImGui::Unindent(16.0f);
            }
        }

        ImGui::Unindent(16.0f);
        ImGui::Spacing();
    }
}

void NodeInfoPanel::RenderParameters() {
    if (!metadata_ || metadata_->parameters.empty()) return;

    ImGui::Text("%s Parameters", ICON_FA_SLIDERS);
    ImGui::Indent(16.0f);

    for (const auto& param : metadata_->parameters) {
        // Parameter name and type
        ImGui::Text("%s", param.name.c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("(%s)", param.type.c_str());

        // The canvas node's value, with the default beside it when they
        // differ (TOFIX249); without a node, the default.
        std::string value = param.default_value;
        if (values_) {
            const auto it = values_->find(param.name);
            if (it != values_->end()) value = it->second;
        }
        if (!value.empty()) {
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().accent_text);
            ImGui::Text("= %s", value.c_str());
            ImGui::PopStyleColor();
        }
        if (values_ && value != param.default_value) {
            const std::string note =
                "default " + (param.default_value.empty() ? std::string("(none)") : param.default_value);
            ImGui::SameLine();
            // Never past the right edge: a long note starts its own line.
            if (ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(note.c_str()).x) {
                ImGui::NewLine();
                ImGui::Indent(16.0f);
                ImGui::TextDisabled("%s", note.c_str());
                ImGui::Unindent(16.0f);
            } else {
                ImGui::TextDisabled("%s", note.c_str());
            }
        }

        // Description
        if (!param.description.empty()) {
            ImGui::Indent(16.0f);
            ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
            ImGui::TextWrapped("%s", param.description.c_str());
            ImGui::PopStyleColor();
            ImGui::Unindent(16.0f);
        }

        // Enum values
        if (!param.enum_values.empty()) {
            ImGui::Indent(16.0f);
            ImGui::TextDisabled("Options:");
            for (const auto& val : param.enum_values) {
                ImGui::SameLine();
                ImGui::TextDisabled("%s", val.c_str());
            }
            ImGui::Unindent(16.0f);
        }
    }

    ImGui::Unindent(16.0f);
    ImGui::Spacing();
}

void NodeInfoPanel::RenderExamples() {
    if (!metadata_ || metadata_->example_usage.empty()) return;

    ImGui::Text("%s Example", ICON_FA_CODE);
    ImGui::Indent(16.0f);

    // Code block: a tinted area, no outline (frontend skill; TOFIX249).
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::CurrentTokens().bg_input);
    ImGui::BeginChild("ExampleCode", ImVec2(0, 80), ImGuiChildFlags_None);

    ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text);
    ImGui::TextWrapped("%s", metadata_->example_usage.c_str());
    ImGui::PopStyleColor();

    ImGui::EndChild();
    ImGui::PopStyleColor();

    ImGui::Unindent(16.0f);
    ImGui::Spacing();
}

void NodeInfoPanel::RenderPlaceholder() {
    ui::EmptyState(ICON_FA_CIRCLE_INFO, "Select a node to view details",
                   "Click a node in the Nodes panel to keep its details here; hover to preview");
}

ImU32 NodeInfoPanel::GetPinTypeColor(PinType type) const {
    // The shared pin data-type colour (theme series colours)
    return ui::ToU32(gui::PinTypeColour(type));
}

} // namespace cyxwiz
