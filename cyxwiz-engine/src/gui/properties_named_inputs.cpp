// The "Inputs" list in Properties (TOFIX145).
#include "properties_named_inputs.h"

#include "properties_sql_step.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <functional>
#include <vector>

namespace gui {

namespace {
namespace ui = cyxwiz::ui;

constexpr const char* kOpenTable = "Open in Table Viewer";
constexpr float kNameWidth = 110.0f;  // the narrowest useful name field

void Wrapped(const std::string& text, const ImVec4& colour) {
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
}

const cyxwiz::PipelineNodeRunFacts* CurrentFacts(const NodeEditor& editor, int id) {
    const auto* facts = FactsFor(&editor, id);
    return facts && !facts->stale ? facts : nullptr;
}
}  // namespace

InputWiring InputWiringOf(const NodeEditor& editor, const MLNode& node) {
    InputWiring wiring;
    wiring.pins.reserve(node.inputs.size());
    for (const auto& pin : node.inputs) wiring.pins.push_back(pin.id);
    for (const auto& link : editor.GetLinks())
        if (link.to_node == node.id) wiring.links.emplace_back(link.from_node, link.to_pin);
    return wiring;
}

cyxwiz::named_inputs::View NamedInputsView(const NodeEditor& editor, const MLNode& node,
                                           const cyxwiz::NamedInputsDefinition& inputs,
                                           const NodeEditor::DataStepContext& context) {
    std::vector<cyxwiz::named_inputs::Source> sources;
    sources.reserve(context.inputs.size());
    for (const auto& input : context.inputs) {
        const auto* facts = CurrentFacts(editor, input.id);
        sources.push_back({input.pin, input.type, input.name, facts ? facts->rows : -1});
    }
    return cyxwiz::named_inputs::BuildView(inputs, cyxwiz::NamedInputNames(node.parameters, inputs), sources,
                                           context.error);
}

bool RenderNamedInputs(NodeEditor& editor, const MLNode& node, const cyxwiz::named_inputs::View& view,
                       const NodeEditor::DataStepContext& context, const Properties::OpenTableCallback& open_table,
                       NamedInputsState& state) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!view.error.empty()) Wrapped(view.error, t.caution);

    // The edit runs after the rows are drawn: it changes the pins they show.
    std::function<std::string()> edit;
    int edited_pin = -1;
    for (size_t i = 0; i < view.rows.size(); ++i) {
        const auto& row = view.rows[i];
        // The pin stays the same through a rename and the removal of another
        // input, so a name being typed stays in its field. An input over the
        // limit has no pin.
        const int pin = i < node.inputs.size() ? node.inputs[i].id : -2 - static_cast<int>(i);
        ImGui::PushID(pin);

        const float remove_w = ui::ButtonWidth("Remove", ui::ButtonSize::Small);
        const float beside = ImGui::GetContentRegionAvail().x - remove_w - t.space_sm;
        std::string name = row.name;
        if (ui::TextField("##name", &name, beside >= kNameWidth ? beside : 0.0f)) {
            edit = [&editor, &node, i, name] { return editor.RenameNamedInput(node.id, i, name); };
            edited_pin = pin;
        }
        if (beside >= kNameWidth) ImGui::SameLine(0.0f, t.space_sm);
        if (ui::DangerButton("Remove", view.remove_reason.empty(), view.remove_reason.c_str())) {
            edit = [&editor, &node, i] { return editor.RemoveNamedInput(node.id, i); };
            edited_pin = pin;
        }

        const std::string& problem = state.refused_pin == pin ? state.refusal : row.problem;
        if (!problem.empty()) Wrapped(problem, t.caution);
        if (!row.source.empty()) Wrapped(row.source, row.connected ? t.text_dim : t.caution);
        if (row.connected) {
            const auto source = std::find_if(context.inputs.begin(), context.inputs.end(),
                                             [i](const auto& input) { return input.pin == static_cast<int>(i); });
            const auto* facts = source != context.inputs.end() ? CurrentFacts(editor, source->id) : nullptr;
            const bool open = facts && open_table && RegisteredTable(facts->output_dataset) != nullptr;
            ui::SameLineRight(ImGui::CalcTextSize(kOpenTable).x + 4.0f);
            if (ui::LinkButton(kOpenTable, open)) open_table(facts->output_dataset, source->name);
            if (!open && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("Run the step to load its input");
        }
        ImGui::Dummy(ImVec2(0.0f, t.space_xs));
        ImGui::PopID();
    }

    if (ui::SecondaryButton("Add input", view.add_reason.empty(), view.add_reason.c_str())) {
        edit = [&editor, &node] { return editor.AddNamedInput(node.id); };
        edited_pin = -1;
    }
    if (state.refused_pin == -1 && !state.refusal.empty()) Wrapped(state.refusal, t.caution);
    Wrapped(view.note, t.text_dim);

    if (!edit) return false;
    state.refusal = edit();
    state.refused_pin = state.refusal.empty() ? -1 : edited_pin;
    return state.refusal.empty();
}

}  // namespace gui
