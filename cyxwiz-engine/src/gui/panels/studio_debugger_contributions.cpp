// Studio Debugger > Model > Layers > Contributions (TOFIX178 6.4, approved
// mockup boards Main and Dense): how a Dense layer's output was computed for
// the picked sample, output = sum of w x x + b, from the captured input and
// weights of that step. The model's head explains an output (the predicted
// class first); a hidden Dense explains a unit (this sample's strongest
// first). A clicked row shows in the Inspector where its input comes from.

#include "studio_debugger_panel.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"

#include "../../core/count_text.h"
#include "../../core/dense_contributions.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/layer_view_presentation.h"
#include "../../core/where_it_looks_presentation.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_wrapped_text.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cyxwiz {

namespace lv = layer_view;
namespace ct = contributions;

namespace {

constexpr size_t kClassChoices = 6;
constexpr size_t kUnitChoices = 3;  // a hidden layer: its strongest units as buttons

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

std::string Fixed(double value, int digits) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.*f", digits, value);
    return buffer;
}

// Measure the actual strings at the active font size. The same row, including
// its weight and sample value, stays clickable in both layouts.
void RenderTerms(const std::vector<ct::Term>& terms, std::optional<size_t>& pick) {
    struct Row {
        std::string input, weight, sample, product;
    };
    const auto width = [](const std::string& text) { return ImGui::CalcTextSize(text.c_str()).x; };
    float input_width = width("Input"), weight_width = width("w"), sample_width = width("x");
    float product_width = width("w \xC3\x97 x");
    float peak = 0.0f;
    std::vector<Row> rows;
    rows.reserve(terms.size());
    for (const auto& term : terms) {
        const auto& row = rows.emplace_back(Row{"Input " + std::to_string(term.input), ct::Signed(term.w),
                                                Fixed(term.x, 3), ct::Signed(term.wx)});
        input_width = std::max(input_width, width(row.input));
        weight_width = std::max(weight_width, width(row.weight));
        sample_width = std::max(sample_width, width(row.sample));
        product_width = std::max(product_width, width(row.product));
        if (std::isfinite(term.wx)) peak = std::max(peak, std::fabs(term.wx));
    }

    const auto& style = ImGui::GetStyle();
    const float gap = style.ItemSpacing.x;
    const float line = ImGui::GetTextLineHeight();
    const float need = input_width + weight_width + sample_width + product_width +
                       8.0f * style.CellPadding.x + gap + 4.0f * line;
    const bool compact = ImGui::GetContentRegionAvail().x < need;
    if (!ImGui::BeginTable(compact ? "##compactTerms" : "##contributions", compact ? 1 : 4,
                           ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg))
        return;
    if (compact) {
        ImGui::TableSetupColumn("Input    /    w \xC3\x97 x", ImGuiTableColumnFlags_WidthStretch);
    } else {
        ImGui::TableSetupColumn("Input", ImGuiTableColumnFlags_WidthFixed, input_width);
        ImGui::TableSetupColumn("w", ImGuiTableColumnFlags_WidthFixed, weight_width);
        ImGui::TableSetupColumn("x", ImGuiTableColumnFlags_WidthFixed, sample_width);
        ImGui::TableSetupColumn("w \xC3\x97 x", ImGuiTableColumnFlags_WidthStretch);
    }
    ImGui::TableHeadersRow();
    const auto& tokens = ui::CurrentTokens();
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const auto& term = terms[i];
        ImGui::PushID(static_cast<int>(term.input));
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        const auto start = ImGui::GetCursorScreenPos();
        const float available = ImGui::GetContentRegionAvail().x;
        const bool stack_product = compact && input_width + gap + product_width > available;
        const bool stack_factors = compact && width("w  ") + weight_width + 2 * gap +
                                              width("x  ") + sample_width > available;
        const int lines = compact ? 2 + int(stack_product) + int(stack_factors) : 1;
        const float height = lines * line + (lines - 1) * style.ItemSpacing.y;
        if (ImGui::Selectable("##term", pick == term.input, ImGuiSelectableFlags_SpanAllColumns, ImVec2(0, height)))
            pick = term.input;
        ImGui::SetCursorScreenPos(start);
        ImGui::TextUnformatted(row.input.c_str());
        if (compact) {
            if (!stack_product) ImGui::SameLine(0.0f, input_width - width(row.input) + gap);
        } else {
            ImGui::TableNextColumn();
            ImGui::TextColored(DebuggerMuted(), "%s", row.weight.c_str());
            ImGui::TableNextColumn();
            ImGui::TextColored(DebuggerMuted(), "%s", row.sample.c_str());
            ImGui::TableNextColumn();
        }

        // Reserve the full signed value first. The bar alone can shrink to zero.
        const float room = ImGui::GetContentRegionAvail().x;
        const float bar = room - product_width - gap;
        if (bar > 0 && peak > 0 && std::isfinite(term.wx)) {
            const auto at = ImGui::GetCursorScreenPos();
            const float length = bar * (std::fabs(term.wx) / peak);
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(at.x, at.y + line * 0.2f), ImVec2(at.x + length, at.y + line * 0.8f),
                ui::ToU32(ui::DivergingAt(tokens, term.wx < 0 ? -0.9f : 0.9f)), 3.0f);
        }
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, room - width(row.product)));
        ImGui::TextUnformatted(row.product.c_str());
        if (compact) {
            ImGui::TextColored(DebuggerMuted(), "w  %s", row.weight.c_str());
            if (!stack_factors) ImGui::SameLine(0.0f, 2 * gap);
            ImGui::TextColored(DebuggerMuted(), "x  %s", row.sample.c_str());
        }
        ImGui::PopID();
    }
    ImGui::EndTable();
}

}  // namespace

void StudioDebuggerPanel::RenderContributions(const std::string& weight_name) {
    contributions_inspector_.clear();
    const auto& layers = layer_capture_->Layers();
    const CapturedLayer& layer = layers[selected_layer_];
    const CapturedTensor* input = layer.Find(CapturedTensorRole::Input);
    const CapturedTensor* output = layer.Find(CapturedTensorRole::Output);
    const CapturedTensor* weight = layer.Find(CapturedTensorRole::Parameter, weight_name);
    const CapturedTensor* bias = layer.Find(CapturedTensorRole::Parameter, "bias");
    if (!input || !weight || weight->tensor.Shape().size() != 2) {
        Wrapped(DebuggerMuted(), "The run did not keep this layer's input and weights (Layer capture: keep activations "
                                 "and parameters).");
        return;
    }
    const size_t outputs = weight->tensor.Shape()[0];
    const size_t inputs = weight->tensor.Shape()[1];
    const bool head = &layer == &layers.back();
    const auto& facts = ShownSampleFacts();
    const lv::OutputRule rule = lv::OutputRuleFromKey(facts.output_rule);
    const ct::Selection key{layer_capture_id_, selected_layer_, selected_layer_sample_, weight_name};
    try {
        const bool new_sample = !contributions_cache_ || contributions_cache_->selection != key;
        // Building the evaluation model copies the captured parameters. A first
        // device read can populate a lazy tensor, so defer misses during that copy.
        if (new_sample) {
            contributions_cache_.reset();
            contributions_output_ = -1;
            contributions_pick_.reset();
            if (LayerModelBuilding()) {
                Wrapped(DebuggerMuted(), "Rebuilding the run's model from its capture...");
                return;
            }
            const auto* next = head ? nullptr : layers[selected_layer_ + 1].Find(CapturedTensorRole::Output);
            contributions_cache_ = std::make_shared<ct::ViewCache>(
                key, input->tensor, output ? &output->tensor : nullptr, weight->tensor,
                bias ? &bias->tensor : nullptr, next ? &next->tensor : nullptr);
        }
        auto& cache = *contributions_cache_;
        const auto& x = cache.x;
        const auto& y = cache.y;
        const auto& by_strength = cache.by_strength;

        // Which output (the head) or unit (a hidden layer).
        std::vector<std::string> names;
        if (head) {
            names = where_it_looks::OutputNames(rule, outputs, facts.class_names);
            if (names.size() != outputs) {  // one logit: its name is its class
                names.assign(outputs, "the output");
            }
        }

        if (contributions_output_ < 0 || static_cast<size_t>(contributions_output_) >= outputs)
            contributions_output_ = static_cast<int>(by_strength.front());
        const size_t previous = static_cast<size_t>(contributions_output_);
        const auto output_name = [&](size_t o) {
            return head ? (outputs == 1 ? std::string("the logit") : names[o] + " logit") : "unit " + std::to_string(o);
        };

        if (outputs > 1) {
            std::vector<std::string> labels;
            float needed = 0.0f;
            const size_t count = std::min(outputs, head ? kClassChoices : kUnitChoices);
            for (size_t i = 0; i < count; ++i) {
                const size_t o = by_strength[i];
                labels.push_back(head ? (i == 0 ? "Predicted: " + names[o] : names[o]) : std::to_string(o));
                needed += ImGui::CalcTextSize(labels.back().c_str()).x + 24.0f;
            }

            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(DebuggerMuted(), head ? "Explain" : "Unit");
            SameLineIfFits(ImGui::GetFrameHeight() * 3.0f);
            const bool buttons = needed <= ImGui::GetContentRegionAvail().x;
            int choice = -1;
            if (buttons) {
                std::vector<const char*> texts;
                for (size_t i = 0; i < count; ++i) {
                    texts.push_back(labels[i].c_str());
                    if (by_strength[i] == previous) choice = static_cast<int>(i);
                }
                if (ui::SegmentedControl("ContributionsOutput", texts.data(), static_cast<int>(count), &choice) &&
                    choice >= 0)
                    contributions_output_ = static_cast<int>(by_strength[static_cast<size_t>(choice)]);
            }
            if (!buttons || outputs > count) {
                const std::string preview = choice < 0 ? output_name(previous) : (head ? "Another class" : "Unit");
                const float width = ImGui::CalcTextSize(preview.c_str()).x + ImGui::GetFrameHeight() * 2.0f;
                if (buttons) SameLineIfFits(width);
                ImGui::SetNextItemWidth(std::min(width, ImGui::GetContentRegionAvail().x));
                if (ImGui::BeginCombo("##ContributionsMore", preview.c_str())) {
                    for (size_t i = 0; i < outputs; ++i) {
                        const size_t o = buttons ? i : by_strength[i];
                        const std::string text = head ? (!buttons && i == 0 ? "Predicted: " + names[o] : names[o])
                            : output_name(o) + (y.size() == outputs ? " \xC2\xB7 " + Fixed(y[o], 3) : "");
                        ImGui::PushID(static_cast<int>(o));
                        if (ImGui::Selectable(text.c_str(), o == previous)) contributions_output_ = static_cast<int>(o);
                        ImGui::PopID();
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", output_name(previous).c_str());
            }
            SameLineIfFits(ImGui::CalcTextSize("The strongest units for this sample").x);
            Wrapped(DebuggerMuted(), head ? "The predicted class appears first."
                                          : "The strongest units for this sample appear first.");
        }

        // The terms.
        const size_t picked = static_cast<size_t>(contributions_output_);
        if (!cache.HasRow(picked) && LayerModelBuilding()) {
            Wrapped(DebuggerMuted(), "Rebuilding the run's model from its capture...");
            return;
        }
        const auto& e = cache.ExplainOutput(weight->tensor, picked);
        const CapturedLayer* source = selected_layer_ > 0 ? &layers[selected_layer_ - 1] : nullptr;
        // The layer the inputs were flattened from: the nearest earlier layer
        // with a [H, W, C] output of as many values.
        std::vector<size_t> source_shape;
        std::string source_name;
        for (size_t i = selected_layer_; i-- > 0;) {
            const CapturedTensor* out = layers[i].Find(CapturedTensorRole::Output);
            if (!out) continue;
            const auto per = lv::PerSampleShape(out->tensor.Shape());
            size_t elements = 1;
            for (size_t d : per) elements *= d;
            if (per.size() == 3 && elements == inputs) {
                source_shape = per;
                source_name = layers[i].node_name;
                break;
            }
            if (elements != inputs) break;  // a layer of another size: no flatten chain further back
        }
        const std::string from = source ? source->node_name : std::string("the input");
        ui::SpaceWrappedText("How " + output_name(picked) + " was computed for this sample: " +
                                     (head && outputs == 1 ? std::string("logit") : output_name(picked)) +
                                     " = the sum of w \xC3\x97 x + b over " +
                                     CountText(inputs) + " inputs (" + from + ")" +
                                     (head ? (rule == lv::OutputRule::Softmax ? ", then softmax over " + std::to_string(outputs) + " classes"
                                              : rule == lv::OutputRule::Sigmoid ? std::string(", then sigmoid")
                                                                                : std::string())
                                           : std::string()) +
                                     ". Select a row to inspect its input. The largest contributions appear first.",
                             DebuggerMuted());
        ImGui::Spacing();
        RenderTerms(e.top, contributions_pick_);

        // The sum, and what follows it.
        std::string line = "The sum of w \xC3\x97 x = " + Fixed(e.sum, 3) + ", b = " + Fixed(e.bias, 3) + ", " +
                           output_name(picked) + " = " + Fixed(e.value, 3);
        if (head && y.size() == outputs) {
            for (size_t o = 0; o < outputs && outputs > 1; ++o)
                if (o != picked) line += "; " + output_name(o) + " = " + Fixed(y[o], 3);
            const std::vector<float>* eval = EvalModelOutput();
            if (const auto p = lv::Predict(eval ? *eval : y, rule, facts.class_names))
                line += " \xE2\x86\x92 " + p->text + (eval ? " (the evaluation pass)" : "");
        } else if (!head && cache.after.size() == outputs) {
            line += " \xE2\x86\x92 " + layers[selected_layer_ + 1].node_name + " " + Fixed(cache.after[picked], 3);
        }
        if (e.rest > 0)
            line += ". " + CountText(e.rest) + " more inputs contribute " + Fixed(e.rest_sum, 3) + ".";
        ImGui::Spacing();
        BeginCard("ContributionsSum");
        ui::SpaceWrappedText(line, DebuggerText());
        EndCard();
        Wrapped(DebuggerFaint(), "The captured input and weights of this step: the same numbers the forward used. Blue "
                                 "lowers the output. Orange raises it.");

        // The Inspector's note for the clicked row.
        if (contributions_pick_) {
            const size_t i = *contributions_pick_;
            const std::string place = ct::InputPlace(i, source_shape);
            contributions_inspector_ = "Input " + std::to_string(i) + " of " + CountText(inputs) +
                                       (place.empty() ? "" : ": " + source_name + " at " + place +
                                                                 " (the Flatten keeps H, W, C order)") +
                                       ". Its weight towards " + output_name(picked) + " is " +
                                       ct::Signed(cache.InputWeight(i)) + ". The sample value is " +
                                       Fixed(x[i], 3) + ".";
        }
    } catch (const std::exception& e) {
        Wrapped(DebuggerMuted(), std::string("This view could not be read: ") + e.what());
    }
}

}  // namespace cyxwiz
