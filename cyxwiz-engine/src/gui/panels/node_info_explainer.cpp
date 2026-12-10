#include "node_info_explainer.h"

#include "../../core/node_explainer_cyx_decoder.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

namespace cyxwiz {

namespace {

namespace ne = node_explainer;

constexpr float kStepSeconds = 1.25f;   // one step of the animation
constexpr float kDesignWidth = 296.0f;  // the mock's drawing width

// The drawing area in the mock's units, scaled to the panel's width.
struct Canvas {
    ImDrawList* dl = nullptr;
    ImVec2 origin;
    float s = 1.0f;
    float font = 13.0f;
    ImVec2 P(float x, float y) const { return ImVec2(origin.x + x * s, origin.y + y * s); }
    void Rect(float x, float y, float w, float h, float r, ImU32 fill) const {
        dl->AddRectFilled(P(x, y), P(x + w, y + h), fill, r * s);
    }
    void Outline(float x, float y, float w, float h, float r, ImU32 col, float thick) const {
        dl->AddRect(P(x, y), P(x + w, y + h), col, r * s, 0, thick * s);
    }
    // size: the mock's px (11 = labels, 12 = headings); anchor 0 left, 0.5 centre.
    void Text(float x, float y_baseline, const std::string& text, ImU32 col, float size = 11.0f,
              float anchor = 0.0f) const {
        const float px = font * size / 13.0f * s;
        ImFont* f = ImGui::GetFont();
        const ImVec2 extent = f->CalcTextSizeA(px, FLT_MAX, 0.0f, text.c_str());
        const ImVec2 at = P(x, y_baseline);
        dl->AddText(f, px, ImVec2(at.x - extent.x * anchor, at.y - px * 0.8f), col, text.c_str());
    }
    void Pill(float x, float y, float w, float h, ImU32 fill, const std::string& label, ImU32 text_col) const {
        Rect(x, y, w, h, h * 0.5f, fill);
        Text(x + w * 0.5f, y + h * 0.7f, label, text_col, 11.0f, 0.5f);
    }
};

ImU32 U32(const ImVec4& c, float alpha = 1.0f) { return ui::ToU32(ui::WithAlpha(c, c.w * alpha)); }

bool PassDone(const std::vector<ne::Step>& steps, size_t idx, float phase, int pass) {
    const ne::StepKind now = steps[idx].kind;
    if (now == ne::StepKind::Output || now == ne::StepKind::Gradient || now == ne::StepKind::Update) return true;
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& st = steps[i];
        if ((st.kind == ne::StepKind::Pass || st.kind == ne::StepKind::Cache) && st.pass == pass)
            return i < idx || (i == idx && phase > 0.6f);
    }
    return false;
}

void DrawCyxDecoder(const ne::CyxDecoderExplainer& view, ne::Mode mode, size_t idx, float phase) {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool gen = mode == ne::Mode::Generating;
    const int n = view.settings.repeat;
    const ne::Step& st = view.steps[idx];
    const int k = st.pass;
    const auto pass_col = [&t](int pass) { return t.series[(pass - 1) % ui::Tokens::kSeriesCount]; };
    const ImVec4 col = k ? pass_col(k) : t.accent;
    const ImU32 dim = U32(t.text_dim), faint = U32(t.text_faint), txt = U32(t.text);
    const ImU32 raised = U32(t.bg_raised), accent = U32(t.accent), on_accent = U32(t.on_accent);
    const ImU32 card = U32(ui::Mix(t.bg_window, t.bg_raised, 0.45f));
    const ImU32 empty = U32(ui::Mix(t.bg_raised, t.text_dim, 0.22f));
    const ImU32 on_series = U32(ImVec4(0.106f, 0.106f, 0.106f, 1.0f));  // dark text on a series fill

    const float width = ImGui::GetContentRegionAvail().x;
    Canvas c;
    c.dl = ImGui::GetWindowDrawList();
    c.s = std::clamp(width / kDesignWidth, 0.6f, 1.35f);
    c.font = ImGui::GetFontSize();
    c.origin = ImGui::GetCursorScreenPos();
    const float design_h = gen ? 290.0f : 262.0f;
    // The stage: a tone step off the panel, no outline.
    c.dl->AddRectFilled(c.origin, ImVec2(c.origin.x + width, c.origin.y + (design_h + 8.0f) * c.s), card,
                        t.rounding_card);
    c.origin.x += std::max(0.0f, (width - kDesignWidth * c.s) * 0.5f);
    c.origin.y += 6.0f * c.s;

    const auto is = [&st](ne::StepKind kind) { return st.kind == kind; };
    const bool pass_on = is(ne::StepKind::Pass) || is(ne::StepKind::Cache);
    const bool after = is(ne::StepKind::Output) || is(ne::StepKind::Gradient) || is(ne::StepKind::Update);

    // ---- This node
    c.Text(8, 14, "This node: 1 block, " + std::to_string(n) + (n == 1 ? " pass" : " passes"), dim);
    c.Pill(8, 24, 64, 20, is(ne::StepKind::Input) ? accent : raised, "x in", is(ne::StepKind::Input) ? on_accent : txt);
    // The step signal chip
    if (view.signal != "none") {
        const bool sig_on = is(ne::StepKind::Signal);
        const std::string label = view.signal == "step_embedding"
                                      ? (sig_on ? "+ e" + std::to_string(k) : std::string("+ e_k"))
                                      : std::string("+ x");
        c.Rect(8, 78, 56, 20, 10, sig_on ? U32(col) : U32(t.bg_raised, 0.8f));
        c.Text(36, 92, label, sig_on ? on_series : dim, 11.0f, 0.5f);
        c.dl->AddLine(c.P(64, 88), c.P(92, 88), sig_on ? U32(col) : faint, 1.5f * c.s);
    }
    // The block
    // Generating leaves room on the right for the caches.
    const float bx = 92, by = 54, bw = gen ? 128.0f : 132.0f, bh = 70;
    const float pulse = pass_on ? 0.5f + 0.5f * std::sin(phase * 3.14159265f) : 0.0f;
    c.Rect(bx, by, bw, bh, 8, raised);
    if (pass_on) {
        c.Rect(bx, by, bw, bh, 8, U32(col, pulse * 0.18f));
        c.Outline(bx, by, bw, bh, 8, U32(col), 2.0f);
    }
    c.Text(bx + 10, by + 18, "Block", txt, 12.0f);
    c.Text(bx + 10, by + 34, "attention, feed-forward", dim);
    // W, shared, with the gradient sum bar
    const bool upd = is(ne::StepKind::Update);
    const bool w_on = is(ne::StepKind::Gradient) || upd || pass_on;
    c.Rect(bx + 10, by + 42, bw - 20, 20, 10, upd ? accent : card);
    c.Text(bx + 20, by + 56, "W, shared", upd ? on_accent : (w_on ? U32(t.accent_text) : dim));
    if (!gen) {
        int added = 0;
        for (size_t i = 0; i <= idx; ++i) added += view.steps[i].kind == ne::StepKind::Gradient ? 1 : 0;
        if (is(ne::StepKind::Gradient) && phase < 0.55f) --added;
        const int shown = std::min(n, 12);
        const float seg = 40.0f / static_cast<float>(shown);
        for (int i = 0; i < shown; ++i) {
            const bool filled = i < static_cast<int>(std::lround(static_cast<double>(added) * shown / n)) || upd;
            c.Rect(bx + bw - 54 + i * seg, by + 49, std::max(seg - 1.0f, 1.0f), 6, 1,
                   filled ? U32(pass_col(n - i)) : empty);
        }
    }
    // The loop arrow
    const float lx = bx + bw + 12;
    const ImU32 loop_col = pass_on && n > 1 ? U32(col) : faint;
    c.dl->AddBezierCubic(c.P(bx + bw, by + bh - 12), c.P(lx + 14, by + bh - 12), c.P(lx + 14, by + 12),
                         c.P(bx + bw + 4, by + 12), loop_col, 1.5f * c.s);
    c.dl->AddTriangleFilled(c.P(bx + bw, by + 12), c.P(bx + bw + 6, by + 8.5f), c.P(bx + bw + 6, by + 15.5f),
                            loop_col);
    // A gradient chip flying into W
    if (is(ne::StepKind::Gradient) && phase < 0.6f) {
        const float p = std::min(phase / 0.55f, 1.0f);
        const float cx = lx + 10 - p * (lx - (bx + bw - 40)), cy = by + 20 + p * 32.0f;
        c.Rect(cx - 18, cy - 9, 36, 18, 9, U32(col));
        c.Text(cx, cy + 4, "grad " + std::to_string(k), on_series, 9.0f, 0.5f);
    }
    // Pass dots
    const int shown_dots = n <= 12 ? n : 10;
    const int more = n - shown_dots;
    const float dy = by + bh + 14;
    for (int i = 1; i <= shown_dots; ++i) {
        const bool done = PassDone(view.steps, idx, phase, i);
        const bool cur = (pass_on || is(ne::StepKind::Signal)) && i == k;
        c.dl->AddCircleFilled(c.P(bx + 6 + (i - 1) * 11.0f, dy), (cur ? 4.5f : 3.5f) * c.s,
                              done || cur ? U32(pass_col(i)) : empty);
    }
    float tx = bx + 6 + shown_dots * 11.0f;
    if (more > 0) {
        c.Text(tx - 4, dy + 4, "+" + std::to_string(more), dim);
        tx += 22;
    }
    const int current = pass_on || is(ne::StepKind::Signal) ? k : (after ? n : 0);
    c.Text(tx, dy + 4, "pass " + (current ? std::to_string(current) : std::string("-")) + " of " + std::to_string(n),
           dim);
    // Caches when generating: one per pass
    if (gen) {
        const float cx0 = lx + 22;
        const int rows = std::min(n, 6);
        c.Text(cx0, by - 4, n > 6 ? std::to_string(n) + " caches" : std::string("caches"), dim, 10.0f);
        for (int r = 1; r <= rows; ++r) {
            const int real = n <= 6 ? r : (r < 6 ? r : n);
            const float y = by + (r - 1) * 12.0f;
            bool grown = is(ne::StepKind::Output) || (is(ne::StepKind::Cache) && k == real && phase > 0.5f);
            for (size_t i = 0; i < idx && !grown; ++i)
                grown = view.steps[i].kind == ne::StepKind::Cache && view.steps[i].pass == real;
            for (int e = 0; e < 4; ++e) c.Rect(cx0 + e * 7.0f, y, 6, 8, 1, U32(pass_col(real), 0.55f));
            c.Rect(cx0 + 28, y, 6, 8, 1, grown ? U32(pass_col(real)) : empty);
        }
    }
    // Output
    const bool out_on = is(ne::StepKind::Output);
    c.dl->AddLine(c.P(bx + 40, by + bh), c.P(bx + 40, dy - 8), faint, 1.0f * c.s);
    c.Pill(8, dy + 14, gen ? 104.0f : 74.0f, 20, out_on ? accent : raised, gen ? "next token" : "output",
           out_on ? on_accent : txt);

    // ---- For reference: a stack of N separate blocks
    const float ry = 196;
    c.dl->AddLine(c.P(8, ry - 10), c.P(kDesignWidth - 8, ry - 10), U32(t.bg_input), 1.0f);
    if (n == 1) {
        c.Text(8, ry + 4, "For reference", dim);
        c.Text(8, ry + 22, "Repeat 1 is one Transformer Decoder block;", dim);
        c.Text(8, ry + 38, "raise Repeat to loop it.", dim);
    } else {
        c.Text(8, ry + 4, "For reference: a stack of " + std::to_string(n) + " separate blocks", dim);
        std::vector<int> list;
        if (n <= 8) {
            for (int i = 1; i <= n; ++i) list.push_back(i);
        } else {
            list = {1, 2, 3, 4, 5, 6, 0, n};
        }
        const float count = static_cast<float>(list.size());
        const float w = std::min(34.0f, (kDesignWidth - 16 - (count - 1) * 4) / count);
        for (size_t i = 0; i < list.size(); ++i) {
            const float x = 8 + static_cast<float>(i) * (w + 4), y = ry + 14;
            const int real = list[i];
            if (!real) {
                c.Text(x + w / 2, y + 19, "...", dim, 11.0f, 0.5f);
                continue;
            }
            const bool hidden_k = n > 8 && std::find(list.begin(), list.end(), k) == list.end() && i == 6;
            const bool lit = (pass_on || is(ne::StepKind::Gradient)) && (real == k || hidden_k);
            c.Rect(x, y, w, 30, 6, raised);
            if (lit) c.Outline(x, y, w, 30, 6, U32(pass_col(real)), 2.0f);
            c.Text(x + w / 2, y + 19, "W" + std::to_string(real), lit ? txt : dim, 10.0f, 0.5f);
        }
        c.Text(8, ry + 62, std::to_string(n) + " sets of weights: " + ne::FormatExplainerCount(view.stack_weights),
               dim);
        if (gen) c.Text(8, ry + 78, std::to_string(n) + " caches, the same as this node", dim);
    }
    ImGui::Dummy(ImVec2(width, (design_h + 8.0f) * c.s));
}

// The caption: its title bright, the rest in body text, wrapped as one paragraph.
void Caption(const ne::Step& step) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string text = step.title + " " + step.text;
    const size_t bright = step.title.size();
    ImFont* font = ImGui::GetFont();
    const float size = ImGui::GetFontSize();
    const float wrap = std::max(40.0f, ImGui::GetContentRegionAvail().x);
    const char* begin = text.c_str();
    const char* end = begin + text.size();
    int lines = 0;
    for (const char* line = begin; line < end;) {
        const char* stop = font->CalcWordWrapPositionA(1.0f, line, end, wrap);
        if (stop == line) stop = line + 1;
        const size_t a = static_cast<size_t>(line - begin), b = static_cast<size_t>(stop - begin);
        if (a < bright) {
            const size_t split = std::min(b, bright);
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_bright);
            ImGui::TextUnformatted(line, begin + split);
            ImGui::PopStyleColor();
            if (split < b) {
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::TextUnformatted(begin + split, stop);
            }
        } else {
            ImGui::TextUnformatted(line, stop);
        }
        ++lines;
        line = stop;
        while (line < end && *line == ' ') ++line;
    }
    // Keep the facts still while captions change length.
    for (; lines < 3; ++lines) ImGui::Dummy(ImVec2(1.0f, size));
}

}  // namespace

bool NodeInfoExplainer::Has(NodeType type) {
    return type == NodeType::CyxTransformerDecoder;
}

void NodeInfoExplainer::Render(NodeType type, const std::map<std::string, std::string>& parameters, bool example) {
    if (!Has(type)) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const ne::CyxDecoderExplainer view = ne::BuildCyxDecoderExplainer(parameters, mode_, example);
    if (view.steps.empty()) return;

    // A change of settings or tab starts the animation again.
    const std::string key = std::to_string(static_cast<int>(mode_)) + "|" + std::to_string(view.settings.repeat) +
                            "|" + view.signal + "|" + std::to_string(view.settings.d_model) + (example ? "|e" : "");
    if (key != shown_key_) {
        shown_key_ = key;
        step_ = 0;
        phase_ = 0.0f;
    }
    if (playing_) {
        phase_ += ImGui::GetIO().DeltaTime / kStepSeconds;
        while (phase_ >= 1.0f) {
            phase_ -= 1.0f;
            step_ = (step_ + 1) % view.steps.size();
        }
    }
    step_ = std::min(step_, view.steps.size() - 1);

    ImGui::PushID("how_it_works");
    ImGui::TextColored(t.text_dim, "%s", view.context.c_str());

    static const char* const kModes[] = {"Training", "Generating"};
    int selected = mode_ == ne::Mode::Generating ? 1 : 0;
    if (ui::SegmentedControl("##mode", kModes, 2, &selected)) {
        mode_ = selected == 1 ? ne::Mode::Generating : ne::Mode::Training;
    }
    // The three buttons at the right; on a new line when they do not fit.
    const char* const play_label = playing_ ? ICON_FA_PAUSE "##play" : ICON_FA_PLAY "##play";
    const float buttons = ui::ButtonWidth(ICON_FA_ROTATE_LEFT "##restart", ui::ButtonSize::Small) +
                          ui::ButtonWidth(play_label, ui::ButtonSize::Small) +
                          ui::ButtonWidth(ICON_FA_FORWARD_STEP "##step", ui::ButtonSize::Small) +
                          2.0f * t.space_xs;
    ui::SameLineRight(buttons, t.space_md);
    if (ui::GhostButton(ICON_FA_ROTATE_LEFT "##restart")) {
        step_ = 0;
        phase_ = 0.0f;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Start again");
    ImGui::SameLine(0.0f, t.space_xs);
    if (ui::GhostButton(play_label)) playing_ = !playing_;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", playing_ ? "Pause" : "Play");
    ImGui::SameLine(0.0f, t.space_xs);
    if (ui::GhostButton(ICON_FA_FORWARD_STEP "##step")) {
        playing_ = false;
        step_ = (step_ + 1) % view.steps.size();
        phase_ = 0.7f;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Next step");

    ImGui::Spacing();
    DrawCyxDecoder(view, mode_, step_, phase_);
    ImGui::Spacing();
    Caption(view.steps[step_]);
    ImGui::Spacing();

    if (ImGui::BeginTable("##facts", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthStretch, 0.55f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.45f);
        for (const auto& fact : view.facts) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "%s", fact.label.c_str());
            ImGui::TableNextColumn();
            const float w = ImGui::CalcTextSize(fact.value.c_str()).x;
            const float room = ImGui::GetContentRegionAvail().x;
            if (w < room) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + room - w);
            ImGui::TextUnformatted(fact.value.c_str());
        }
        ImGui::EndTable();
    }
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_faint);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(view.credit.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    ImGui::PopID();
}

}  // namespace cyxwiz
