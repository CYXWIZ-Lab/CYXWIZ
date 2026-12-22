#include "node_editor_task_nodes.h"

#include "node_editor.h"
#include "rl_task_view.h"
#include "ui_tokens.h"

#include <algorithm>
#include <string>

namespace gui::task_node_canvas {

namespace {

constexpr float kPadding = 10.0f;
constexpr float kGap = 8.0f;
constexpr float kRounding = 6.0f;
constexpr float kRowFont = 0.92f;  // a row's text beside the header's

// `text` cut to `width` with "..." when it is longer; whole characters only
std::string Fit(ImFont* font, float size, const std::string& text, float width) {
    if (width <= 0.0f) return {};
    const char* begin = text.c_str();
    if (font->CalcTextSizeA(size, FLT_MAX, 0.0f, begin).x <= width) return text;
    const float dots = font->CalcTextSizeA(size, FLT_MAX, 0.0f, "...").x;
    if (dots > width) return {};
    // The longest start of the text that fits beside the dots: halved, a measure a step (a width
    // grows with the text), not one measure for every character dropped
    size_t fits = 0, too_long = text.size();
    while (too_long - fits > 1) {
        size_t middle = fits + (too_long - fits) / 2;
        while (middle > fits && (static_cast<unsigned char>(text[middle]) & 0xC0) == 0x80) --middle;  // not inside a character
        if (middle == fits) {
            // Only one character between the two: its end is the next place to try
            middle = fits + 1;
            while (middle < too_long && (static_cast<unsigned char>(text[middle]) & 0xC0) == 0x80) ++middle;
            if (middle >= too_long) break;
        }
        if (font->CalcTextSizeA(size, FLT_MAX, 0.0f, begin, begin + middle).x + dots <= width) fits = middle;
        else too_long = middle;
    }
    return text.substr(0, fits) + "...";
}

float TextWidth(ImFont* font, float size, const std::string& text) {
    return text.empty() ? 0.0f : font->CalcTextSizeA(size, FLT_MAX, 0.0f, text.c_str()).x;
}

}  // namespace

Body Measure(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node, float zoom) {
    Body body;
    body.header_height = kHeaderHeight * zoom;
    body.row_height = kRowHeight * zoom;
    const int group = TaskNodeGroup(node.type);
    const TaskView& view = TaskViewOf(nodes, links, node);
    const bool in_task = view.read && group >= 0 && view.task.node_ids[static_cast<size_t>(group)] == node.id;
    if (in_task) {
        body.rows = cyxwiz::rl_task::BuildNodeBody(group, view.task.document.groups[static_cast<size_t>(group)],
                                                   view.Description(), view.Check());
        if (view.engine_group == group && view.engine_term >= 0 &&
            static_cast<size_t>(view.engine_term) < body.rows.rows.size())
            body.rows.rows[static_cast<size_t>(view.engine_term)].at_fault = true;
    } else {
        // Its Environment's task could not be read (another node's fault), or it feeds none: its own terms
        std::vector<cyxwiz::rl::TaskTerm> terms;
        std::string error;
        if (ReadTaskNodeTerms(node, terms, error)) {
            body.rows = cyxwiz::rl_task::BuildNodeBody(group, terms, view.Description(), nullptr);
        } else {
            body.rows.line = "Its terms cannot be read";
        }
    }
    body.size = ImVec2(kWidth * zoom, HeightOf(body.rows.rows.size()) * zoom);
    return body;
}

void Draw(ImDrawList* draw_list, const ImVec2& pos, const Body& body, const MLNode& node, ImU32 colour,
          int selected_term, bool node_selected, float zoom, ImFont* icons, const char* glyph) {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    ImFont* font = ImGui::GetFont();
    const float title_size = ImGui::GetFontSize();
    const float row_size = title_size * kRowFont;
    const float pad = kPadding * zoom;
    const float gap = kGap * zoom;
    const float rounding = kRounding * zoom;
    const ImVec2 max(pos.x + body.size.x, pos.y + body.size.y);

    // The body one step off the canvas, the header in the node's own colour over it
    draw_list->AddRectFilled(pos, max, cyxwiz::ui::ToU32(t.bg_raised), rounding);
    const ImVec4 header = cyxwiz::ui::Mix(t.bg_raised, ImGui::ColorConvertU32ToFloat4(colour), 0.35f);
    draw_list->AddRectFilled(pos, ImVec2(max.x, pos.y + body.header_height), cyxwiz::ui::ToU32(header), rounding,
                             ImDrawFlags_RoundCornersTop);
    if (node_selected)
        draw_list->AddRect(pos, max, cyxwiz::ui::ToU32(t.accent), rounding, 0, std::max(1.0f, 1.5f * zoom));

    // Header: the node's name, and the group's line at the right. The name keeps at least a third
    // of the header: a line too long for the rest is cut, never the name dropped for it.
    const float header_y = pos.y + (body.header_height - title_size) * 0.5f;
    const float icon_size = std::min(title_size, body.header_height * .75f);
    const float icon_width = icons->CalcTextSizeA(icon_size, FLT_MAX, 0, glyph).x;
    draw_list->AddText(icons, icon_size, ImVec2(pos.x + pad, pos.y + (body.header_height - icon_size) * .5f),
                       cyxwiz::ui::ToU32(t.text_bright), glyph);
    const float inner = body.size.x - 2.0f * pad - icon_width - gap;
    const std::string line = Fit(font, title_size, body.rows.line, inner * (2.0f / 3.0f) - gap);
    const float line_width = TextWidth(font, title_size, line);
    const std::string title = Fit(font, title_size, node.name, inner - (line_width > 0.0f ? line_width + gap : 0.0f));
    draw_list->AddText(font, title_size, ImVec2(pos.x + pad + icon_width + gap, header_y),
                       cyxwiz::ui::ToU32(t.text_bright), title.c_str());
    if (line_width > 0.0f)
        draw_list->AddText(font, title_size, ImVec2(max.x - pad - line_width, header_y), cyxwiz::ui::ToU32(t.text_dim),
                           line.c_str());

    // One row per term: its name, what it is (muted, cut to fit), its value at the right
    const ImU32 value_colour = cyxwiz::ui::ToU32(cyxwiz::ui::Mix(t.text, t.text_dim, 0.5f));
    // The marked row is the term Properties shows: the last one when the picked row is gone (an undo)
    const int marked = body.rows.rows.empty() ? kNoRow : std::min(selected_term, static_cast<int>(body.rows.rows.size()) - 1);
    float y = pos.y + body.header_height;
    for (size_t i = 0; i < body.rows.rows.size(); ++i, y += body.row_height) {
        const auto& row = body.rows.rows[i];
        const float text_y = y + (body.row_height - row_size) * 0.5f;
        if (node_selected && static_cast<int>(i) == marked) {
            const float bar = 3.0f * zoom;
            draw_list->AddRectFilled(ImVec2(pos.x + bar, y + 5.0f * zoom), ImVec2(pos.x + 2.0f * bar, y + body.row_height - 5.0f * zoom),
                                     cyxwiz::ui::ToU32(t.accent), 2.0f * zoom);
        }
        const float value_width = TextWidth(font, row_size, row.value);
        float room = inner - (value_width > 0.0f ? value_width + gap : 0.0f);
        const std::string name = Fit(font, row_size, row.name, room);
        const float name_width = TextWidth(font, row_size, name);
        draw_list->AddText(font, row_size, ImVec2(pos.x + pad, text_y), cyxwiz::ui::ToU32(row.at_fault ? t.caution : t.text),
                           name.c_str());
        room -= name_width + gap;
        const std::string note = Fit(font, row_size, row.note, room);
        if (!note.empty())
            draw_list->AddText(font, row_size, ImVec2(pos.x + pad + name_width + gap, text_y), cyxwiz::ui::ToU32(t.text_dim),
                               note.c_str());
        if (value_width > 0.0f)
            draw_list->AddText(font, row_size, ImVec2(max.x - pad - value_width, text_y), value_colour, row.value.c_str());
    }
    draw_list->AddText(font, row_size, ImVec2(pos.x + pad, y + (body.row_height - row_size) * 0.5f),
                       cyxwiz::ui::ToU32(t.accent_text), "+ Add a term");
}

int RowAt(const ImVec2& pos, const Body& body, const ImVec2& mouse) {
    if (mouse.x < pos.x || mouse.x >= pos.x + body.size.x || body.row_height <= 0.0f) return kNoRow;
    const float below = mouse.y - (pos.y + body.header_height);
    if (below < 0.0f || mouse.y >= pos.y + body.size.y) return kNoRow;
    const int row = static_cast<int>(below / body.row_height);
    return row >= static_cast<int>(body.rows.rows.size()) ? kAddRow : row;
}

}  // namespace gui::task_node_canvas

namespace gui {

int NodeEditor::SelectedTaskTerm(int node_id) const {
    const auto it = task_term_selected_.find(node_id);
    return it == task_term_selected_.end() ? 0 : it->second;
}

void NodeEditor::SelectTaskTerm(int node_id, int term) { task_term_selected_[node_id] = std::max(term, 0); }

bool NodeEditor::TakeTaskAddRequest(int node_id) {
    if (task_add_request_node_ != node_id) return false;
    task_add_request_node_ = -1;
    // Properties is drawn after the canvas in the frame of the click; a request older than that was
    // made while nothing showed the node
    return ImGui::GetFrameCount() - task_add_request_frame_ <= 1;
}

}  // namespace gui
