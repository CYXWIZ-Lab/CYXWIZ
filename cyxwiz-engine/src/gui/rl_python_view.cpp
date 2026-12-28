#include "rl_python_view.h"

#include "editor_fonts.h"
#include "icons.h"
#include "ui_buttons.h"
#include "ui_fonts.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace gui {

namespace {

namespace ui = cyxwiz::ui;

// The code, to read and select; its own scrollbars, as long as the script
void Code(const std::string& code) {
    ImFont* mono = cyxwiz::gui::GetEditorMonoFont(1.0f);
    if (mono) ImGui::PushFont(mono);
    const auto lines = std::count(code.begin(), code.end(), '\n') + 1;
    const float height = ImGui::GetTextLineHeight() * static_cast<float>(lines) + ImGui::GetStyle().FramePadding.y * 2.0f +
                         ImGui::GetStyle().ScrollbarSize;
    // Read only: ImGui does not write to the text
    ImGui::InputTextMultiline("##code", const_cast<char*>(code.c_str()), code.size() + 1, ImVec2(-1.0f, height),
                              ImGuiInputTextFlags_ReadOnly);
    if (mono) ImGui::PopFont();
}

}  // namespace

void RenderPython(const cyxwiz::rl_python::Page& page) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Spacing();
    if (!page.empty.empty()) {
        ui::TextWrapAnywhere(page.empty, t.text_dim);
        return;
    }
    for (const auto& script : page.scripts) {
        ImGui::PushID(script.id.c_str());
        ui::BeginCard("##script");
        ui::CardHeader(script.title.c_str());
        ui::TextWrapAnywhere(script.about, t.text_dim);
        if (!script.note.empty()) ui::NoticeLine(script.note, t.caution);
        if (!script.code.empty()) {
            Code(script.code);
            if (ui::SecondaryButton(ICON_FA_COPY " Copy")) ImGui::SetClipboardText(script.code.c_str());
            ui::Tooltip("Copies the script, to paste into a .py file and run with Python outside the Engine");
        }
        ui::EndCard();
        ImGui::PopID();
    }
    ui::BeginCard("##topics");
    for (const auto& topic : page.topics) {
        ImGui::PushID(topic.title.c_str());
        bool open = false;
        {
            ui::FontScope medium(ui::Font::Medium);
            open = ImGui::TreeNodeEx(topic.title.c_str(),
                                     ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanLabelWidth);
        }
        ui::Tooltip(open ? "Folds this topic" : "Shows this topic");
        if (open) ui::TextWrapAnywhere(topic.text, t.text);
        ImGui::PopID();
    }
    ui::EndCard();
}

}  // namespace gui
