#include "gui/overview_page.h"

#include "gui/job_views.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace cyxwiz::servernode::gui {

namespace ui = cyxwiz::ui;
using core::WindowTone;

namespace {

float Room() { return ImGui::GetContentRegionAvail().x; }

bool ActionButton(const core::WindowButton& button) {
    const char* const label = button.label.c_str();
    const float width = ui::ButtonWidth(label, ui::ButtonSize::Regular);
    const bool pressed = button.primary ? ui::PrimaryButton(label, button.enabled, nullptr, ui::ButtonSize::Regular, width)
                                        : ui::SecondaryButton(label, button.enabled, nullptr, ui::ButtonSize::Regular, width);
    ui::Tooltip(button.hint.c_str());
    return pressed;
}

// A card's name, and a link at its right
bool TitleWithLink(const char* title, const char* link) {
    const float left = ImGui::GetCursorScreenPos().x, room = Room(), width = WidthOf(Face::Strong, link);
    SayIn(room - width - Px(12.0f), Face::Title, ui::CurrentTokens().text_bright, title);
    At(room - width, left);
    return Link(Face::Strong, link);
}

}  // namespace

OverviewPage::Asked OverviewPage::Render(const core::NodeWindow& node, bool* goes_on) {
    Asked asked;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Head(node, asked);
    for (const auto& notice : node.notices) {
        Gap(12.0f);
        ui::NoticeLine(notice.text, ToneColour(notice.tone));
    }
    if (node.check) {
        Gap(18.0f);
        Check(*node.check);
    }
    int index = 0;
    for (const auto& job : node.jobs) {
        Gap(18.0f);
        BeginJobCard(job, index++);
        EndCard();
    }
    if (node.runs) {
        Gap(18.0f);
        const float gap = Px(18.0f), room = Room(), half = std::floor((room - gap) * 0.5f);
        if (half >= Px(290.0f)) {
            ImGui::BeginGroup();
            const float height = std::max(lent_height_, machine_height_);
            Lent(node, half, height, asked);
            ImGui::SameLine(0.0f, gap);
            Machine(node, half, height);
            ImGui::EndGroup();
        } else {
            Lent(node, room, 0.0f, asked);
            Gap(18.0f);
            Machine(node, room, 0.0f);
        }
        Gap(18.0f);
        Ended(node, asked);
    }
    if (!node.goes_on.empty() && goes_on && *goes_on) {
        const auto& t = ui::CurrentTokens();
        Gap(16.0f);
        const float gap = Px(10.0f);
        if (WidthOf(Face::Small, node.goes_on) + gap + WidthOf(Face::Small, "Got it") <= Room()) {
            Say(Face::Small, t.text_dim, node.goes_on);
            ImGui::SameLine(0.0f, gap);
        } else {
            Paragraph(Face::Small, t.text_dim, node.goes_on);
            Gap(4.0f);
        }
        if (Link(Face::Small, "Got it")) *goes_on = false;
    }
    ImGui::PopStyleVar();
    return asked;
}

void OverviewPage::Head(const core::NodeWindow& node, Asked& asked) {
    const auto& t = ui::CurrentTokens();
    const float left = ImGui::GetCursorScreenPos().x, room = Room();
    const float mark = Px(14.0f), gap = Px(20.0f), between = Px(8.0f);
    float buttons = 0.0f;
    for (const auto& action : node.actions) {
        buttons += ui::ButtonWidth(action.label.c_str(), ui::ButtonSize::Regular) + (buttons > 0.0f ? between : 0.0f);
    }
    const float words = room - 2.0f * mark;
    const bool beside = buttons == 0.0f || words - gap - buttons >= Px(300.0f);

    Mark(ToneColour(node.tone), 14.0f, Face::Head);
    ImGui::SameLine(0.0f, mark);
    ImGui::BeginGroup();
    const float width = beside && buttons > 0.0f ? words - gap - buttons : words;
    Paragraph(Face::Head, t.text_bright, node.title, width);
    if (!node.text.empty()) {
        Gap(4.0f);
        const float at = ImGui::GetCursorScreenPos().x, wide = std::min({width, Px(590.0f), Room()});
        const float end = Paragraph(Face::Body, t.text_dim, node.text, wide) + WidthOf(Face::Body, " ");
        if (!node.text_link.empty()) {
            const ImVec2 next = ImGui::GetCursorScreenPos();
            const bool behind = end + WidthOf(Face::Body, node.text_link) <= wide;
            if (behind) ImGui::SetCursorScreenPos({at + end, next.y - LineOf(Face::Body)});
            if (Link(Face::Body, node.text_link)) asked.action = core::NodeAction::OpenSettings;
            if (behind) {
                ImGui::SetCursorScreenPos(next);
                ImGui::Dummy({0.0f, 0.0f});
            }
        }
    }
    ImGui::EndGroup();
    if (node.actions.empty()) return;
    if (beside) {
        At(room - buttons, left);
    } else {
        Gap(14.0f);
        ImGui::SetCursorScreenPos({left + 2.0f * mark, ImGui::GetCursorScreenPos().y});
    }
    ImGui::BeginGroup();
    for (size_t i = 0; i < node.actions.size(); ++i) {
        if (i > 0) ImGui::SameLine(0.0f, between);
        if (ActionButton(node.actions[i])) asked.action = node.actions[i].action;
    }
    ImGui::EndGroup();
}

void OverviewPage::Check(const core::CheckNow& check) {
    const auto& t = ui::CurrentTokens();
    BeginCard("##check", Room());
    const float left = ImGui::GetCursorScreenPos().x, room = Room(), count = WidthOf(Face::Body, check.count);
    SayIn(room - count - Px(12.0f), Face::Body, t.text, check.text);
    At(room - count, left);
    Say(Face::Body, t.text_dim, check.count);
    Gap(10.0f);
    Bar(check.fraction, t.running, 6.0f);
    EndCard();
}

void OverviewPage::Lent(const core::NodeWindow& node, float width, float height, Asked& asked) {
    const auto& t = ui::CurrentTokens();
    BeginCard("##lent", width, height);
    if (TitleWithLink("What you lend", "Change")) asked.go = Go::Devices;
    for (const auto& device : node.lent) {
        Gap(14.0f);
        const float left = ImGui::GetCursorScreenPos().x, room = Room(), amount = WidthOf(Face::Body, device.amount);
        SayIn(room - amount - Px(12.0f), Face::Body, t.text, device.name);
        At(room - amount, left);
        Say(Face::Body, device.lent ? t.text : t.text_dim, device.amount);
    }
    if (node.lent.empty()) {
        Gap(14.0f);
        Say(Face::Body, t.text_dim, node.lent_words);
    }
    lent_height_ = EndCard();
}

void OverviewPage::Machine(const core::NodeWindow& node, float width, float height) {
    const auto& t = ui::CurrentTokens();
    BeginCard("##machine", width, height);
    SayIn(Room(), Face::Title, t.text_bright, "This machine now");
    float name = Px(104.0f), number = Px(108.0f);
    const float gap = Px(12.0f);
    if (Room() - name - number - 2.0f * gap < Px(80.0f)) {  // a narrow card: the bars before the distances
        name = number = 0.0f;
        for (const auto& use : node.use) {
            name = std::max(name, WidthOf(Face::Body, use.name));
            number = std::max(number, WidthOf(Face::Body, use.text));
        }
    }
    for (const auto& use : node.use) {
        Gap(12.0f);
        const float left = ImGui::GetCursorScreenPos().x, top = ImGui::GetCursorScreenPos().y, room = Room();
        SayIn(name, Face::Body, t.text, use.name);
        if (!use.device.empty()) ui::Tooltip(use.device.c_str());
        const float bar = room - name - number - 2.0f * gap;
        ImGui::SetCursorScreenPos({left + name + gap, top + std::floor((LineOf(Face::Body) - Px(6.0f)) * 0.5f)});
        Bar(use.fraction, t.accent_text, 6.0f, bar, use.own, t.caution);
        ImGui::SetCursorScreenPos({left + room - number, top});
        SayRight(number, Face::Body, t.text_dim, use.text);
    }
    if (!node.own_use.empty()) {
        Gap(12.0f);
        Mark(t.caution, 9.0f, Face::Body);
        ImGui::SameLine(0.0f, Px(9.0f));
        Say(Face::Body, t.text_dim, node.own_use);
    }
    machine_height_ = EndCard();
}

void OverviewPage::Ended(const core::NodeWindow& node, Asked& asked) {
    const auto& t = ui::CurrentTokens();
    BeginCard("##ended", Room());
    if (TitleWithLink("Last jobs", "All jobs")) asked.go = Go::Jobs;
    Gap(8.0f);
    if (node.ended.empty()) {
        Paragraph(Face::Body, t.text_dim, node.ended_words);
        EndCard();
        return;
    }
    const auto job = [&](int i) { return node.ended[static_cast<size_t>(i)]; };
    if (EndedJobRows(static_cast<int>(node.ended.size()), job, true)) asked.go = Go::Jobs;
    EndCard();
}

}  // namespace cyxwiz::servernode::gui
