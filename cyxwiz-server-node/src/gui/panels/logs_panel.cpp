#include "gui/panels/logs_panel.h"

#include "gui/look.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <ctime>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {

constexpr const char* kLevels[] = {"Everything", "Information", "Warnings", "Errors"};
constexpr const char* kLevelNames[] = {"", "info", "warning", "error"};

std::string ClockText(std::int64_t time) {
    const auto when = static_cast<std::time_t>(time);
    char text[16] = "";
    if (const std::tm* local = std::localtime(&when)) std::strftime(text, sizeof(text), "%H:%M:%S", local);
    return text;
}

ImVec4 LevelColour(const std::string& level) {
    const auto& t = ui::CurrentTokens();
    if (level == "error" || level == "critical") return t.error;
    if (level == "warning") return t.warning;
    return t.text_dim;
}

bool Has(const std::string& text, const std::string& part) {
    return std::search(text.begin(), text.end(), part.begin(), part.end(), [](unsigned char a, unsigned char b) {
               return std::tolower(a) == std::tolower(b);
           }) != text.end();
}

}  // namespace

void LogsPanel::AskForLines() {
    asked_ = true;
    node_.Ask(&ipc::NodeWatch::Methods::GetLogs, lines_.Question(kLevelNames[level_]), std::chrono::seconds(10),
              [this, round = lines_.Round()](const grpc::Status& status, const pb::GetLogsResponse& answer) {
                  asked_ = false;
                  // Another level was chosen meanwhile, or the node is another one: that is asked for at once
                  if (round != lines_.Round()) return;
                  next_ = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                  problem_ = ipc::NodeWatch::WhyNot(status);
                  if (status.ok()) lines_.Take(round, answer);
              });
}

void LogsPanel::Render() {
    const auto& t = ui::CurrentTokens();
    if (meeting_ != node_.Meetings()) {
        meeting_ = node_.Meetings();
        lines_.Restart(true);
        next_ = {};
    }
    if (!asked_ && std::chrono::steady_clock::now() >= next_) AskForLines();

    Say(Face::Page, t.text_bright, "Logs");
    ImGui::SetNextItemWidth(Px(150.0f));
    if (ImGui::Combo("##level", &level_, kLevels, IM_ARRAYSIZE(kLevels))) {
        lines_.Restart(false);
        next_ = {};
    }
    ui::Tooltip("From this level on");
    ImGui::SameLine();
    // In a narrow window the field gives way, not the words of the box after it
    constexpr const char* kStay = "Stay at the newest line";
    const float left = ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x - CheckBoxWidth(kStay);
    ui::SearchField("##search", search_, sizeof(search_), "Search", std::clamp(left, Px(80.0f), Px(250.0f)));
    ImGui::SameLine();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + std::floor((ImGui::GetFrameHeight() - CheckBoxHeight()) * 0.5f));
    CheckBox(kStay, &at_end_);
    if (!problem_.empty()) ui::NoticeLine(problem_, t.caution);

    const std::string part = search_;
    std::vector<const pb::LogEntry*> shown;
    for (const auto& line : lines_.Lines()) {
        if (part.empty() || Has(line.message(), part) || Has(line.source(), part)) shown.push_back(&line);
    }
    ImGui::PushStyleColor(ImGuiCol_ChildBg, CurrentSurfaces().card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {Px(14.0f), Px(10.0f)});
    ImGui::BeginChild("##lines", {0.0f, 0.0f}, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_HorizontalScrollbar);
    if (shown.empty()) {
        Say(Face::Body, t.text_dim, !lines_.Known() ? "Asking the node..." : part.empty() ? "Nothing at this level." : "No line has this.");
    }
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {Px(8.0f), 0.0f});
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(shown.size()), LineOf(Face::Mono));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const auto& line = *shown[static_cast<size_t>(i)];
            Say(Face::Mono, t.text_dim, ClockText(line.timestamp()));
            ImGui::SameLine();
            const float level = ImGui::GetCursorPosX();
            Say(Face::Mono, LevelColour(line.level()), line.level());
            ImGui::SameLine(level + WidthOf(Face::Mono, "critical") + Px(8.0f));
            // One line each: a line break in a message would tear the list apart
            std::string text = (line.source().empty() ? "" : "[" + line.source() + "] ") + line.message();
            std::replace(text.begin(), text.end(), '\n', ' ');
            Say(Face::Mono, t.text, text);
        }
    }
    ImGui::PopStyleVar();
    if (at_end_) ImGui::SetScrollY(ImGui::GetScrollMaxY());
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

}  // namespace cyxwiz::servernode::gui
