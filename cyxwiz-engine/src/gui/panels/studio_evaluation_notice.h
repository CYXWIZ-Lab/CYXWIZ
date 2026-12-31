#pragma once

#include "../../core/studio_evaluation_presentation.h"
#include "studio_debugger_colors.h"

namespace cyxwiz {

inline void RenderEvaluationNotice(const char* id, const std::string& reason) {
    const auto summary = EvaluationSummary(reason);
    ImGui::PushTextWrapPos(0.0f);
    if (summary.empty()) {
        ImGui::TextColored(DebuggerMuted(), "Evaluation unavailable. %s", reason.c_str());
    } else {
        ImGui::TextColored(DebuggerToneColor(DebuggerTone::Warning), "%s", summary.c_str());
        ImGui::PushID(id);
        ImGui::PushID(reason.c_str());
        if (ImGui::TreeNodeEx("Details", ImGuiTreeNodeFlags_NoTreePushOnOpen))
            ImGui::TextUnformatted(reason.c_str());
        ImGui::PopID();
        ImGui::PopID();
    }
    ImGui::PopTextWrapPos();
}

}  // namespace cyxwiz
