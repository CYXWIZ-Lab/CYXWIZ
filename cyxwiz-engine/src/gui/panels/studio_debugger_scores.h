#pragma once

#include "../../core/training_run_scores.h"
#include "studio_debugger_widgets.h"

namespace cyxwiz {

// ImGui's default punctuation breaks can turn 0.409 into "0." and "409".
// Wrap a display copy at spaces, keeping the saved epoch message untouched.
inline void DrawMetricLine(std::string line) {
    const float width = ImGui::GetContentRegionAvail().x;
    for (size_t start = 0; start < line.size();) {
        const char* cut = nullptr;
        ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize(), width, 0.f,
                                        line.data() + start, line.data() + line.size(), &cut);
        const size_t fit = size_t(cut - line.data());
        if (fit == line.size() || fit == start) break;
        const auto space = line.rfind(' ', fit);
        if (space != std::string::npos && space > start) {
            line[space] = '\n';
            start = space + 1;
        } else {
            // A single field exceeds the dock. Prefer breaking before its value.
            const auto eq = line.rfind('=', fit - 1);
            const size_t split = eq != std::string::npos && eq >= start ? eq + 1 : fit;
            line.insert(split, 1, '\n');
            start = split + 1;
        }
    }
    ImGui::TextUnformatted(line.c_str());
}

// A click returns a retained event identity. A saved summary can outlive
// its event window, in which case the same rows remain readable.
inline uint64_t DrawRunScores(const TrainingRunScores& scores, uint64_t first_event = 0) {
    const auto kind = scores.kind;
    uint64_t jump = 0;
    if (!scores.train.epoch && !scores.validation.epoch && !scores.test.epoch && !scores.best.epoch) {
        ImGui::TextWrapped("%s", kind == RunMetric::Unknown ? "Split metrics were not recorded."
                                                          : "Waiting for the first training result.");
        return 0;
    }
    ImGui::PushID("runScores");
    const bool wide = ImGui::GetContentRegionAvail().x >= 31.f * ImGui::GetFontSize();
    const auto row = [&](const char* label, const RunScore& s, bool pending = false) {
        if (!s.epoch) return;
        ImGui::TableNextColumn();
        ImGui::PushID(label);
        if (first_event && s.sequence >= first_event) {
            if (ImGui::SmallButton(label)) jump = s.sequence;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect the recorded event for this result");
        } else {
            ImGui::TextColored(DebuggerAccentText(), "%s", label);
        }
        if (wide) ImGui::TableNextColumn();
        else SameLineIfFits(86.f);
        ImGui::Text("Epoch %d", s.epoch);
        if (wide) ImGui::TableNextColumn();
        DrawMetricLine("Loss " + ScoreNumber(s.loss) + "    " + ScoreText(kind, s, pending));
        if (!s.detail.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", s.detail.c_str());
        if (s.samples) ImGui::TextDisabled("%llu samples", static_cast<unsigned long long>(s.samples));
        if (s.step >= 0) ImGui::TextDisabled("Step %lld", static_cast<long long>(s.step));
        ImGui::PopID();
    };
    if (ImGui::BeginTable("##splits", wide ? 3 : 1, ImGuiTableFlags_RowBg | ImGuiTableFlags_PadOuterX)) {
        if (wide) {
            ImGui::TableSetupColumn("Split", ImGuiTableColumnFlags_WidthFixed, 8.5f * ImGui::GetFontSize());
            ImGui::TableSetupColumn("Epoch", ImGuiTableColumnFlags_WidthFixed, 6.f * ImGui::GetFontSize());
            ImGui::TableSetupColumn("Reading", ImGuiTableColumnFlags_WidthStretch);
        }
        row(scores.batch_pending ? "Training batch" : "Training", scores.train, scores.batch_pending);
        row("Validation", scores.validation);
        row("Best saved", scores.best);
        row("Restored", scores.restored);
        row("Held-out test", scores.test);
        ImGui::EndTable();
    }
    if (scores.validation_skipped)
        ImGui::TextWrapped("Validation skipped at epoch %d. Any earlier result retains its own epoch.", scores.train.epoch);
    if (scores.best.epoch) {
        DrawMetricLine(CheckpointText(kind, scores.best) + " at epoch " + std::to_string(scores.best.epoch) + ".");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Checkpoint choice uses the unrounded validation result. Test data does not select weights.");
    }
    if (scores.restored.epoch)
        ImGui::TextWrapped("Active weights restored from epoch %d.", scores.restored.epoch);
    else if (scores.test.epoch)
        ImGui::TextWrapped("Evaluated weights from epoch %d. No restore recorded.", scores.test.epoch);
    ImGui::PopID();
    return jump;
}

} // namespace cyxwiz
