#include "leave_out_action.h"

#include "../node_editor.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../../core/count_text.h"
#include "../../core/data_registry.h"
#include "../../core/leave_out.h"
#include "../../core/live_graph_compile.h"
#include "../../core/media_row_filter_index.h"
#include "../../core/path_text.h"
#include "../../core/recipe_presentation.h"
#include "../../core/sound_index_service.h"

#include <imgui.h>

#include <algorithm>
#include <iterator>

namespace cyxwiz {

void LeaveOutAction::Read(const std::string& dataset) {
    blocker_.clear();
    input_id_ = -1;
    const auto* live = editor_ ? editor_->GetLiveCompile() : nullptr;
    const TrainingConfiguration* config = live ? live->Config() : nullptr;
    if (!editor_) blocker_ = "No graph is open";
    else if (const std::string column = SoundColumnOf(dataset); !column.empty())
        blocker_ = "They are named in a table: a Row Filter on its columns leaves the rows out, in Prepare";
    else if (!config || config->dataset_name != dataset) blocker_ = "The open graph does not train on this set";
    if (!blocker_.empty()) return;
    input_id_ = config->data_source_node_id;
    const bool compiled = compile_ != live->ResultSerial();
    if (compiled) {
        compile_ = live->ResultSerial();
        excluded_ = {config->excluded_files.begin(), config->excluded_files.end()};
        auto& registry = DataRegistry::Instance();
        folder_.clear();
        recordings_ = registry.IsAudioDataset(dataset);
        if (recordings_) {
            if (const auto entry = registry.CopyAudioDatasetEntry(dataset)) folder_ = PathText(entry->folder_path);
        } else if (const auto pictures = registry.CopyImageDatasetEntry(dataset)) {
            folder_ = pictures->folder_path;
        }
    }
    // Not each frame: a graph can leave out a hundred thousand names.
    if (!compiled && graph_ == live->GraphRevision()) return;
    graph_ = live->GraphRevision();
    names_.clear();
    for (recipe::Filter& filter : recipe::FiltersOf(input_id_, editor_->GetNodes(), editor_->GetLinks(), nullptr))
        if (filter.names) names_ = {std::make_move_iterator(filter.names->begin()), std::make_move_iterator(filter.names->end())};
}

LeaveOutAction::State LeaveOutAction::Of(const std::string& path, const std::string& name) const {
    if (names_.contains(name)) return State::ByName;
    return excluded_.contains(path) ? State::ByCondition : State::Used;
}

void LeaveOutAction::Apply(const std::string& dataset, const std::vector<std::string>& names, bool leave_out, const char* one,
                           const char* many) {
    const LeaveOutEdit edit = PlanLeaveOut(names, leave_out, input_id_, editor_->GetNodes(), editor_->GetLinks());
    said_of_ = dataset;
    const std::string count = CountText(names.size()) + " " + (names.size() == 1 ? one : many);
    said_ = !edit.refusal.empty() ? edit.refusal
            : leave_out           ? "Left out: " + count + " (Ctrl+Z on the canvas undoes it)."
                                  : "Used again: " + count + " (Ctrl+Z on the canvas undoes it).";
    switch (edit.what) {
        case LeaveOutEdit::What::Set:
            if (!editor_->SetStepParameters(edit.node_id, edit.parameters)) said_ = "The step could not be changed: its node is gone.";
            break;
        case LeaveOutEdit::What::Add:
            editor_->RequestStepAfter(edit.node_id, ::gui::NodeType::FilterRows, kLeaveOutName, edit.parameters);
            break;
        case LeaveOutEdit::What::Remove: editor_->RequestRemoveStep(edit.node_id); break;
        case LeaveOutEdit::What::Nothing: break;
    }
}

void LeaveOutAction::Render(const std::string& dataset, const std::vector<std::string>& paths, const char* one, const char* many) {
    if (paths.empty()) return;
    Read(dataset);
    // A sample left out by its name can come back; one a condition leaves out
    // comes back with the condition.
    std::vector<std::string> names;
    names.reserve(paths.size());
    size_t by_name = 0, by_condition = 0;
    for (const std::string& path : paths) {
        names.push_back(PathInsideFolder(path, folder_));
        // The compile names a recording inside its folder, a picture as it is listed.
        const State state = Of(recordings_ ? names.back() : path, names.back());
        by_name += state == State::ByName;
        by_condition += state == State::ByCondition;
    }
    const bool back = by_name == paths.size();
    const bool several = paths.size() > 1;
    const std::string label = back      ? (several ? "Use these " + CountText(paths.size()) + " again" : std::string("Use it again"))
                              : several ? "Leave these " + CountText(paths.size()) + " out"
                                        : std::string("Leave it out");
    std::string reason = blocker_;
    if (reason.empty() && by_condition == paths.size())
        reason = "A Filter of the graph leaves " + std::string(several ? "them" : "it") + " out already: its condition is in Prepare";
    ui::NextInRow(label.c_str(), ui::ButtonSize::Small);
    if (ui::SecondaryButton(label.c_str(), reason.empty(), reason.c_str())) Apply(dataset, names, !back, one, many);
    if (said_.empty() || said_of_ != dataset) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", said_.c_str());
    ImGui::PopTextWrapPos();
    if (on_show && ui::LinkButton("Show in Prepare")) on_show();
}

}  // namespace cyxwiz
