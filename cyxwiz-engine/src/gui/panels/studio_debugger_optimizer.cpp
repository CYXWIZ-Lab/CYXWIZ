#include "studio_debugger_panel.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"
#include "../ui_buttons.h"
#include "../../core/checkpoint_payload_io.h"
#include "../../core/layer_capture_store.h"
#include "../../core/project_manager.h"
#include "../../core/training_manager.h"
#include <algorithm>
#include <charconv>

namespace cyxwiz {
namespace {
namespace fs = std::filesystem;

struct RetainedPoint {
    fs::path path;
    CheckpointSummary summary;
    int step = 0;
};
struct VerifiedPoint {
    CheckpointPreview archive;
    CheckpointManifestV2 manifest;
    std::string error;
};

std::vector<RetainedPoint> DiscoverPoints(const fs::path& root, const std::string& id, std::string& error) {
    std::vector<RetainedPoint> result;
    if (id.empty() || id == "." || id == ".." || fs::path(id).filename() != id || !root.is_absolute()) return result;
    const auto folder = root / id;
    auto paths = RunResumeCheckpoints(folder);
    if (auto best = FindRunCheckpoint(folder, RunCheckpoint::Best)) paths.push_back(*best);
    for (const auto& path : paths) {
        const auto summary = ReadCheckpointSummary(path, error);
        if (!summary || summary->run_id != id || summary->format != 2 || summary->next_batch) continue;
        auto manifest = LoadCheckpointManifestV2(path, error);
        if (manifest && manifest->run_id == id)
            result.push_back({path, *summary, manifest->optimizer_step});
    }
    return result;
}

void LoadVerified(const RetainedPoint& point, VerifiedPoint& result) {
    auto& error = result.error;
    const auto view = OpenCheckpoint(point.path, error);
    if (!view) return;
    const auto manifest = LoadCheckpointManifestV2(point.path, error);
    if (!manifest || manifest->run_id != point.summary.run_id || manifest->optimizer_step != point.step ||
        view->Runtime().optimizer_step_count != point.step || view->Runtime().completed_epoch != point.summary.completed_epoch ||
        view->Summary().kind != point.summary.kind || view->Runtime().in_epoch) {
        error = "The checkpoint changed or has an incompatible cursor.";
        return;
    }
    if (ReadCheckpointPreview(point.path, *manifest, result.archive, error)) result.manifest = *manifest;
}

int Owner(const std::string& name, const TrainingRunRecord& record) {
    const size_t dot = name.find('.');
    if (name.rfind("layer",0) != 0 || dot == std::string::npos || dot <= 5) return -1;
    size_t index = 0;
    const auto parsed = std::from_chars(name.data()+5, name.data()+dot, index);
    if (parsed.ec != std::errc{} || parsed.ptr != name.data()+dot || index >= record.module_nodes.size()) return -1;
    return record.module_nodes[index];
}
} // namespace

struct StudioOptimizerView {
    bool loading = true, reading = false, busy = false, reveal = false;
    std::string error, parameter, result;
    std::vector<RetainedPoint> points;
    std::shared_ptr<VerifiedPoint> verified;
    std::map<std::pair<std::string,std::vector<size_t>>, size_t> offsets;
    int selected = -1, previous = -1;
    uint64_t task = 0;
};

void StudioDebuggerPanel::RenderOptimizer() {
    const auto& record = *shown_training_record_;
    if (!optimizer_) {
        optimizer_ = std::make_shared<StudioOptimizerView>();
        auto state = optimizer_;
        auto folder = std::filesystem::path(ProjectManager::Instance().GetProjectRoot()) / "checkpoints";
        const auto id = record.checkpoint_id.empty() ? record.run_id : record.checkpoint_id;
        // Older runs can be inspected by exact ID in the active project's checkpoint
        // folder. That does not establish project membership or grant canvas focus.
        if (!record.checkpoint_folder.empty() && Recording().project == StudioProjectKey(ProjectManager::Instance().GetProjectRoot())) {
            const std::filesystem::path saved(record.checkpoint_folder);
            if (saved.is_absolute() && saved.filename() == id && !Recording().project.empty())
                folder = saved.parent_path();
        }
        auto points = std::make_shared<std::vector<RetainedPoint>>();
        auto error = std::make_shared<std::string>();
        AsyncTaskManager::Instance().RunAsync("Studio Debugger: list retained checkpoints",
            [points,error,folder,id](LambdaTask&) { *points = DiscoverPoints(folder,id,*error); }, nullptr,
            [state,points,error](bool ok,const std::string& why) {
                state->loading = false;
                state->points = std::move(*points);
                state->error = ok ? *error : why;
            });
    }
    auto& state = *optimizer_;
    ImGui::TextColored(DebuggerBright(), "Optimizer state");
    if (state.loading) { ImGui::TextDisabled("Looking for retained checkpoints..."); return; }
    if (state.points.empty()) {
        ImGui::TextWrapped("%s", state.error.empty() ? "No retained epoch checkpoint here. A curve cannot reconstruct optimizer state." : state.error.c_str());
        return;
    }
    const auto select = [&](int i) {
        auto keep = optimizer_;
        const auto point = state.points[i];
        state.selected = i;
        state.previous = -1;
        state.result.clear();
        state.reading = true;
        state.verified.reset();
        replay_.playing = false;
        SeekReplayEpoch(point.summary.completed_epoch);
        auto loaded = std::make_shared<VerifiedPoint>();
        AsyncTaskManager::Instance().RunAsync("Studio Debugger: verify model and optimizer",
            [loaded,point](LambdaTask&) { LoadVerified(point,*loaded); }, nullptr,
            [keep,loaded](bool ok, const std::string& why) {
                if (!ok) loaded->error = why.empty() ? "Read cancelled" : why;
                keep->verified = loaded;
                keep->reading = false;
            });
    };
    for (int i = 0; i < static_cast<int>(state.points.size()); ++i) {
        const auto& p = state.points[i];
        const auto title = std::string(p.summary.kind == CheckpointKind::Resume ? "Resume " : "Best ") +
                           std::to_string(p.step) + "  /  epoch " + std::to_string(p.summary.completed_epoch);
        if (i) SameLineIfFits(ui::ButtonWidth(title.c_str(),ui::ButtonSize::Small));
        ImGui::PushID(i);
        if (ui::GhostButton(title.c_str(), !state.reading && !state.busy, "Wait for verification",
                             state.selected == i && p.summary.completed_epoch == replay_.epoch)) select(i);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Verify every saved file, then inspect this step without resuming training");
        ImGui::PopID();
    }
    if (state.reading) { ImGui::TextDisabled("Checking saved files..."); return; }
    if (state.busy) {
        ImGui::TextWrapped("Replaying a private copy of the earlier state...");
        if (ui::DangerButton("Cancel verification")) AsyncTaskManager::Instance().Cancel(state.task);
        return;
    }
    if (state.selected < 0 || state.points[state.selected].summary.completed_epoch != replay_.epoch) {
        const auto point = std::find_if(state.points.begin(), state.points.end(), [&](const auto& p) {
            return p.summary.completed_epoch == replay_.epoch;
        });
        if (point == state.points.end()) ImGui::TextWrapped("No optimizer state at this epoch. Choose a retained point above.");
        else if (!replay_.playing) select(static_cast<int>(point-state.points.begin()));
        return;
    }
    const auto& point = state.points[state.selected];
    if (!state.verified) return;
    const auto& data = state.verified->archive;
    if (!state.verified->error.empty() || data.model.empty()) {
        ImGui::TextWrapped("Checkpoint blocked. %s", state.verified->error.c_str());
        return;
    }
    ImGui::TextWrapped("%s  |  Step %d  |  Learning rate %.7g  |  %zu payloads verified", data.optimizer.c_str(),
                       data.step, data.rate, state.verified->manifest.payloads.size());
    if (ImGui::TreeNode("Checkpoint details")) {
        ImGui::TextWrapped("Batch size %d  |  %s  |  %s", point.summary.plan.batch_size,
            point.summary.plan.execution_device.c_str(), point.summary.not_exact.empty() ? "No recorded replay limitations" : point.summary.not_exact.c_str());
        for (const auto& [k,v] : data.settings) ImGui::TextWrapped("%s  %.9g", k.c_str(), v);
        for (const auto& p : state.verified->manifest.payloads)
            ImGui::TextWrapped("%s  %llu bytes", p.relative_path.c_str(), static_cast<unsigned long long>(p.byte_size));
        ImGui::TreePop();
    }
    if (!data.model.count(state.parameter)) state.parameter = data.model.begin()->first;
    const auto title = [&](const std::string& key) {
        const auto* node = Recording().Find(Owner(key, record));
        return node ? node->name+" #"+std::to_string(node->id)+"  |  "+key : key;
    };
    ImGui::SetNextItemWidth(std::min(350.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##parameter", title(state.parameter).c_str())) {
        for (const auto& kv : data.model)
            if (ImGui::Selectable(title(kv.first).c_str(), state.parameter == kv.first)) state.parameter = kv.first;
        ImGui::EndCombo();
    }
    const auto owner = Owner(state.parameter,record);
    SameLineIfFits(190.f);
    if (ui::GhostButton("Inspect recorded node", owner >= 0 && Recording().Find(owner), "No verified module for this parameter")) {
        if (layer_capture_) {
            replay_.missing = true;
            for (size_t i = 0; i < layer_capture_->Layers().size(); ++i) {
                if (layer_capture_->Layers()[i].node_id == owner) { PickLayer(i); break; }
            }
        }
        recorded_node_ = owner;
        center_recording_ = true;
        SelectSection(StudioDebuggerSection::Overview);
        section_view_[0] = 1;
    }
    const auto& tensor = data.model.at(state.parameter);
    auto& offset = state.offsets[{state.parameter,tensor.shape}];
    if (offset >= tensor.values.size()) offset = 0;
    std::string dims;
    for (size_t d : tensor.shape) dims += (dims.empty() ? "" : " x ") + std::to_string(d);
    ImGui::TextWrapped("%s  |  First %zu float values", dims.c_str(), tensor.values.size());
    for (size_t i=0; i<tensor.values.size(); ++i) {
        const auto name = "Offset " + std::to_string(i);
        if (i) SameLineIfFits(ui::ButtonWidth(name.c_str(),ui::ButtonSize::Small));
        if (ui::GhostButton(name.c_str(),true,nullptr,i==offset)) offset = i;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%.9g",tensor.values[i]);
    }
    if (!tensor.values.empty()) ImGui::TextWrapped("Parameter  %.9g", tensor.values[offset]);
    const auto show = [&](const char* role,const char* label) {
        const auto it = data.state.find(std::string(role) + "/" + state.parameter);
        if (it != data.state.end() && it->second.shape == tensor.shape && offset < it->second.values.size())
            ImGui::TextWrapped("%s  %.9g",label,it->second.values[offset]);
        else ImGui::TextDisabled("%s unavailable",label);
    };
    show("first_moment","First moment (m)");
    show("second_moment","Second moment (v)");
    const auto step = data.state.find("parameter_step/"+state.parameter);
    if (step != data.state.end() && step->second.step) ImGui::TextDisabled("Parameter step %d", *step->second.step);
    if (ui::SecondaryButton("Check replay")) {
        state.previous = -1;
        for (int i = 0; i < static_cast<int>(state.points.size()); ++i) {
            const auto& p = state.points[i];
            if (p.summary.kind == CheckpointKind::Resume && p.summary.can_resume && p.summary.not_exact.empty() &&
                p.step < point.step && p.summary.completed_epoch < point.summary.completed_epoch &&
                (state.previous < 0 || state.points[state.previous].step < p.step)) state.previous = i;
        }
        if (state.previous < 0) state.result = "Unavailable. No earlier compatible Resume checkpoint survives.";
        else if (!TrainingManager::Instance().CanReplay(record.run_id)) {
            state.previous = -1;
            state.result = "Read only. The original training recipe is unavailable or another run is active.";
        } else state.result = "Replay from a private copy of step " + std::to_string(state.points[state.previous].step) +
                              ". Compare the saved target without publishing a model.";
        state.reveal = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Check for an earlier, exact continuation point. Best alone cannot resume a run.");
    if (state.previous >= 0) {
        SameLineIfFits(170.f);
        const bool same = current_graph && MatchStudioGraph(Recording(),current_graph(),owner).allowed;
        if (ui::PrimaryButton("Verify replay", same, "Return to the original project, revision and parameter owner")) {
            const auto from = state.points[state.previous].path;
            auto message = std::make_shared<std::string>();
            state.busy = true;
            state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: verify optimizer replay",
                [message,from,target=point.path,id=record.run_id](LambdaTask& task) {
                    *message = TrainingManager::Instance().VerifyReplay(id, from, target, [&] {return task.IsCancelRequested();});
                }, nullptr, [keep=optimizer_,message](bool ok, const std::string& why) {
                    keep->busy = false;
                    keep->previous = -1;
                    keep->result = ok ? *message : why.empty() ? "Cancelled" : why;
                    keep->reveal = true;
                });
        }
    }
    if (!state.result.empty()) {
        ImGui::TextWrapped("%s", state.result.c_str());
        if (state.reveal) { ImGui::SetScrollHereY(.8f); state.reveal = false; }
    }
}
} // namespace cyxwiz
