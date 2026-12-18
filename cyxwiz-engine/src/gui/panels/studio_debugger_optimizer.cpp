#include "studio_debugger_panel.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"
#include "../ui_buttons.h"
#include "studio_tensor_page.h"
#include <climits>
#include "../../core/checkpoint_payload_io.h"
#include "../../core/layer_capture_store.h"
#include "../../core/project_manager.h"
#include "../../core/training_manager.h"
#include "../../core/studio_restart.h"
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
    std::string parameter;
    int start = -1;
    bool loading = false;
    std::shared_ptr<CheckpointPreview> page, earlier;
    std::string page_error, graph;
    bool has_digest = false;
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
    result.graph = view->Identity().graph_json;
    result.has_digest = view->Identity().dataset_manifest_json.find("\"replay_sha256\"") != std::string::npos;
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
    std::map<std::pair<std::string,std::vector<size_t>>, int> offsets;
    int selected = -1, previous = -1;
    bool checking = false, checked = false;
    std::shared_ptr<StudioRestart> restart;
    std::shared_ptr<ReplayDifference> difference;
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
        state.restart.reset();
        state.difference.reset();
        state.checked = false;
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
        ImGui::TextWrapped("%s",state.checking ? "Checking saved state and local inputs..." :
                           "Replaying a private copy of the earlier state...");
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
    if (tensor.values.empty() || tensor.elements > INT_MAX) {
        ImGui::TextWrapped("Only float32 parameters of supported size are inspectable.");
        return;
    }
    std::string dims;
    for (size_t d : tensor.shape) dims += (dims.empty() ? "" : " x ") + std::to_string(d);
    ImGui::TextWrapped("%s  |  %zu values  |  Row-major", dims.c_str(), tensor.elements);
    studio_page::Navigate(offset, int(tensor.elements));
    const int begin = offset / 64 * 64;
    auto loaded = state.verified;
    if (!loaded->loading && (loaded->parameter != state.parameter || loaded->start != begin)) {
        loaded->parameter = state.parameter;
        loaded->start = begin;
        loaded->loading = true;
        loaded->page.reset();
        loaded->earlier.reset();
        auto page = std::make_shared<CheckpointPreview>();
        auto earlier = std::make_shared<CheckpointPreview>();
        auto error = std::make_shared<std::string>();
        RetainedPoint prior;
        for (const auto& candidate : state.points)
            if (candidate.summary.kind == CheckpointKind::Resume && candidate.step < point.step &&
                candidate.step > prior.step) prior = candidate;
        AsyncTaskManager::Instance().RunAsync("Studio Debugger: read verified tensor page",
            [loaded,page,earlier,error,point,prior,begin,key=state.parameter](LambdaTask&) {
                if (!ReadCheckpointPreview(point.path, loaded->manifest, *page, *error, key, begin)) return;
                if (prior.path.empty()) return;
                std::string why;
                const auto manifest = LoadCheckpointManifestV2(prior.path,why);
                if (manifest && manifest->run_id == loaded->manifest.run_id && manifest->optimizer_step == prior.step)
                    ReadCheckpointPreview(prior.path,*manifest,*earlier,why,key,begin);
            }, nullptr, [loaded,page,earlier,error](bool ok, const std::string& why) {
                loaded->loading = false;
                loaded->page_error = ok ? *error : why.empty() ? "Page cancelled" : why;
                if (ok && error->empty()) { loaded->page = page; loaded->earlier = earlier; }
            });
    }
    if (loaded->loading || loaded->parameter != state.parameter || loaded->start != begin)
        ImGui::TextDisabled("Verifying tensor page...");
    else if (!loaded->page) ImGui::TextWrapped("%s",loaded->page_error.c_str());
    else {
        const auto& slice = loaded->page->model.at(state.parameter);
        studio_page::Grid(slice.values.data(), int(slice.values.size()), begin, offset, tensor.shape);
        const auto show = [&](const std::string& role, const char* label) {
            const auto key = role + state.parameter;
            const auto value = [&](const CheckpointPreview& view) -> std::optional<float> {
                const auto& entries = role.empty() ? view.model : view.state;
                const auto it = entries.find(key);
                if (it == entries.end() || it->second.shape != tensor.shape || it->second.start != size_t(begin) ||
                    size_t(offset-begin) >= it->second.values.size()) return {};
                return it->second.values[offset-begin];
            };
            const auto now = value(*loaded->page), old = value(*loaded->earlier);
            if (!now) ImGui::TextDisabled("%s unavailable",label);
            else if (old) ImGui::TextWrapped("%s  %.9g  |  Step %d  %.9g  |  Change %+.9g",
                                             label,*now,loaded->earlier->step,*old,double(*now)-*old);
            else ImGui::TextWrapped("%s  %.9g",label,*now);
        };
        show("", "Parameter");
        show("first_moment/","First moment (m)");
        show("second_moment/","Second moment (v)");
    }
    const auto step = data.state.find("parameter_step/"+state.parameter);
    if (step != data.state.end() && step->second.step) ImGui::TextDisabled("Parameter step %d", *step->second.step);
    auto& manager = TrainingManager::Instance();
    const bool cold = !manager.CanReplay(record.run_id);
    if (cold)
        ImGui::TextWrapped("%s",loaded->has_digest ? "Saved run  |  Verify local inputs before replay" :
                           "Read only  |  No saved input digest for restart replay");
    if (cold && loaded->has_digest && load_replay_data && current_graph) {
        const auto match = MatchStudioGraph(Recording(),current_graph(),owner);
        if (ui::SecondaryButton("Load local data", !manager.IsTrainingActive() && match.route_checked &&
                                match.changed.empty(), "Open the original project and connected graph first")) {
            state.previous = -1;
            state.checked = false;
            state.restart.reset();
            state.result = load_replay_data();
            state.reveal = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Apply the open graph's Data Input settings. No training starts.");
        SameLineIfFits(170.f);
    }
    if (ui::SecondaryButton(cold ? "Check local inputs" : "Check replay", !manager.IsTrainingActive(),
                            "Wait for training or verification to finish")) {
        state.restart.reset();
        state.difference.reset();
        state.checked = false;
        state.previous = -1;
        for (int i = 0; i < static_cast<int>(state.points.size()); ++i) {
            const auto& p = state.points[i];
            if (p.summary.kind == CheckpointKind::Resume && p.summary.can_resume && p.summary.not_exact.empty() &&
                p.step < point.step && p.summary.completed_epoch < point.summary.completed_epoch &&
                (state.previous < 0 || state.points[state.previous].step < p.step)) state.previous = i;
        }
        if (state.previous < 0) state.result = "Unavailable. No earlier compatible Resume checkpoint survives.";
        else if (!current_graph || !MatchStudioGraph(Recording(),current_graph(),owner).allowed) {
            state.previous = -1;
            state.result = "Read only. Return to the original project, revision and parameter owner.";
        } else if (cold && (!restart_recipe || !loaded->has_digest || loaded->graph.empty())) {
            state.previous = -1;
            state.result = "Read only. The original graph or data digest was not recorded.";
        } else if (cold) {
            const auto input = restart_recipe(loaded->graph,false);
            const auto from = state.points[state.previous].path;
            auto message = std::make_shared<std::string>();
            state.checking = state.busy = true;
            state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: check retained inputs",
                [message,input,from,target=point.path,id=point.summary.run_id](LambdaTask& task) {
                    if (!task.IsCancelRequested()) *message = CheckStudioRestart(id,from,target,*input);
                    if (task.IsCancelRequested()) *message = "Cancelled";
                }, nullptr, [keep=optimizer_,message](bool ok,const std::string& why) {
                    keep->checking = keep->busy = false;
                    keep->checked = ok && message->empty();
                    if (!keep->checked) keep->previous = -1;
                    keep->result = !ok ? (why.empty() ? "Cancelled" : why) : !message->empty() ?
                        "Read only. " + *message : "Local inputs, partition, seeds, device and retained checkpoints match.";
                    keep->reveal = true;
                });
        } else state.result = "Replay from a private copy of step " + std::to_string(state.points[state.previous].step) +
                              ". Compare the saved target without publishing a model.";
        state.reveal = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Check for an earlier exact Resume point and verify the local data before reconstruction");
    if (!state.busy && state.previous >= 0) {
        SameLineIfFits(170.f);
        const bool same = current_graph && MatchStudioGraph(Recording(),current_graph(),owner).allowed && !manager.IsTrainingActive();
        if (cold && state.checked && !state.restart && restart_recipe) {
            if (ui::PrimaryButton("Rebuild recipe",same,"Return to the matching project and graph")) {
                auto rebuilt = restart_recipe(loaded->graph,true);
                if (!rebuilt->error.empty() || !rebuilt->recipe) state.result = "Cannot rebuild. " + rebuilt->error;
                else {
                    state.restart = rebuilt;
                    state.result = "Saved graph compiled. Verification rechecks inputs and uses a private copy.";
                }
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Compile the saved graph against the loaded data without starting training");
        } else if ((!cold || state.restart) && ui::PrimaryButton("Verify replay", same,
                   "Return to the original project, revision and parameter owner")) {
            const auto from = state.points[state.previous].path;
            auto message = std::make_shared<std::string>();
            auto diff = std::make_shared<ReplayDifference>();
            state.busy = true;
            state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: verify optimizer replay",
                [message,from,target=point.path,id=point.summary.run_id,input=state.restart,diff](LambdaTask& task) {
                    *message = TrainingManager::Instance().VerifyReplay(id, from, target,
                        [&] {return task.IsCancelRequested();},input.get(),diff.get());
                }, nullptr, [keep=optimizer_,message,diff](bool ok, const std::string& why) {
                    keep->busy = false;
                    keep->previous = -1;
                    keep->restart.reset();
                    keep->result = ok ? *message : why.empty() ? "Cancelled" : why;
                    if (ok && !diff->parameter.empty() && message->find("Replay diverged") == 0) keep->difference = diff;
                    keep->reveal = true;
                });
        }
        if (state.previous >= 0) ImGui::TextWrapped("Private copy  |  Step %d to %d", state.points[state.previous].step, point.step);
    }
    if (state.difference) {
        const auto& d = *state.difference;
        ImGui::TextWrapped("Step %d  |  %s  |  %s  %s",d.step,title(d.parameter).c_str(),d.role.c_str(),
                           studio_page::Coordinates(d.shape,d.offset).c_str());
        ImGui::TextWrapped("Retained %.9g  |  Replay %.9g  |  Difference %+.9g",
                           d.expected,d.actual,double(d.actual)-d.expected);
        if (data.model.count(d.parameter) && data.model.at(d.parameter).shape == d.shape && d.offset < INT_MAX &&
            ui::SecondaryButton("Inspect difference")) {
            state.parameter = d.parameter;
            state.offsets[{d.parameter,d.shape}] = int(d.offset);
        }
    }
    if (!state.result.empty()) {
        ImGui::TextWrapped("%s", state.result.c_str());
        if (state.reveal) { ImGui::SetScrollHereY(.8f); state.reveal = false; }
    }
}
} // namespace cyxwiz
