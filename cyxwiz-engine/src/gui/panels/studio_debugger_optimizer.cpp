#include "studio_debugger_panel.h"
#include "studio_debugger_update.h"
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
#include "../../core/execution_device_preferences.h"
#include <algorithm>
#include "../../core/studio_optimizer_presentation.h"
#include <cstdio>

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
    std::string page_error, graph, image_manifest;
    bool has_digest = false;
    std::string reader;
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
    const auto& manifest_text = view->Identity().dataset_manifest_json;
    if (manifest_text.find("image-v1") != std::string::npos) {
        result.reader = "Images · Files, order and class labels";
        result.image_manifest = manifest_text;
    }
    else if (manifest_text.find("audio-v1") != std::string::npos) result.reader = "Audio · Clip manifest, groups and decode settings";
    else if (manifest_text.find("sparse-v1") != std::string::npos) result.reader = "Sparse · CSR values, vocabulary, labels and split";
    else if (manifest_text.find("sequence-v1") != std::string::npos)
        result.reader = manifest_text.find("replay_groups") == std::string::npos
            ? "Sequence · Windows, masks and vocabulary" : "Sequence · Windows, masks and Parquet layout";
    result.has_digest = manifest_text.find("\"replay_sha256\"") != std::string::npos;
    if (ReadCheckpointPreview(point.path, *manifest, result.archive, error)) result.manifest = *manifest;
}

int Owner(const std::string& name, const TrainingRunRecord& record) {
    const auto p = studio_optimizer::ParseParameter(name);
    return p && p->module < record.module_nodes.size() ? record.module_nodes[p->module] : -1;
}

void OptimizerFact(const char* label, const std::string& value) {
    ImGui::TextColored(DebuggerMuted(), "%s", label);
    ImGui::TextWrapped("%s", value.c_str());
}

std::string Scalar(double v, bool exact = false, bool delta = false) {
    char text[48];
    std::snprintf(text, sizeof(text), exact ? (delta ? "%+.17g" : "%.17g") : (delta ? "%+.7g" : "%.7g"), v);
    return text;
}

void OptimizerSummary(const CheckpointPreview& data, int epoch, size_t files) {
    const int cols = std::clamp(int(ImGui::GetContentRegionAvail().x / (ImGui::GetFontSize()*9.f)), 1, 4);
    if (!ImGui::BeginTable("##optimizerSummary", cols, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_RowBg)) return;
    ImGui::TableNextColumn();
    OptimizerFact("Optimizer", data.optimizer);
    ImGui::TableNextColumn();
    OptimizerFact("Epoch", std::to_string(epoch));
    ImGui::TableNextColumn();
    OptimizerFact("Step", std::to_string(data.step));
    ImGui::TableNextColumn();
    OptimizerFact("Learning rate", Scalar(data.rate));
    ImGui::EndTable();
    ImGui::TextColored(DebuggerSuccess(), "%zu files verified", files);
}
} // namespace

struct StudioOptimizerView {
    bool loading = true, reading = false, busy = false, reveal = false;
    std::string error, parameter, result, sample_scope;
    std::vector<RetainedPoint> points;
    std::shared_ptr<VerifiedPoint> verified;
    std::map<std::pair<std::string,std::vector<size_t>>, int> offsets;
    int selected = -1, previous = -1;
    int quantity = 0;
    bool precision = false;
    std::shared_ptr<studio_update::View> update;
    std::string navigation;
    bool checking = false, checked = false, rebuilding = false, discard = false, cancelling = false;
    int owner_id = -1;
    std::optional<PendingExecutionDeviceSelection> device;
    std::shared_ptr<StudioRestart> restart;
    std::shared_ptr<ReplayDifference> difference;
    uint64_t task = 0;
};

void StudioDebuggerPanel::RenderOptimizer(const std::string& sample_scope) {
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
    const auto device = GetSavedExecutionDeviceSelection();
    const bool changed_device = !SameExecutionDeviceSelection(device, state.device);
    // A different draw or head must never inherit the result of a previous check.
    const bool changed = changed_device || state.sample_scope != sample_scope;
    if ((state.busy || state.cancelling) && !state.discard && (changed ||
        state.points[state.selected].summary.completed_epoch != replay_.epoch ||
        !current_graph || !MatchStudioGraph(Recording(), current_graph(), state.owner_id).allowed)) {
        state.discard = true;
        if (!state.cancelling) AsyncTaskManager::Instance().Cancel(state.task);
    }
    // Report a manual cancellation only for the same selection. Discard any
    // result that raced the request, including a partially rebuilt recipe.
    if (!state.busy && (changed || state.discard || state.cancelling)) {
        const bool cancelled = state.cancelling && !state.discard;
        state.cancelling = false;
        state.device = device;
        state.discard = false;
        state.sample_scope = sample_scope;
        state.previous = -1;
        state.result = cancelled ? "Verification cancelled. Saved checkpoints are unchanged." : "";
        state.restart.reset();
        state.difference.reset();
        state.checked = false;
        state.reveal = cancelled;
    }
    if (!state.busy && !state.reading) {
        studio_update::Selection selection;
        auto* point = state.verified.get();
        if (point && point->archive.model.count(state.parameter)) {
            const auto& shape = point->archive.model.find(state.parameter)->second.shape;
            selection = {state.parameter, shape, state.offsets[{state.parameter, shape}]};
        }
        const bool open = studio_update::Draw(state.update, record, Recording(), replay_.epoch,
                                               selection, state.precision);
        if (point && point->archive.model.count(selection.name) &&
            point->archive.model.find(selection.name)->second.shape == selection.shape) {
            state.parameter = selection.name;
            state.offsets[{selection.name, selection.shape}] = selection.offset;
        }
        if (open) {
            replay_.playing = false;
            return;
        }
    }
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
        state.navigation.clear();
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
        if (state.discard || state.cancelling) {
            ImGui::TextWrapped("%s", state.discard ? "Selection changed. Cancelling the old check..." :
                                                     "Cancelling verification...");
            return;
        }
        ImGui::TextWrapped("%s", state.rebuilding ? "Rebuilding the saved reader..." :
                                 state.checking ? "Checking local inputs and saved state..." :
                                                  "Replaying a private copy...");
        if (ui::DangerButton("Cancel verification"))
            state.cancelling = AsyncTaskManager::Instance().Cancel(state.task);
        // The optimizer table collapses while the worker runs. Reveal the
        // action once, then allow scrolling to the curve or recorded tensors.
        if (state.reveal) { ImGui::SetScrollHereY(.6f); state.reveal = false; }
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
    OptimizerSummary(data, point.summary.completed_epoch, state.verified->manifest.payloads.size());
    if (ImGui::TreeNode("Checkpoint details")) {
        OptimizerFact("Batch size", std::to_string(point.summary.plan.batch_size));
        OptimizerFact("Device", point.summary.plan.execution_device);
        OptimizerFact("Replay", point.summary.not_exact.empty() ? "No recorded replay limitations" : point.summary.not_exact);
        for (const auto& [k,v] : data.settings) ImGui::TextWrapped("%s  %.9g", k.c_str(), v);
        for (const auto& p : state.verified->manifest.payloads)
            ImGui::TextWrapped("%s  %llu bytes", p.relative_path.c_str(), static_cast<unsigned long long>(p.byte_size));
        ImGui::TreePop();
    }
    if (!data.model.count(state.parameter)) state.parameter = data.model.begin()->first;
    const auto title = [&](const std::string& key) {
        const auto* node = Recording().Find(Owner(key, record));
        return node ? node->name+" #"+std::to_string(node->id)+"    "+key : key;
    };
    ImGui::SetNextItemWidth(std::min(350.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##parameter", title(state.parameter).c_str())) {
        for (const auto& kv : data.model)
            if (ImGui::Selectable(title(kv.first).c_str(), state.parameter == kv.first)) {
                state.parameter = kv.first;
                state.navigation.clear();
            }
        ImGui::EndCombo();
    }
    const auto owner = Owner(state.parameter,record);
    const auto& tensor = data.model.at(state.parameter);
    auto& offset = state.offsets[{state.parameter,tensor.shape}];
    SameLineIfFits(ui::ButtonWidth("Inspect recorded node", ui::ButtonSize::Small));
    if (ui::GhostButton("Inspect recorded node", owner >= 0 && Recording().Find(owner) && !layer_capture_loading_,
                        "Wait for the snapshot or select a parameter with a verified owner")) {
        const auto target = studio_optimizer::ParseParameter(state.parameter);
        state.navigation = "No matching parameter in this epoch's layer capture. The checkpoint remains available here.";
        if (target && layer_capture_ && layer_capture_run_id_ == shown_training_run_ &&
            layer_capture_label_ == EpochCaptureLabel(point.summary.completed_epoch) &&
            offset >= 0 && size_t(offset) < tensor.elements && tensor.elements <= INT_MAX) {
            const auto& layers = layer_capture_->Layers();
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto& layer = layers[i];
                const auto* captured = layer.Find(CapturedTensorRole::Parameter, target->name);
                if (!captured || !target->Matches(layer.module_index, layer.node_id, owner, captured->name,
                                                  captured->tensor.Shape(), tensor.shape)) continue;
                PickLayer(i);
                replay_.preference = target->ReplayKey();
                replay_.tensor = static_cast<int>(captured - layer.tensors.data());
                replay_.offset = offset;
                replay_.offsets[{replay_.preference, tensor.shape}] = offset;
                replay_.cached_tensor = -1;
                state.navigation.clear();
                SelectSection(StudioDebuggerSection::Model);
                section_view_[static_cast<int>(active_section_)] = studio_optimizer::kRecordedTensorView;
                return;
            }
        }
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Follow this parameter and offset to the same recorded layer in Model");
    if (!state.navigation.empty()) ImGui::TextWrapped("%s", state.navigation.c_str());
    if (tensor.values.empty() || tensor.elements > INT_MAX) {
        ImGui::TextWrapped("Only float32 parameters of supported size are inspectable.");
        return;
    }
    std::string dims;
    for (size_t d : tensor.shape) dims += (dims.empty() ? "" : " x ") + std::to_string(d);
    ImGui::TextWrapped("%s    %zu values    Row-major", dims.c_str(), tensor.elements);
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
        const char* labels[] = {"Parameter", "First moment", "Second moment"};
        const char* tips[] = {"Saved weight or bias", "Average of recent gradients", "Average of squared gradients"};
        const auto slice = [&](const CheckpointPreview& view, int index) -> const CheckpointSlice* {
            const std::string prefix = index == 1 ? "first_moment/" : index == 2 ? "second_moment/" : "";
            const auto& entries = index ? view.state : view.model;
            const auto it = entries.find(prefix + state.parameter);
            if (it == entries.end() || it->second.shape != tensor.shape || it->second.start != size_t(begin) ||
                size_t(offset-begin) >= it->second.values.size()) return nullptr;
            return &it->second;
        };
        if (!slice(*loaded->page, state.quantity)) state.quantity = 0;
        for (int q = 0; q < 3; ++q) {
            if (q) SameLineIfFits(ui::ButtonWidth(labels[q], ui::ButtonSize::Small));
            if (ui::GhostButton(labels[q], slice(*loaded->page, q) != nullptr, "Not saved for this parameter",
                                state.quantity == q)) state.quantity = q;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s. Select to view this map.", tips[q]);
        }
        if (const auto* active = slice(*loaded->page, state.quantity))
            studio_page::Grid(active->values.data(), int(active->values.size()), begin, offset, tensor.shape);
        const bool prior = slice(*loaded->earlier, 0) != nullptr;
        if (!prior) ImGui::TextWrapped("No earlier matching parameter is available.");
        ImGui::Checkbox("Full precision", &state.precision);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the stored floating-point values and their difference with 17 significant digits");
        const std::string headers[] = {"Quantity", prior ? "Step " + std::to_string(loaded->earlier->step) : "Earlier",
                                      "Step " + std::to_string(data.step), "Change"};
        // Measure the formatted values, including signs and exponents. An
        // equal split in a narrow dock can leave just "-0." on its own line.
        std::string cells[3][4];
        float label_width = 0.f, value_width = 0.f;
        for (const auto& header : headers)
            label_width = std::max(label_width, ImGui::CalcTextSize(header.c_str()).x);
        const auto index = static_cast<size_t>(offset - begin);
        for (int q = 0; q < 3; ++q) {
            const auto* now = slice(*loaded->page, q);
            const auto* old = slice(*loaded->earlier, q);
            cells[q][0] = labels[q];
            cells[q][1] = old ? Scalar(old->values[index], state.precision) : "Unavailable";
            cells[q][2] = now ? Scalar(now->values[index], state.precision) : "Unavailable";
            cells[q][3] = old && now ? Scalar(double(now->values[index]) - old->values[index], state.precision, true)
                                     : "Unavailable";
            for (const auto& cell : cells[q])
                value_width = std::max(value_width, ImGui::CalcTextSize(cell.c_str()).x);
        }
        const float available = ImGui::GetContentRegionAvail().x;
        const float padding = 2.f * ImGui::GetStyle().CellPadding.x + 2.f;
        const bool wide = available >= 4.f * (std::max(value_width, label_width) + padding);
        const bool stacked = available < label_width + value_width + 2.f * padding;
        if (ImGui::BeginTable("##optimizerValues", wide ? 4 : stacked ? 1 : 2,
                              ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_RowBg | ImGuiTableFlags_NoSavedSettings)) {
            if (wide) {
                for (const auto& h : headers) ImGui::TableSetupColumn(h.c_str());
                ImGui::TableHeadersRow();
            } else if (!stacked) {
                ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthFixed, label_width + 1.f);
                ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
            }
            for (int q = 0; q < 3; ++q) {
                for (int c = 0; c < 4; ++c) {
                    ImGui::TableNextColumn();
                    if (!wide) {
                        ImGui::TextColored(DebuggerMuted(), "%s", headers[c].c_str());
                        if (!stacked) ImGui::TableNextColumn();
                    }
                    if (!c && state.quantity == q) ImGui::PushStyleColor(ImGuiCol_Text, DebuggerAccentText());
                    ImGui::TextWrapped("%s", cells[q][c].c_str());
                    if (!c && state.quantity == q) ImGui::PopStyleColor();
                }
            }
            ImGui::EndTable();
        }
        ImGui::TextWrapped("Change is the selected step minus the earlier step.");
    }
    const auto step = data.state.find("parameter_step/"+state.parameter);
    if (step != data.state.end() && step->second.step) ImGui::TextDisabled("Parameter step %d", *step->second.step);
    auto& manager = TrainingManager::Instance();
    const bool cold = !manager.CanReplay(record.run_id);
    const bool completed = state.result.starts_with("Replay matched") || state.result.starts_with("Replay diverged");
    if (((!state.result.empty() || state.previous >= 0) && state.owner_id != owner) ||
        (completed && (!current_graph || !MatchStudioGraph(Recording(), current_graph(), owner).allowed))) {
        state.result.clear();
        state.previous = -1;
        state.checked = false;
        state.restart.reset();
        state.difference.reset();
    }
    state.owner_id = owner;
    ImGui::Separator();
    ImGui::TextColored(DebuggerBright(), "Replay verification");
    if (!loaded->reader.empty()) ImGui::TextWrapped("%s", loaded->reader.c_str());
    if (cold && loaded->has_digest) {
        const bool verified = state.result.starts_with("Replay matched");
        const bool different = state.result.starts_with("Replay diverged");
        const bool rebuilt = verified || different || bool(state.restart);
        const bool checked = rebuilt || state.checked;
        const int columns = std::clamp(int(ImGui::GetContentRegionAvail().x / (ImGui::GetFontSize()*8.f)), 1, 3);
        if (ImGui::BeginTable("##restartSteps", columns, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextColumn();
            OptimizerFact("Local inputs", checked ? "Matched" : "Pending");
            ImGui::TableNextColumn();
            OptimizerFact("Saved recipe", rebuilt ? "Rebuilt" : "Pending");
            ImGui::TableNextColumn();
            OptimizerFact("Checkpoint", verified ? "Matched" : different ? "Different" : "Pending");
            ImGui::EndTable();
        }
    }
    if (cold && state.result.empty())
        ImGui::TextWrapped("%s",loaded->has_digest ? "Verify local inputs before replaying this saved run." :
                           "Read only. This run has no saved input digest.");
    if (cold && loaded->has_digest && load_replay_data && current_graph) {
        const auto match = MatchStudioGraph(Recording(),current_graph(),owner);
        if (ui::SecondaryButton("Load local data", !manager.IsTrainingActive() && match.route_checked &&
                                match.changed.empty(), "Open the original project and connected graph first")) {
            state.previous = -1;
            state.checked = false;
            state.restart.reset();
            state.difference.reset();
            const auto loading = load_replay_data();
            state.result = loading.empty() ? "No pending Data Input. Check local inputs." :
                           "Loading " + loading + ". Check local inputs when ready.";
            state.reveal = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Apply the open graph's Data Input settings. No training starts.");
        SameLineIfFits(170.f);
    }
    const auto restart = [&](bool rebuild) {
        auto input = restart_recipe(loaded->graph, rebuild);
        input->image_manifest = loaded->image_manifest;
        return input;
    };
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
            const auto input = restart(false);
            const auto from = state.points[state.previous].path;
            auto message = std::make_shared<std::string>();
            state.checking = state.busy = true;
            state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: check retained inputs",
                [message,input,from,target=point.path,id=point.summary.run_id](LambdaTask& task) {
                    if (!task.IsCancelRequested()) input->Prepare();
                    if (!task.IsCancelRequested()) *message = CheckStudioRestart(id,from,target,*input, [&task] { return task.IsCancelRequested(); });
                    if (task.IsCancelRequested()) *message = "Cancelled";
                }, nullptr, [keep=optimizer_,message](bool ok,const std::string& why) {
                    keep->checking = keep->busy = false;
                    keep->checked = ok && message->empty();
                    if (!keep->checked) keep->previous = -1;
                    keep->result = !ok ? (why.empty() ? "Cancelled" : why) : !message->empty() ?
                        "Read only. " + *message : "Local inputs, seeds, device and checkpoints match. Rebuild the saved recipe to enable verification.";
                    keep->reveal = true;
                });
        } else state.result = "Replay from a private copy of step " + std::to_string(state.points[state.previous].step) +
                              ". Compare the saved target without publishing a model.";
        state.reveal = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Check for an earlier exact Resume point and verify the local data before reconstruction");
    if (!state.busy && state.previous >= 0) {
        SameLineIfFits(170.f);
        const bool matched = current_graph && MatchStudioGraph(Recording(),current_graph(),owner).allowed;
        const bool same = matched && !manager.IsTrainingActive();
        if (!matched) {
            state.previous=-1;
            state.checked=false;
            state.restart.reset();
            state.difference.reset();
            state.result.clear();
            ImGui::TextWrapped("The open graph changed. Return to the saved graph and check again.");
            return;
        }
        if (cold && state.checked && !state.restart && restart_recipe) {
            if (ui::PrimaryButton("Rebuild recipe",same,"Return to the matching project and graph")) {
                auto rebuilt = restart(true);
                const auto from = state.points[state.previous].path;
                state.busy = state.rebuilding = true;
                state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: rebuild saved recipe",
                    [rebuilt,from,target=point.path,id=point.summary.run_id](LambdaTask& task) {
                        if (!task.IsCancelRequested()) rebuilt->Prepare();
                        if (!task.IsCancelRequested())
                            rebuilt->error = CheckStudioRestart(id,from,target,*rebuilt,[&] { return task.IsCancelRequested(); });
                        if (task.IsCancelRequested()) rebuilt->error = "Cancelled";
                    }, nullptr, [keep=optimizer_,rebuilt](bool ok, const std::string& why) {
                        keep->busy = keep->rebuilding = false;
                        if (ok && rebuilt->error.empty()) {
                            keep->restart = rebuilt;
                            keep->result = "Saved recipe rebuilt. Verify compares a private copy with the retained step.";
                        } else {
                            keep->previous = -1;
                            keep->checked = false;
                            keep->result = ok ? "Cannot rebuild. " + rebuilt->error : why.empty() ? "Cancelled" : why;
                        }
                        keep->reveal = true;
                    });
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Compile the saved graph against the loaded data without starting training");
        } else if ((!cold || state.restart) && ui::PrimaryButton("Verify replay", same,
                   "Return to the original project, revision and parameter owner")) {
            const auto from = state.points[state.previous].path;
            auto message = std::make_shared<std::string>();
            auto diff = std::make_shared<ReplayDifference>();
            // Reload the current bindings. A new Data Input or a changed cache
            // must not inherit the successful check on the previous handles.
            auto fresh = cold ? restart(true) : nullptr;
            state.restart.reset();
            state.busy = true;
            state.task = AsyncTaskManager::Instance().RunAsync("Studio Debugger: verify optimizer replay",
                [message,from,target=point.path,id=point.summary.run_id,input=fresh,diff](LambdaTask& task) {
                    if (input && !task.IsCancelRequested()) input->Prepare();
                    if (task.IsCancelRequested()) { *message = "Cancelled"; return; }
                    *message = TrainingManager::Instance().VerifyReplay(id, from, target,
                        [&] {return task.IsCancelRequested();},input.get(),diff.get());
                }, nullptr, [keep=optimizer_,message,diff](bool ok, const std::string& why) {
                    keep->busy = false;
                    keep->previous = -1;
                    keep->restart.reset();
                    keep->result = ok ? *message : why.empty() ? "Cancelled" : why;
                    keep->checked = ok && message->starts_with("Replay matched");
                    if (ok && !diff->parameter.empty() && message->find("Replay diverged") == 0) keep->difference = diff;
                    keep->reveal = true;
                });
        }
        if (state.previous >= 0) ImGui::TextWrapped("Private copy from step %d to %d", state.points[state.previous].step, point.step);
    }
    if (state.busy) {
        state.reveal = true;
        return;
    }
    if (state.difference) {
        const auto& d = *state.difference;
        ImGui::TextWrapped("Replay difference at step %d", d.step);
        OptimizerFact("Parameter", title(d.parameter));
        OptimizerFact("Quantity", d.role + "  " + studio_page::Coordinates(d.shape,d.offset));
        OptimizerFact("Retained", Scalar(d.expected, true));
        OptimizerFact("Replay", Scalar(d.actual, true));
        OptimizerFact("Replay minus retained", Scalar(double(d.actual)-d.expected, true, true));
        if (data.model.count(d.parameter) && data.model.at(d.parameter).shape == d.shape && d.offset < INT_MAX &&
            ui::SecondaryButton("Inspect difference")) {
            state.parameter = d.parameter;
            state.navigation.clear();
            state.quantity = d.role.find("first_moment") != std::string::npos ? 1 :
                             d.role.find("second_moment") != std::string::npos ? 2 : 0;
            state.offsets[{d.parameter,d.shape}] = int(d.offset);
        }
    }
    if (!state.result.empty()) {
        ImGui::TextWrapped("%s", state.result.c_str());
        if (!state.busy && ui::GhostButton("Reset check")) {
            state.previous = -1;
            state.result.clear();
            state.checked = false;
            state.restart.reset();
            state.difference.reset();
        }
        if (state.reveal) { ImGui::SetScrollHereY(.8f); state.reveal = false; }
    }
}
} // namespace cyxwiz
