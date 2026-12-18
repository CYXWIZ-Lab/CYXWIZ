#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "studio_debugger_colors.h"
#include "../../core/live_graph_compile.h"
#include "../../core/training_manager.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include <algorithm>
#include <cmath>

namespace cyxwiz {

std::shared_ptr<StudioLiveDebug> StudioDebuggerPanel::PrepareLiveDebug(const StudioRecording& graph) {
    LiveMarker next;
    if (marker_.node >= 0 && MatchStudioGraph(marker_.graph, graph, marker_.node).allowed)
        next = marker_;
    live_sequence_ = live_index_ = 0;
    live_offsets_.clear();
    live_ = std::make_shared<StudioLiveDebug>(std::move(next));
    return live_;
}

void StudioDebuggerPanel::RenderLiveStatus() {
    if (!live_) return;
    const auto view = live_->Read();
    if (!view.paused && !view.boundary) return;
    if (ui::LinkButton(view.paused ? "Paused at a forward call  |  Breakpoints" : "Paused between batches  |  Breakpoints")) {
        SelectSection(StudioDebuggerSection::Runtime);
        section_view_[static_cast<int>(active_section_)] = 7;
    }
    SameLineIfFits(114.f);
    if (ui::SecondaryButton("Continue##liveStrip")) {
        if (view.paused) live_->Release(false);
        else TrainingManager::Instance().ResumeTraining();
    }
}

void StudioDebuggerPanel::RenderBreakpoints() {
    auto& tm = TrainingManager::Instance();
    const bool running = tm.IsTrainingActive();
    const auto view = live_ ? live_->Read() : StudioLiveDebug::View{};
    ImGui::BeginChild("##liveBreakpoints");
    ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Live breakpoints");
    const auto* config = live_compile_ ? live_compile_->CleanConfig() : nullptr;
    if (!running) {
        if (config && current_graph && config->loss_type != gui::NodeType::PreferencePairLoss) {
            const auto graph = current_graph();
            const auto* n = graph.Find(marker_.node);
            const std::string title = n ? n->name + " #" + std::to_string(n->id) : "Choose a compiled layer";
            ImGui::SetNextItemWidth(std::min(330.f, ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo("##liveMarker", title.c_str())) {
                if (ImGui::Selectable("No breakpoint", marker_.node < 0)) marker_ = {};
                for (size_t i = 0; i < config->layers.size(); ++i) {
                    const auto& l = config->layers[i];
                    const auto* node = graph.Find(l.node_id);
                    if (!node) continue;
                    const auto name = std::to_string(i+1) + "   " + node->name + " #" + std::to_string(node->id);
                    if (ImGui::Selectable(name.c_str(), n && marker_.layer == i)) {
                        marker_.node = l.node_id;
                        marker_.layer = i;
                        marker_.graph = graph;
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stop after the first matching forward call in the next local training run");
            if (marker_.node >= 0) {
                const auto match = MatchStudioGraph(marker_.graph, graph, marker_.node);
                if (!match.allowed) ImGui::TextWrapped("Disarmed. %s. Reselect the layer.", match.reason.c_str());
                ImGui::TextDisabled("Break when");
                ImGui::SetNextItemWidth(std::min(260.f, ImGui::GetContentRegionAvail().x));
                ImGui::Combo("##liveCondition", &marker_.condition, "Call completes\0Maximum exceeds\0NaN or infinity\0");
                if (marker_.condition == 1) {
                    SameLineIfFits(110.f);
                    ui::NumberField("##liveThreshold", &marker_.threshold, {-1.e30, 1.e30, 0., "%.6g", 98.f, "Maximum output threshold"});
                }
            }
            ImGui::TextWrapped("Start Train in Studio. One marker per run. Observing a fused chain uses individual modules. Sparse and merged operations can lack a call.");
        } else ImGui::TextWrapped("Open a project with a clean compiled graph and an observable forward path.");
    } else if (live_) {
        ImGui::TextWrapped("%s  |  %s", view.run.c_str(), view.paused ? "Paused after forward" : view.boundary ?
                           "Worker paused between batches" : tm.IsPaused() ? "Pause requested" : live_->Armed() ? "Waiting for marker" : "Training");
        if (view.paused) {
            if (ui::PrimaryButton("Step next")) live_->Release(true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Run to the next observable call or finish this forward pass");
            SameLineIfFits(110.f);
            if (ui::SecondaryButton("Continue")) live_->Release(false);
        } else if (view.boundary) {
            if (ui::SecondaryButton("Capture now", view.can_capture && !view.capturing,
                "Needs scheduled layer capture, a seeded stateless sequential model and no pending accumulation"))
                live_->RequestSample();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Evaluate the scheduled sample with current weights, without a backward pass or update");
            SameLineIfFits(104.f);
            if (ui::SecondaryButton("Resume")) tm.ResumeTraining();
        } else if (ui::SecondaryButton("Pause between batches", !tm.IsPaused(), "Waiting for worker confirmation")) tm.PauseTraining();
        SameLineIfFits(98.f);
        if (ui::DangerButton("Stop")) tm.StopTraining();
    } else ImGui::TextWrapped("This training path has no attached debugger.");
    if (!view.message.empty() && !view.paused && (!view.boundary || view.message != "Continued")) ImGui::TextWrapped("%s", view.message.c_str());
    if (!view.calls.empty()) {
        if (live_sequence_ != view.sequence) {
            if (view.message.find("Evaluation") == 0 || view.calls.size() == 32) live_offsets_.clear();
            live_sequence_ = view.sequence;
            live_index_ = static_cast<int>(view.calls.size()) - 1;
        }
        const int stop = static_cast<int>(view.calls.size()) - 1;
        if (!running) ImGui::TextWrapped("Last captured run   %s", view.run.c_str());
        if (ui::SecondaryButton("Previous recorded", live_index_ > 0, "No earlier captured call")) --live_index_;
        SameLineIfFits(145.f);
        if (ui::SecondaryButton(view.paused ? "Return to stop" : "Latest capture", live_index_ != stop, "Already at the latest call")) live_index_ = stop;
        if (view.paused && live_index_ != stop) ImGui::TextWrapped("Reviewing history. Worker remains at node #%d.", view.calls.back()->node);
        for (int i = 0; i <= stop; ++i) {
            ImGui::PushID(i);
            const auto& c = *view.calls[i];
            auto title = c.name + " #" + std::to_string(c.node);
            if (i) SameLineIfFits(ui::ButtonWidth(title.c_str(), ui::ButtonSize::Small));
            if (ui::GhostButton(title.c_str(), true, nullptr, i == live_index_)) live_index_ = i;
            ImGui::PopID();
        }
        const auto& call = *view.calls[live_index_];
        ImGui::TextWrapped("Module %zu  |  Epoch %d  |  %s %d  |  Capture %d", call.module, call.epoch,
                           view.message.find("Evaluation") == 0 ? "Update" : "Batch", call.batch, view.sequence);
        ImGui::TextWrapped("First 512 row-major values at most. Click a cell to read the exact value.");
        const auto map = [&](const LiveValues& values, bool output) {
            ImGui::PushID(output ? "out" : "in");
            std::string shape;
            for (size_t d : values.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
            ImGui::TextWrapped("%s  %s", output ? "Output" : "First input", shape.c_str());
            int& offset = live_offsets_[{live_index_, output}];
            if (offset >= static_cast<int>(values.data.size())) offset = 0;
            const int cols = std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x / 14.f), 4, 24);
            const float cell = std::min(17.f, ImGui::GetContentRegionAvail().x / cols);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const int count = static_cast<int>(values.data.size());
            if (count) {
                const int rows = (count+cols-1)/cols;
                const bool clicked = ImGui::InvisibleButton("##preview", {cell*cols,cell*rows});
                const auto mouse = ImGui::GetMousePos();
                const int hover = static_cast<int>((mouse.y-p.y)/cell)*cols + static_cast<int>((mouse.x-p.x)/cell);
                if (ImGui::IsItemHovered() && hover >= 0 && hover < count) {
                    ImGui::SetTooltip("Offset %d  |  %.9g", hover, values.data[hover]);
                    if (clicked) offset = hover;
                }
                for (int i=0; i<count; ++i) {
                    const ImVec2 pos(p.x + i%cols*cell, p.y + i/cols*cell);
                    const float v = values.data[i];
                    ImGui::GetWindowDrawList()->AddRectFilled(pos, {pos.x+cell-1,pos.y+cell-1},
                        DebuggerU32(i == offset ? DebuggerBright() : v < 0 ? DebuggerWarning() : DebuggerSuccess(),
                            i == offset ? 1.f : .13f + .87f*std::min(1.f,std::abs(v))), 2.f);
                }
                ImGui::TextWrapped("Offset %d  |  %.9g", offset, values.data[offset]);
            }
            ImGui::PopID();
        };
        if (ImGui::BeginTable("##liveValues", ImGui::GetContentRegionAvail().x > 470.f ? 2 : 1)) {
            ImGui::TableNextColumn(); map(call.input, false);
            ImGui::TableNextColumn(); map(call.output, true);
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
}
} // namespace cyxwiz
