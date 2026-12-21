#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "studio_debugger_colors.h"
#include "studio_tensor_page.h"
#include <numeric>
#include <climits>
#include "../../core/live_graph_compile.h"
#include "../../core/training_manager.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include <algorithm>
#include <cmath>

namespace cyxwiz {

bool StudioDebuggerPanel::MarkerMatchesCanvas() const {
    return marker_.node >= 0 && current_graph && MatchStudioGraph(marker_.graph,current_graph(),marker_.node).allowed;
}

void StudioDebuggerPanel::RefreshMarkerAfterInputLoad() {
    // The caller verified the marker immediately before Apply/PollLoad on the
    // same UI tick. Only allow the loader's parameter writes, never rewiring.
    auto after = current_graph();
    const auto revision = after.revision;
    after.revision = marker_.graph.revision;
    if (MatchStudioGraph(marker_.graph,after,marker_.node).allowed) marker_.graph.revision = revision;
}

std::shared_ptr<StudioLiveDebug> StudioDebuggerPanel::PrepareLiveDebug(const StudioRecording& graph) {
    LiveMarker next;
    next.graph = graph;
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
    if (ui::LinkButton(view.paused ? (view.calls.back()->backward ? "Paused before backward    Breakpoints" : "Paused after forward    Breakpoints") : "Paused between batches    Breakpoints")) {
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
                        marker_.watches.clear();
                        marker_.node = l.node_id;
                        marker_.layer = i;
                        marker_.graph = graph;
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stop at the first matching call in the next local training run");
            if (marker_.node >= 0) {
                const auto match = MatchStudioGraph(marker_.graph, graph, marker_.node);
                if (!match.allowed) ImGui::TextWrapped("Disarmed. %s. Reselect the layer.", match.reason.c_str());
                if (match.allowed && ImGui::TreeNode("Additional watched layers")) {
                    for (size_t i=0; i<config->layers.size(); ++i) {
                        const int id=config->layers[i].node_id;
                        const auto* node=graph.Find(id);
                        if (!node || i==marker_.layer) continue;
                        const auto key=std::make_pair(id,i);
                        auto& pins=marker_.watches;
                        const auto it=std::find(pins.begin(),pins.end(),key);
                        bool enabled=it!=pins.end();
                        const auto label=std::to_string(i+1)+"    "+node->name+" #"+std::to_string(id);
                        if (ImGui::Checkbox(label.c_str(),&enabled)) {
                            if (enabled) pins.push_back(key);
                            else pins.erase(it);
                        }
                    }
                    ImGui::TreePop();
                }
                if (ui::GhostButton("Forward",true,nullptr,!marker_.backward)) marker_.backward = false;
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Pause after computing the output");
                SameLineIfFits(120.f);
                if (ui::GhostButton("Backward",true,nullptr,marker_.backward)) marker_.backward = true;
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Pause on the incoming loss gradient before this module runs backward");
                ImGui::TextWrapped("Break when    %s", marker_.backward ? "Incoming dL/dY" : "Output");
                ImGui::SetNextItemWidth(std::min(260.f, ImGui::GetContentRegionAvail().x));
                ImGui::Combo("##liveCondition", &marker_.condition, marker_.backward ?
                    "Gradient arrives\0Maximum exceeds\0NaN or infinity\0" : "Call completes\0Maximum exceeds\0NaN or infinity\0");
                if (marker_.condition == 1) {
                    SameLineIfFits(110.f);
                    ui::NumberField("##liveThreshold", &marker_.threshold, {-1.e30, 1.e30, 0., "%.6g", 98.f, "Maximum of the selected output or incoming gradient"});
                }
            }
            ImGui::TextWrapped("Start Train in Studio. The first watched call matching the condition pauses training. Observing a fused chain uses individual modules. Sparse and merged operations can lack a call.");
        } else ImGui::TextWrapped("Open a project with a clean compiled graph and an observable module. Preference-pair training has no live hook.");
    } else if (live_) {
        ImGui::TextWrapped("%s  |  %s", view.run.c_str(), view.paused ? view.message.c_str() : view.boundary ?
                           "Worker paused between batches" : tm.IsPaused() ? "Pause requested" : live_->Armed() ? "Waiting for marker" : "Training");
        if (view.paused) {
            if (ui::PrimaryButton("Step next")) live_->Release(true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Run to the next observable call in execution order or finish the pass");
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

        for (int i = 0; i <= stop; ++i) {
            ImGui::PushID(i);
            const auto& c = *view.calls[i];
            auto title = c.name + " #" + std::to_string(c.node);
            if (i) SameLineIfFits(ui::ButtonWidth(title.c_str(), ui::ButtonSize::Small));
            if (ui::GhostButton(title.c_str(), true, nullptr, i == live_index_)) live_index_ = i;
            ImGui::PopID();
        }
        const auto& call = *view.calls[live_index_];
        const auto& worker = *view.calls.back();
        const bool at_stop = view.paused && live_index_ == stop;
        if (view.paused && !at_stop)
            ImGui::TextWrapped("Reviewing %s #%d  |  Worker paused at %s #%d", call.name.c_str(), call.node,
                               worker.name.c_str(), worker.node);
        ImGui::TextWrapped("%s  |  Module %zu  |  Epoch %d  |  %s %d  |  Call %zu",
                           call.backward ? "Backward" : "Forward", call.module, call.epoch,
                           view.message.find("Evaluation") == 0 ? "Update" : "Batch", call.batch,
                           call.invocation ? call.invocation : size_t(live_index_ + 1));
        if (call.backward) ImGui::TextWrapped("Incoming dL/dY. Input gradients and parameter gradients are unavailable before this call.");
        ImGui::TextWrapped("%s", at_stop ? "Full tensor  |  Row-major  |  64 values per page" :
                           "Recorded preview  |  First 512 values at most");
        const auto map = [&](const LiveValues& values, bool output) {
            ImGui::PushID(output ? "out" : "in");
            std::string shape;
            for (size_t d : values.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
            ImGui::TextWrapped("%s  %s", call.backward ? "Incoming gradient" : output ? "Output" : "First input", shape.c_str());
            int& offset = live_offsets_[{live_index_, output}];
            const size_t total = at_stop ? std::accumulate(values.shape.begin(), values.shape.end(), size_t(1),
                                                          std::multiplies<size_t>()) : values.data.size();
            if (values.data.empty() || total > INT_MAX) ImGui::TextDisabled("Tensor size unsupported");
            else {
                studio_page::Navigate(offset, int(total));
                const int begin = offset / 64 * 64;
                if (size_t(begin) < values.data.size()) {
                    studio_page::Grid(values.data.data()+begin, std::min(64, int(values.data.size())-begin), begin, offset, values.shape);
                } else if (at_stop) {
                    const auto page = live_->ReadPage(output);
                    if (page && page->sequence == view.sequence && page->start == size_t(begin)) {
                        if (!page->error.empty()) ImGui::TextWrapped("%s", page->error.c_str());
                        else studio_page::Grid(page->data.data(), int(page->data.size()), begin, offset, values.shape);
                    } else {
                        live_->RequestPage(view.sequence, output, offset);
                        ImGui::TextDisabled("Reading paused tensor...");
                    }
                }
            }
            ImGui::PopID();
        };
        if (ImGui::BeginTable("##liveValues", !call.backward && ImGui::GetContentRegionAvail().x > 470.f ? 2 : 1)) {
            if (!call.backward) { ImGui::TableNextColumn(); map(call.input, false); }
            ImGui::TableNextColumn(); map(call.output, true);
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
}
} // namespace cyxwiz
