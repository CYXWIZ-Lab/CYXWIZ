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
#include <cstdio>

namespace cyxwiz {

bool StudioDebuggerPanel::MarkerMatchesCanvas() const {
    return marker_.Anchor() >= 0 && current_graph && MatchStudioGraph(marker_.graph,current_graph(),marker_.Anchor()).allowed;
}

void StudioDebuggerPanel::RefreshMarkerAfterInputLoad() {
    // The caller verified the marker immediately before Apply/PollLoad on the
    // same UI tick. Only allow the loader's parameter writes, never rewiring.
    auto after = current_graph();
    const auto revision = after.revision;
    after.revision = marker_.graph.revision;
    if (MatchStudioGraph(marker_.graph,after,marker_.Anchor()).allowed) marker_.graph.revision = revision;
}

std::shared_ptr<StudioLiveDebug> StudioDebuggerPanel::PrepareLiveDebug(const StudioRecording& graph) {
    LiveMarker next;
    next.graph = graph;
    if (marker_.Anchor() >= 0 && MatchStudioGraph(marker_.graph, graph, marker_.Anchor()).allowed)
        next = marker_;
    live_sequence_ = live_index_ = 0;
    live_offsets_.clear();
    live_ = std::make_shared<StudioLiveDebug>(std::move(next), StudioLiveDebug::record_next_runs);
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
            auto& watches = marker_.watches;
            const bool stale = !watches.empty() && !MatchStudioGraph(marker_.graph, graph, marker_.Anchor()).allowed;
            bool changed = false;
            if (stale)
                ImGui::TextWrapped("Disarmed. The project or graph changed. Adding a watch starts a new set.");
            ImGui::SetNextItemWidth(std::min(315.f, ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo("##liveMarker", "Add a watch...")) {
                for (size_t i = 0; i < config->layers.size(); ++i) {
                    const int id = config->layers[i].node_id;
                    const auto* node = graph.Find(id);
                    if (!node) continue;
                    for (bool backward : {false, true}) {
                        const auto label = std::to_string(i+1) + "    " + node->name + " #" +
                                           std::to_string(id) + (backward ? "    Incoming gradient" : "    Output");
                        auto found = std::find_if(watches.begin(), watches.end(), [&](const LiveWatch& w) {
                            return w.layer == i && w.node == id && w.backward == backward;
                        });
                        if (ImGui::Selectable(label.c_str(), !stale && found != watches.end())) {
                            if (stale) {
                                watches.clear();
                                found = watches.end();
                            }
                            if (watches.empty()) marker_.graph = graph;
                            if (found == watches.end()) watches.push_back({id, i, backward, {}});
                            else found->rule.enabled = true;
                            changed = true;
                        }
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Choose a compiled layer and direction for the next local training run.");
            SameLineIfFits(130.f);
            if (ui::SecondaryButton("Reset rules", !watches.empty(), "No live watches")) {
                watches.clear();
                changed = true;
            }
            ImGui::BeginDisabled(stale);
            for (auto it = watches.begin(); it != watches.end();) {
                const auto* node = marker_.graph.Find(it->node);
                const auto title = (node ? node->name : "Unknown") + " #" + std::to_string(it->node) +
                                   (it->backward ? "    Incoming gradient" : "    Output");
                ImGui::PushID(static_cast<int>(it->layer));
                ImGui::PushID(int(it->backward));
                changed |= ImGui::Checkbox("##enabled", &it->rule.enabled);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Enable or mute this watch only");
                ImGui::SameLine();
                if (ui::GhostButton(ICON_FA_XMARK, true, "Remove this watch")) {
                    it = watches.erase(it);
                    changed = true;
                } else {
                    SameLineIfFits(180.f);
                    ImGui::TextWrapped("%s", title.c_str());
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Compiled layer %zu. %s", it->layer+1, it->backward ?
                            "Incoming loss gradient before backward" : "Output after forward");
                    SameLineIfFits(190.f);
                    changed |= studio_page::RuleEditor(it->rule, it->backward);
                    ++it;
                }
                ImGui::PopID();
                ImGui::PopID();
            }
            ImGui::EndDisabled();
            if (!watches.empty() && !stale && !marker_.Observes(false) && !marker_.Observes(true))
                ImGui::TextDisabled("All watches muted");
            if (changed) {
                live_.reset();
                live_offsets_.clear();
                live_index_ = live_sequence_ = 0;
                ImGui::EndChild();
                return;
            }
            if (!stale && (marker_.Observes(false) || marker_.Observes(true))) {
                ImGui::TextWrapped("Start Train in Studio. The first enabled match pauses in execution order. "
                                   "Sparse or merged operations can lack a call.");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Observed fused chains run as individual modules. A stop identifies the observation, not its cause.");
            }
        } else ImGui::TextWrapped("Open a project with a clean compiled graph and an observable module. Preference-pair training has no live hook.");
    } else if (live_) {
        ImGui::TextWrapped("%s    %s", view.run.c_str(), view.paused ? view.message.c_str() : view.boundary ?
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
    if (!view.coverage.empty()) ImGui::TextWrapped("%s", view.coverage.c_str());
    if (!view.message.empty() && !view.paused && (!view.boundary || view.message != "Continued")) ImGui::TextWrapped("%s", view.message.c_str());
    if (!view.calls.empty()) {
        if (live_sequence_ != view.sequence) {
            if (view.message.find("Evaluation") == 0 || view.calls.size() == 32) live_offsets_.clear();
            live_sequence_ = view.sequence;
            live_index_ = static_cast<int>(view.calls.size()) - 1;
            if (view.calls.back()->match >= 0)
                live_offsets_[{live_index_, true}] = view.calls.back()->match;
        }
        const int stop = static_cast<int>(view.calls.size()) - 1;
        if (!running) ImGui::TextWrapped("Last captured run   %s", view.run.c_str());
        if (ui::SecondaryButton("Previous recorded", live_index_ > 0, "No earlier captured call")) --live_index_;
        SameLineIfFits(145.f);
        if (ui::SecondaryButton(view.paused ? "Return to stop" : "Latest capture", live_index_ != stop, "Already at the latest call")) live_index_ = stop;

        const auto first = std::find_if(view.calls.begin(), view.calls.end(), [](const auto& c) { return c->match >= 0; });
        if (first != view.calls.end()) {
            const auto& hit = **first;
            SameLineIfFits(128.f);
            if (ui::SecondaryButton("Go to match")) {
                live_index_ = int(first - view.calls.begin());
                live_offsets_[{live_index_, true}] = hit.match;
            }
            DebuggerStatusPill(hit.rule.Breach() ? "First observed breach" : "First matching call",
                               hit.rule.Breach() ? DebuggerTone::Danger : DebuggerTone::Info);
            const auto label = hit.name + " #" + std::to_string(hit.node) +
                               (hit.backward ? "    Incoming gradient" : "    Output");
            SameLineIfFits(ImGui::CalcTextSize(label.c_str()).x);
            ImGui::TextWrapped("%s", label.c_str());
            // Keep the coordinate and value together. ImGui can wrap after a decimal point.
            char value[32];
            std::snprintf(value, sizeof(value), "%.9g", hit.value);
            const auto reading = studio_page::Coordinates(hit.output.shape, hit.match) + "    " + value;
            SameLineIfFits(ImGui::CalcTextSize(reading.c_str()).x);
            ImGui::TextUnformatted(reading.c_str());
            if (hit.prior) {
                const bool good = hit.rule.Breach() && std::isfinite(*hit.prior) &&
                                  (hit.rule.condition != 1 || *hit.prior <= hit.rule.threshold);
                ImGui::TextWrapped("%s    %.9g    Epoch %d    Batch %d    Same coordinate",
                                   good ? "Last good value" : "Previous observation", *hit.prior,
                                   hit.prior_epoch, hit.prior_batch);
            } else ImGui::TextDisabled("Previous observation unavailable");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Same call and slot in the preceding batch. The training sample may differ. "
                                  "History keeps up to 512 values per watched call, for 64 call identities.");
        }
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
            ImGui::TextWrapped("Reviewing %s #%d    Worker paused at %s #%d", call.name.c_str(), call.node,
                               worker.name.c_str(), worker.node);
        ImGui::TextWrapped("%s    Module %zu    Epoch %d    %s %d    Call %zu",
                           call.backward ? "Backward" : "Forward", call.module, call.epoch,
                           view.message.find("Evaluation") == 0 ? "Update" : "Batch", call.batch,
                           call.invocation ? call.invocation : size_t(live_index_ + 1));
        if (call.order && view.message.find("Evaluation") != 0) {
            ImGui::TextWrapped("Pass position %zu    Completed updates %d    Captured pin unavailable",
                               call.order, call.updates);
            if (call.sample) {
                SameLineIfFits(135.f);
                ImGui::Text("Match slot %zu", *call.sample + 1);
            }
        }
        if (call.backward) ImGui::TextWrapped("Incoming dL/dY. Input gradients and parameter gradients are unavailable before this call.");
        ImGui::TextWrapped("%s", at_stop ? "Full tensor    Row-major    64 values per page" :
                           "History    Up to 512 preview values and the matching page");
        const auto map = [&](const LiveValues& values, bool output) {
            ImGui::PushID(output ? "out" : "in");
            std::string shape;
            for (size_t d : values.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
            ImGui::TextWrapped("%s  %s", call.backward ? "Incoming gradient" : output ? "Output" : "First input", shape.c_str());
            int& offset = live_offsets_[{live_index_, output}];
            const int match = output ? call.match : -1;
            const bool retained = !at_stop && match >= 0 && !call.match_page.empty() && offset / 64 == match / 64;
            const size_t total = at_stop || retained ? std::accumulate(values.shape.begin(), values.shape.end(), size_t(1),
                                                          std::multiplies<size_t>()) : values.data.size();
            if (values.data.empty() || total > INT_MAX) ImGui::TextDisabled("Tensor size unsupported");
            else {
                if (retained) {
                    ImGui::Text("Retained match page    Offset %d", offset);
                    if (ui::SecondaryButton("First page")) offset = 0;
                } else studio_page::Navigate(offset, int(total));
                const int begin = offset / 64 * 64;
                auto grid = [&](const float* data, int count) {
                    studio_page::Grid(data, count, begin, offset, values.shape, match, call.rule.Breach(), true);
                };
                if (size_t(begin) < values.data.size()) {
                    grid(values.data.data()+begin, std::min(64, int(values.data.size())-begin));
                } else if (match >= 0 && !call.match_page.empty() && begin == match / 64 * 64) {
                    grid(call.match_page.data(), int(call.match_page.size()));
                } else if (at_stop) {
                    const auto page = live_->ReadPage(output);
                    if (page && page->sequence == view.sequence && page->start == size_t(begin)) {
                        if (!page->error.empty()) ImGui::TextWrapped("%s", page->error.c_str());
                        else grid(page->data.data(), int(page->data.size()));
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
