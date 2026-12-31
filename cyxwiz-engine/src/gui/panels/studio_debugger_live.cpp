#include "studio_debugger_panel.h"
#include "studio_debugger_update.h"
#include "studio_debugger_rolling.h"
#include "studio_debugger_widgets.h"
#include "studio_debugger_colors.h"
#include "studio_tensor_page.h"
#include "../../core/studio_pin_presentation.h"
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

std::shared_ptr<StudioLiveDebug> StudioDebuggerPanel::PrepareLiveDebug(const StudioRecording& graph) {
    LiveMarker next;
    next.graph = graph;
    if (marker_.Anchor() >= 0 && MatchStudioGraph(marker_.graph, graph, marker_.Anchor()).allowed)
        next.watches = marker_.watches;
    live_sequence_ = live_index_ = 0;
    live_offsets_.clear();
    live_ = std::make_shared<StudioLiveDebug>(std::move(next), StudioLiveDebug::record_next_runs);
    live_->record_updates = studio_update::CaptureEnabled();
    AttachRolling();
    PrepareHealth(graph);
    return live_;
}

void StudioDebuggerPanel::RenderLiveStatus() {
    if (!live_) return;
    const auto view = live_->Read();
    if (!view.paused && !view.boundary) return;
    if (ui::LinkButton(view.paused ? (view.calls.back()->returning ? "Paused on return    Breakpoints" : view.calls.back()->backward ? "Paused before backward    Breakpoints" : "Paused after forward    Breakpoints") : "Paused between batches    Breakpoints")) {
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
    if (rolling_open_) {
        RenderRolling();
        return;
    }
    ImGui::BeginChild("##liveBreakpoints");
    if (ui::SecondaryButton(ICON_FA_CHART_LINE "  Rolling capture")) rolling_open_ = true;
    ImGui::SetItemTooltip("Keep a bounded window around one live watch or inspect a saved interval.");
    if (rolling_view_ && rolling_view_->armed && MarkerMatchesCanvas()) {
        SameLineIfFits(124.f);
        ImGui::TextColored(DebuggerInfo(), "Armed for Train");
    }
    ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Live pin watches");
    const auto* config = live_compile_ ? live_compile_->CleanConfig() : nullptr;
    if (!running) {
        ImGui::Checkbox("Record backward history", &StudioLiveDebug::record_next_runs);
        ImGui::SetItemTooltip("Next training runs in this session. First batch of epochs 1 to 8. "
                              "Includes sample IDs, targets and bounded gradient previews. Device reads can slow training.");
        studio_update::CaptureOption();
        SameLineIfFits(118.f);
        if (ui::LinkButton("Saved runs")) {
            SelectSection(StudioDebuggerSection::Overview);
            section_view_[0] = 1;
        }
        ImGui::SetItemTooltip("Choose a training run, then Compare, Numerical differences and Backward history.");
        if (config && current_graph && config->loss_type != gui::NodeType::PreferencePairLoss) {
            const auto graph = current_graph();
            auto& watches = marker_.watches;
            const bool stale = !watches.empty() && !MatchStudioGraph(marker_.graph, graph, marker_.Anchor()).allowed;
            bool changed = false;
            using namespace studio_pins;
            const auto active = std::count_if(watches.begin(), watches.end(),
                [](const auto& w) { return w.rule.enabled; });
            DebuggerStatusPill((std::to_string(stale ? 0 : active) + " active").c_str(),
                               stale ? DebuggerTone::Warning : DebuggerTone::Info);
            SameLineIfFits(132.f);
            if (ui::SecondaryButton("Reset rules", !watches.empty(), "No live watches")) {
                watches.clear();
                changed = true;
            }
            if (stale && !changed) {
                ImGui::TextWrapped("Disarmed after a graph edit. Review each target before rebinding.");
                auto next = Rebound(marker_, graph, Targets(*config, graph));
                if (ui::SecondaryButton("Rebind reviewed pins", next.has_value(),
                                        "Project, node type or pins changed. Reset and choose the new targets.")) {
                    marker_ = std::move(*next);
                    changed = true;
                }
                if (!next) ImGui::TextWrapped("Targets no longer match. Reset rules to start a new set.");
            }
            ImGui::BeginDisabled(stale || changed);
            ImGui::SetNextItemWidth(std::min(410.f, ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo("##liveMarker", "Add a pin watch...", ImGuiComboFlags_HeightLarge)) {
                const auto targets = Targets(*config, graph);
                if (targets.empty()) ImGui::TextWrapped("No unambiguous pin bindings in this model.");
                for (const auto& t : targets) {
                    const auto found = std::find_if(watches.begin(), watches.end(),
                        [&](const auto& w) { return SameTarget(t, w); });
                    const auto label = Title(graph, t);
                    if (ImGui::Selectable(label.c_str(), found != watches.end())) {
                        selected_watch_ = int(found - watches.begin());
                        if (watches.empty()) marker_.graph = graph;
                        if (found == watches.end()) watches.push_back(t);
                        else found->rule.enabled = true;
                        changed = true;
                    }
                    ImGui::SetItemTooltip("%s\n%s", label.c_str(), t.returning ?
                        "Inspect dL/dX before it is added upstream." : t.backward ?
                        "Inspect dL/dY arriving at the output." : "Inspect this output after forward.");
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            ImGui::SetItemTooltip("Choose a directed pin on the compiled model for the next training run.");
            if (!watches.empty()) {
                selected_watch_ = std::clamp(selected_watch_, 0, int(watches.size())-1);
                const bool wide = ImGui::GetContentRegionAvail().x >= 640.f;
                if (ImGui::BeginTable("##watchSetup", wide ? 2 : 1)) {
                    const auto targets = [&] {
                        ImGui::TableNextColumn();
                        CardHeading("Watch targets");
                        for (int i = 0; i < int(watches.size()); ++i) {
                            auto& w = watches[i];
                            ImGui::PushID(i);
                            ImGui::BeginDisabled(stale);
                            if (ImGui::Checkbox("##enabled", &w.rule.enabled)) changed = true;
                            ImGui::SetItemTooltip("Enable or mute this watch only");
                            ImGui::EndDisabled();
                            ImGui::SameLine();
                            const auto label = Label(marker_.graph, w.node, w.pin, w.returning);
                            if (ImGui::Selectable(label.c_str(), i == selected_watch_)) selected_watch_ = i;
                            ImGui::SetItemTooltip("%s", Title(marker_.graph, w).c_str());
                            ImGui::TextDisabled("%s", Kind(w.backward, w.returning));
                            ImGui::PopID();
                        }
                    };
                    if (wide) targets();
                    ImGui::TableNextColumn();
                    CardHeading("Configured watch");
                    auto& w = watches[selected_watch_];
                    ImGui::PushID(selected_watch_);
                    ImGui::TextWrapped("%s", Title(marker_.graph, w).c_str());
                    ImGui::BeginDisabled(stale);
                    ImGui::TextDisabled("Break when");
                    changed |= studio_page::RuleEditor(w.rule, w.backward, w.returning);
                    ImGui::TextUnformatted("Call");
                    ImGui::SameLine();
                    changed |= ui::NumberField("##call", &w.call, 0, INT_MAX, 0, 76.f,
                        "One-based call of this pin in each pass. Zero watches all calls.");
                    SameLineIfFits(94.f);
                    ImGui::TextDisabled("0 for any");
                    if (ui::GhostButton("Remove watch", true, "Remove this rule from the next run")) {
                        watches.erase(watches.begin()+selected_watch_);
                        changed = true;
                    }
                    ImGui::EndDisabled();
                    ImGui::PopID();
                    if (!wide) targets();
                    ImGui::EndTable();
                }
            }
            if (!watches.empty() && !stale && !marker_.Observes(false) && !marker_.Observes(true))
                ImGui::TextDisabled("All watches muted");
            if (changed) {
                if (rolling_view_) rolling_view_->armed.reset();
                live_.reset();
                live_offsets_.clear();
                live_index_ = live_sequence_ = 0;
                ImGui::EndChild();
                return;
            }
            if (!stale && (marker_.Observes(false) || marker_.Observes(true))) {
                ImGui::TextWrapped("Start Train in Studio. The first enabled match pauses in execution order. "
                                   "Step next follows observed tensors in this pass. Continue releases the run.");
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
    if (live_ && !view.pins.empty()) {
        const auto& frozen = live_->Marker();
        if (ImGui::CollapsingHeader("Pin coverage", ImGuiTreeNodeFlags_DefaultOpen)) {
            for (size_t i = 0; i < view.pins.size(); ++i) {
                const auto& p = view.pins[i];
                const auto& w = frozen.watches[i];
                const auto tone = p.status == PinStatus::Matched ? DebuggerTone::Success :
                    p.status == PinStatus::Stepped || p.status == PinStatus::NoMatch ? DebuggerTone::Info :
                    p.status == PinStatus::Waiting || p.status == PinStatus::Muted ? DebuggerTone::Muted : DebuggerTone::Warning;
                DebuggerStatusPill(studio_pins::Status(p.status), tone);
                SameLineIfFits(220.f);
                ImGui::TextWrapped("%s", studio_pins::Title(frozen.graph, w).c_str());
                if (p.call) ImGui::SetItemTooltip("Epoch %d   Batch %d   Call %zu", p.epoch, p.batch, p.call);
            }
            ImGui::TextWrapped("Skipped requires explicit routing evidence. Zero fill marks an unused output. "
                               "An observed zero is a real value.");
        }
    }
    if (!view.coverage.empty()) ImGui::TextWrapped("%s", view.coverage.c_str());
    if (!view.message.empty() && !view.paused && (!view.boundary || view.message != "Continued")) ImGui::TextWrapped("%s", view.message.c_str());
    if (!view.calls.empty()) {
        if (live_sequence_ != view.sequence) {
            if (view.message.find("Evaluation") == 0) live_offsets_.clear();
            else if (view.calls.size() == 32) {
                // Preserve the original match while the stepping window rolls.
                const int first = view.calls.front()->match;
                live_offsets_.clear();
                if (first >= 0) live_offsets_[{0, true}] = first;
            }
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
            const auto label = studio_pins::Label(live_->Marker().graph, hit.node, hit.pin, hit.returning) +
                "   " + studio_pins::Kind(hit.backward, hit.returning);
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
            auto title = std::to_string(i+1) + "   " + c.name +
                (c.pin < 0 ? "" : (c.returning ? "  IN " : "  OUT ") + std::to_string(c.pin));
            if (i) SameLineIfFits(ui::ButtonWidth(title.c_str(), ui::ButtonSize::Small));
            if (ui::GhostButton(title.c_str(), true, nullptr, i == live_index_)) live_index_ = i;
            ImGui::PopID();
        }
        const auto& call = *view.calls[live_index_];
        const auto& worker = *view.calls.back();
        const bool at_stop = view.paused && live_index_ == stop;
        if (view.paused && !at_stop)
            ImGui::TextWrapped("Reviewing an earlier observation. Worker paused at %s",
                studio_pins::Label(live_->Marker().graph, worker.node, worker.pin, worker.returning).c_str());
        CardHeading("Current observation");
        ImGui::TextWrapped("%s", studio_pins::Label(live_->Marker().graph, call.node, call.pin, call.returning).c_str());
        ImGui::TextWrapped("%s    Epoch %d    %s %d    Call %zu",
                           studio_pins::Kind(call.backward, call.returning), call.epoch,
                           view.message.find("Evaluation") == 0 ? "Update" : "Batch", call.batch,
                           call.invocation ? call.invocation : size_t(live_index_ + 1));
        if (call.order && view.message.find("Evaluation") != 0) {
            ImGui::TextWrapped("Event %zu    Observation %d of %d    Completed updates %d",
                               call.order, live_index_ + 1, stop + 1, call.updates);
            if (call.mapped) ImGui::TextWrapped("Sequential module boundary");
            if (call.returning && call.slot >= 0) ImGui::TextWrapped("Input slot %d", call.slot + 1);
            if (call.source >= 0) {
                ImGui::TextWrapped("Returns to %s", studio_pins::Label(live_->Marker().graph, call.source,
                                    call.source_pin, false).c_str());
                if (call.source_call) ImGui::TextWrapped("Producer call %zu", call.source_call);
            }
            if (call.sample) {
                SameLineIfFits(135.f);
                ImGui::Text("Match slot %zu", *call.sample + 1);
            }
        }
        if (call.returning) ImGui::TextWrapped("Returned dL/dX before branch addition. Frozen weights can still pass a derivative.");
        else if (call.backward) ImGui::TextWrapped("Incoming dL/dY. Input gradients and parameter gradients are unavailable before this call.");
        ImGui::TextWrapped("%s", at_stop ? "Full tensor    Row-major    64 values per page" :
                           "History    Up to 512 preview values and the matching page");
        const auto map = [&](const LiveValues& values, bool output) {
            ImGui::PushID(output ? "out" : "in");
            std::string shape;
            for (size_t d : values.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
            ImGui::TextWrapped("%s  %s", call.returning ? "Returned gradient" : call.backward ? "Incoming gradient" : output ? "Output" : "First input", shape.c_str());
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
        if (ImGui::BeginTable("##liveValues", !call.input.shape.empty() && ImGui::GetContentRegionAvail().x > 470.f ? 2 : 1)) {
            if (!call.input.shape.empty()) { ImGui::TableNextColumn(); map(call.input, false); }
            ImGui::TableNextColumn(); map(call.output, true);
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
}
} // namespace cyxwiz
