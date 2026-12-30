#include "studio_debugger_panel.h"
#include "studio_debugger_rolling.h"
#include "studio_debugger_widgets.h"
#include "studio_tensor_page.h"
#include "../../core/live_graph_compile.h"
#include "../../core/studio_pin_presentation.h"
#include "../../core/training_manager.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <fmt/format.h>

namespace cyxwiz {
namespace {
using namespace rolling;
using View = StudioRollingView;

std::string Bytes(size_t n) {
    return n < 1024 ? fmt::format("{} B", n) : fmt::format("{:.5g} KiB", n / 1024.);
}
void Note(const std::string &text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Pair(const char *key, const std::string &text, ImVec4 color = DebuggerBright()) {
    ImGui::TextColored(DebuggerMuted(), "%s", key);
    RightAlignOnLine(ImGui::CalcTextSize(text.c_str()).x);
    Note(text, color);
}
void Flow(const char *label) {
    SameLineIfFits(ui::ButtonWidth(label, ui::ButtonSize::Regular) + 4.f);
}
std::string Rule(const LiveWatch &w) {
    const auto condition = w.rule.condition == 0   ? std::string("Any arrival")
                           : w.rule.condition == 1 ? fmt::format("Signed maximum > {:.7g}", w.rule.threshold)
                                                   : "NaN or infinity";
    return condition + (w.call ? "    Call " + std::to_string(w.call) : "    Any call");
}
size_t Expected(const TrainingConfiguration &config, const LiveWatch &t) {
    const auto pin = config.output_pin_shapes.find(t.pin);
    const std::vector<size_t> *dims = nullptr;
    if (!t.returning && pin != config.output_pin_shapes.end())
        dims = &pin->second;
    else if (t.layer < config.layers.size() && !config.RunsOnGraphRuntime()) {
        const auto &layer = config.layers[t.layer];
        dims = t.returning ? &layer.input_shape : &layer.output_shape;
    }
    if (!dims || dims->empty() || config.batch_size <= 0) return 0;
    size_t count = config.batch_size;
    for (auto n : *dims) {
        if (!n || count > INT_MAX / n) return 0;
        count *= n;
    }
    return count;
}
void Meter(size_t n, size_t limit) {
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    auto *draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(p, {p.x + width, p.y + 5}, DebuggerU32(DebuggerInputBg()), 2);
    draw->AddRectFilled(p, {p.x + width * std::min(1.f, float(n) / float(limit)), p.y + 5},
                        DebuggerU32(DebuggerInfo()), 2);
    ImGui::Dummy({width, 6});
}
void Estimate(const Plan &plan, size_t count) {
    const auto b = Allocate(plan, count ? count : kPage);
    const size_t limit = size_t(plan.kib) * 1024;
    const bool unknown = !count && plan.keep == Keep::Full;
    Pair(unknown ? "Upper bound" : "Estimated maximum", Bytes(unknown ? limit : b.total) + " of " + Bytes(limit),
         DebuggerInfo());
    Meter(unknown ? limit : b.total, limit);
    const char *mode = !b.values ? "Summary" : b.values == count ? "Full tensor" : "Hit page";
    Note(fmt::format("{} earlier    {}    {} later", b.before, mode, b.after), DebuggerBright());
    if (unknown)
        Note("Shape unresolved. Showing the page fallback. A full tensor may use more space and leave fewer "
             "summaries.");
    if (plan.keep == Keep::Full && count > b.values)
        Note("Full tensor needs " + Bytes(count * 4) + ". Keeping the hit page instead.", DebuggerWarning());
    if (b.before < plan.before || b.after < plan.after)
        Note(
            fmt::format("Dropped to fit    {} earlier    {} later", plan.before - b.before, plan.after - b.after),
            DebuggerWarning());
    Note("The observed shape sets the final size. The hit takes priority, then later batches, then the newest "
         "history.");
}
void Setup(View &v, const LiveWatch &t, const TrainingConfiguration &config) {
    auto &p = v.draft;
    auto field = [](const char *label, const char *id, int &n, int min, int max, const char *hint) {
        ImGui::TextUnformatted(label);
        RightAlignOnLine(90);
        ui::NumberField(id, &n, min, max, 0, 90.f, hint);
    };
    BeginCard("##settings");
    CardHeading("Next training run");
    field("Earlier batches", "##before", p.before, 0, 16,
          "0 to 16 summaries. The current reading has its own slot.");
    field("Later batches", "##after", p.after, 0, 8,
          "0 to 8 later batches. You decide whether to continue at the hit.");
    field("Limit in KiB", "##limit", p.kib, 1, 512,
          "1 to 512 KiB for this interval, separate from layer snapshots.");
    ImGui::TextDisabled("On first match");
    ImGui::SetNextItemWidth(std::min(320.f, ImGui::GetContentRegionAvail().x));
    int keep = int(p.keep);
    if (ImGui::Combo("##keep", &keep, "Hit page (up to 64 values)\0Full tensor if it fits\0Summary only\0"))
        p.keep = Keep(keep);
    ImGui::SetItemTooltip("Only the trigger can keep tensor values. Other batches keep one summary each.");
    ImGui::Spacing();
    Estimate(p, Expected(config, t));
    ImGui::Spacing();
    if (ui::PrimaryButton("Arm for Train")) {
        v.plan = p;
        v.armed = t;
        v.tab = 0;
        v.show_archive = false;
    }
    ImGui::SetItemTooltip(
        "Arm one run. Start Train in Studio. The first enabled watch to match still pauses training.");
    Flow("Discard edits");
    if (ui::SecondaryButton("Discard edits")) {
        p = v.plan;
        v.tab = 0;
    }
    EndCard();
    Note("For repeated calls the first observation represents a batch until a match. Later batches follow the "
         "matching invocation. Choose an exact call to compare the same invocation throughout.");
}

void Cost(const Window &w, bool details) {
    const auto b = w.Budget();
    BeginCard("##budget");
    CardHeading("Capture budget");
    if (w.state == State::Cancelled) {
        Note("Temporary summaries discarded. No interval was saved.");
        EndCard();
        return;
    }
    Pair("Retained", Bytes(w.Used()) + " of " + Bytes(size_t(w.plan.kib) * 1024), DebuggerInfo());
    Meter(w.Used(), size_t(w.plan.kib) * 1024);
    Pair("Prior summaries", fmt::format("{} of {}", w.Earlier(), b.before));
    if (w.hit < 0 && !w.rows.empty()) Pair("Current reading", "96 B");
    Pair("Earlier dropped", std::to_string(w.dropped));
    if (w.hit >= 0) {
        const size_t n = w.rows[w.hit].Count();
        Pair("Trigger tensor", !b.values ? "Summary only" : b.values == n ? "Full tensor" : "Hit page");
        if (b.values < n) Note(fmt::format("{} of {} hit values omitted.", n - b.values, n), DebuggerWarning());
        Pair("Later batches", b.after && !w.safe          ? "Nonfinite tensor"
                              : !b.after && w.plan.after ? "No space"
                                                         : fmt::format("{} of {}", w.Later(), b.after));
    }
    if (details) {
        Pair("Header", Bytes(kHeader));
        Pair("Batch summaries", fmt::format("{} x 96 B", w.rows.size()));
        Pair("Values", Bytes(w.values ? 4 * w.values->size() : 0));
        Pair("File", w.saved ? Bytes(w.Used()) : w.failed ? "Save failed" : "No saved interval");
        Pair("Extra host reads", fmt::format("{}    {}", w.reads, Bytes(w.bytes)));
        Pair("Collection", fmt::format("{:.3f} ms", w.capture_ms));
        if (w.save_ms > 0) Pair("Save time", fmt::format("{:.3f} ms", w.save_ms));
        Pair("Paused time", fmt::format("{:.3f} ms", w.paused_ms));
        Note("Packed data only. Existing watch reads, allocator overhead, UI copies and temporary device memory "
             "are outside the cap. Collection time excludes the wait at the breakpoint. Training overhead needs "
             "a matched baseline.");
    }
    EndCard();
}

void Decision(const Window &w, StudioLiveDebug *worker) {
    switch (w.state) {
    case State::Waiting:
        Note(w.rows.empty() ? "Waiting for this pin and call." : "Recording. Waiting for the first match.",
             DebuggerInfo());
        if (worker && ui::SecondaryButton("Cancel capture")) worker->EndRolling();
        ImGui::SetItemTooltip("Discard the temporary interval. The live breakpoint stays armed.");
        break;
    case State::Paused:
        if (w.CanFollow()) {
            Note("Paused at the first match. Continuing runs training and may change the weights.",
                 DebuggerWarning());
            const auto label = fmt::format("Continue + record {}", w.Budget().after);
            if (worker && ui::PrimaryButton(label.c_str())) worker->Release(false, true);
            if (ImGui::IsItemHovered()) {
                const auto a = ImGui::GetItemRectMin();
                ImGui::SetNextWindowPos({a.x, a.y - 6.f}, ImGuiCond_Always, {0, 1});
                ImGui::SetTooltip("Resume and keep the first hit fixed.");
            }
            Flow("End capture");
        } else if (!w.plan.after)
            Note("No follow-up requested. The worker stays paused.", DebuggerWarning());
        else if (!w.Budget().after)
            Note("The hit used the available budget. No later batch fits. The worker stays paused.",
                 DebuggerWarning());
        else
            Note("Nonfinite tensor. Follow-up blocked. The worker stays paused.", DebuggerWarning());
        if (worker && ui::SecondaryButton("End capture")) worker->EndRolling();
        ImGui::SetItemTooltip("Keep this interval without resuming. Use Breakpoints to step, continue or stop.");
        break;
    case State::Following:
        Note(fmt::format("Collecting later batches    {} of {}", w.Later(), w.Budget().after), DebuggerInfo());
        if (worker && ui::SecondaryButton("End capture")) worker->EndRolling();
        ImGui::SetItemTooltip("Keep the available batches. Training continues.");
        break;
    case State::Complete:
        Note("Interval complete. The first match is pinned.", DebuggerSuccess());
        break;
    case State::Ended:
        Note("Capture ended. The interval is frozen.");
        break;
    case State::Partial:
        Note(fmt::format("Run ended early. Kept {} of {} later batches.", w.Later(), w.Budget().after),
             DebuggerWarning());
        break;
    case State::Clear:
        Note("No match for this watch. No interval saved.");
        break;
    case State::Cancelled:
        Note("Capture cancelled. The ordinary watch is independent.");
        break;
    case State::Unavailable:
        Note("No live observation for this pin or training path.", DebuggerWarning());
        break;
    }
    if (w.failed)
        Note("The interval could not be saved. Only the current session has these values.", DebuggerWarning());
}

void Timeline(View &v, const Window &w) {
    const int count = int(w.rows.size());
    if (!count) return;
    const int pending = w.CanFollow() || w.state == State::Following ? w.Budget().after - w.Later() : 0;
    const int slots = count + pending;
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x), height = 150.f;
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float dx = width / slots;
    float low = 0, high = 0;
    auto expand = [&](float x) {
        if (std::isfinite(x)) {
            low = std::min(low, x);
            high = std::max(high, x);
        }
    };
    for (const auto &row : w.rows)
        if (row.Observed()) expand(row.value);
    const bool limit = w.target.rule.condition == 1;
    if (limit) expand(w.target.rule.threshold);
    auto y = [&](float a) {
        return pos.y + 32.f + float((double(high) - a) / std::max(1.e-30, double(high) - low)) * (height - 57.f);
    };
    if (ImGui::InvisibleButton("##batchPlot", {width, height})) {
        const int i = std::clamp(int((ImGui::GetMousePos().x - pos.x) / dx), 0, slots - 1);
        if (i < count) v.selected = i;
    }
    auto *draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(pos, {pos.x + width, pos.y + height}, DebuggerU32(DebuggerInputBg()), 5);
    if (limit) {
        const float level = y(w.target.rule.threshold);
        for (float x = 0; x < width; x += 10)
            draw->AddLine({pos.x + x, level}, {pos.x + std::min(x + 5, width), level},
                          DebuggerU32(DebuggerWarning(), .75f));
    }
    ImVec2 previous{};
    bool connected = false;
    for (int i = 0; i < slots; ++i) {
        const float x = pos.x + dx * (i + .5f);
        const bool match = i == w.hit;
        const ImU32 color = DebuggerU32(match                     ? DebuggerWarning()
                                        : w.hit >= 0 && i > w.hit ? DebuggerSuccess()
                                                                  : DebuggerInfo());
        if (i == v.selected)
            draw->AddRectFilled({x - dx * .5f, pos.y}, {x + dx * .5f, pos.y + height},
                                DebuggerU32(DebuggerAccent(), .17f));
        if (i >= count) {
            draw->AddCircle({x, pos.y + 75.f}, 3.f, DebuggerU32(DebuggerFaint()));
            continue;
        }
        const auto &r = w.rows[i];
        const bool valid = r.Observed() && std::isfinite(r.value);
        const ImVec2 pt{x, valid ? y(r.value) : pos.y + 70.f};
        if (connected && valid) draw->AddLine(previous, pt, DebuggerU32(DebuggerInfo()), 2.f);
        if (valid)
            draw->AddCircleFilled(pt, 3.6f, color);
        else {
            auto shade = DebuggerU32(r.Observed() ? DebuggerDanger() : DebuggerWarning());
            draw->AddLine({x - 4, pt.y - 4}, {x + 4, pt.y + 4}, shade, 2);
            draw->AddLine({x - 4, pt.y + 4}, {x + 4, pt.y - 4}, shade, 2);
        }
        if (i == v.selected) draw->AddCircle(pt, 7.f, DebuggerU32(DebuggerAccentText()), 0, 2);
        auto label = [&](const std::string &text, float top) {
            const float len = ImGui::CalcTextSize(text.c_str()).x;
            draw->AddText({pos.x + std::clamp(x - pos.x - len / 2, 0.f, std::max(0.f, width - len)), pos.y + top},
                          color, text.c_str());
        };
        if (match) label(fmt::format("Hit {:.5g}", r.value), 4);
        if (dx > 42 || i == v.selected) label(fmt::format("{}", r.batch), height - 20);
        previous = pt;
        connected = valid;
    }
    if (ImGui::IsItemHovered()) {
        const int i = std::clamp(int((ImGui::GetMousePos().x - pos.x) / dx), 0, slots - 1);
        if (i < count) {
            const auto &r = w.rows[i];
            ImGui::SetNextWindowPos({pos.x, pos.y - 5}, ImGuiCond_Always, {0, 1});
            ImGui::SetTooltip("Epoch %d   Batch %d   %s", r.epoch, r.batch,
                              r.Observed() ? fmt::format("{:.7g}", r.value).c_str() : "Missing call");
        }
    }
    Note("Blue   observed     Gold   hit or limit     Green   later");
    if (pending) Note("Hollow points are pending.");
    if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##prior", v.selected > 0, "Oldest retained batch"))
        --v.selected;
    ImGui::SetItemTooltip("Previous retained batch");
    Flow("Go to hit");
    if (ui::SecondaryButton(w.hit >= 0 ? "Go to hit" : "Latest")) {
        v.selected = w.hit >= 0 ? w.hit : count - 1;
        v.offset = w.hit >= 0 ? w.rows[w.hit].offset : 0;
    }
    ImGui::SetItemTooltip("Return to the matching call and offset, or the latest reading before a match.");
    Flow(ICON_FA_CHEVRON_RIGHT);
    if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##later", v.selected + 1 < count, "Newest retained batch"))
        ++v.selected;
    ImGui::SetItemTooltip("Next retained batch");
    const auto missing = std::count_if(w.rows.begin(), w.rows.end(), [](const Row &r) { return !r.Observed(); });
    Note(fmt::format("{} {}    {} earlier dropped    {} missing", count, count == 1 ? "batch" : "batches",
                     w.dropped, missing));
    if (ImGui::TreeNode("Batch details")) {
        for (int i = 0; i < count; ++i) {
            const auto &r = w.rows[i];
            const auto label = fmt::format("E{}   B{}    {}    {}###row{}", r.epoch, r.batch,
                                           r.Observed() ? fmt::format("{:.5g}", r.value) : "Missing",
                                           i == w.hit ? "Hit" : "", i);
            if (ImGui::Selectable(label.c_str(), i == v.selected)) v.selected = i;
        }
        ImGui::TreePop();
    }
}

void Inspect(View &v, const Window &w) {
    const auto &r = w.rows[v.selected];
    const bool hit = v.selected == w.hit;
    BeginCard("##inspection");
    CardHeading(hit ? "Inspector    First match" : "Inspector    Summary");
    Pair("Epoch / batch", fmt::format("{} / {}", r.epoch, r.batch));
    if (!r.Observed()) {
        Note("Missing call. No value was substituted.", DebuggerWarning());
        Note(studio_pins::Status(PinStatus(r.status)));
        EndCard();
        return;
    }
    Pair(!w.target.rule.condition              ? "First value"
         : hit && w.target.rule.condition == 2 ? "First nonfinite"
                                               : "Signed maximum",
         fmt::format("{:.8g}", r.value), std::isfinite(r.value) ? DebuggerInfo() : DebuggerDanger());
    Pair("Call / pass order", fmt::format("{} / {}", r.call, r.order));
    Pair("Updates before", std::to_string(r.updates));
    std::vector<size_t> dims(r.shape.begin(), r.shape.begin() + r.rank);
    std::string shape;
    for (auto n : dims)
        shape += (shape.empty() ? "" : " x ") + std::to_string(n);
    Pair("Tensor", shape);
    if (r.source >= 0) Pair("Source", fmt::format("#{}   OUT {}   Slot {}", r.source, r.output, r.slot));
    if (hit) {
        Pair("Match offset", std::to_string(r.offset));
        Pair("Coordinate", studio_page::Coordinates(dims, r.offset));
        if (r.sample >= 0) Pair("Sample slot", std::to_string(r.sample));
        Pair("Prior at offset", w.prior ? fmt::format("{:.8g}", *w.prior) : "Unavailable");
    }
    if (v.selected > 0) {
        const auto &before = w.rows[v.selected - 1];
        Pair("Previous reading",
             before.Observed() && before.call == r.call && before.shape == r.shape && before.type == r.type
                 ? fmt::format("{:.8g}", before.value)
                 : "Unavailable");
    }
    if (hit && w.values) {
        const bool full = w.values->size() == r.Count();
        CardHeading(full ? "Full tensor" : "Hit page");
        if (ui::LinkButton("Match")) v.offset = r.offset;
        ImGui::SetItemTooltip("Return to the original match offset.");
        if (full && r.Count() > 64) studio_page::Navigate(v.offset, int(r.Count()));
        const int start = full ? v.offset / 64 * 64 : w.start;
        const int length = std::min(64, int(w.values->size()) + w.start - start);
        Note(fmt::format("Offsets {} to {}", start, start + length - 1));
        studio_page::Grid(w.values->data() + (start - w.start), length, start, v.offset, dims, r.offset,
                          w.target.rule.Breach(), true);
    } else
        Note("This batch retained a summary only.");
    EndCard();
}
} // namespace

void StudioDebuggerPanel::AttachRolling() {
    if (!rolling_view_) return;
    auto &v = *rolling_view_;
    v.show_archive = false;
    v.tab = 0;
    v.source.clear();
    if (!v.armed) return;
    for (const auto &t : live_->Marker().watches) {
        if (t.rule.enabled && t.pin >= 0 && studio_pins::SameTarget(t, *v.armed) && t.layer == v.armed->layer &&
            t.call == v.armed->call && t.rule.condition == v.armed->rule.condition &&
            t.rule.threshold == v.armed->rule.threshold) {
            live_->rolling = std::make_shared<rolling::Recorder>(t, v.plan);
            break;
        }
    }
    v.armed.reset();
}

void StudioDebuggerPanel::RenderRolling() {
    if (!rolling_view_) {
        rolling_view_ = std::make_shared<StudioRollingView>();
        if (!TrainingManager::Instance().IsTrainingActive()) rolling_view_->tab = 1;
    }
    auto &v = *rolling_view_;
    auto &tm = TrainingManager::Instance();
    const bool running = tm.IsTrainingActive();
    const bool archive = ViewingCaptureHistory();
    const auto *config = live_compile_ ? live_compile_->CleanConfig() : nullptr;
    const bool setup = !running && config && config->loss_type != gui::NodeType::PreferencePairLoss &&
                       !marker_.watches.empty() && MarkerMatchesCanvas();
    const bool active = live_ && live_->rolling;
    std::optional<rolling::Window> current;
    if (!archive && active) current = live_->rolling->Read();
    const auto *w = archive   ? (v.archive && v.archive->run == shown_training_run_ ? v.archive.get() : nullptr)
                    : current ? &*current
                              : nullptr;
    const auto source = archive ? "saved/" + shown_training_run_ : w ? "live/" + w->run : "";
    if (v.source != source) {
        v.source = source;
        v.hit_seen = v.inspect = false;
        v.selected = -1;
        v.offset = 0;
    }
    ImGui::BeginChild("##rollingDock");
    if (ui::LinkButton(ICON_FA_CHEVRON_LEFT "  Breakpoints")) rolling_open_ = false;
    ImGui::SetItemTooltip("Return to watch rules, live stepping and paused tensor pages.");
    SameLineIfFits(180.f);
    CardHeading(ICON_FA_CHART_LINE "  Rolling capture");
    if (!running && !shown_training_run_.empty()) {
        if (ui::LinkButton(archive ? "Next run settings" : "Selected recording")) {
            v.show_archive = !archive;
            v.tab = archive ? 1 : 0;
            v.draft = v.plan;
        }
    }
    for (int i = 0; i < 3; ++i) {
        const char *label = i == 0 ? "Window" : i == 1 ? "Set up" : "Cost";
        if (i) SameLineIfFits(ui::ButtonWidth(label, ui::ButtonSize::Small) + 3);
        const bool enabled = i == 1 ? !running && !archive : i == 0 || w;
        if (ui::GhostButton(label, enabled,
                            i == 1 ? "Open next run settings after training." : "No interval selected.",
                            v.tab == i)) {
            if (v.tab != 1 && i == 1) v.draft = v.plan;
            v.tab = i;
            v.inspect = false;
        }
        ImGui::SetItemTooltip("%s", i == 0   ? "Review observed batches without advancing training."
                                    : i == 1 ? "Choose one enabled pin for the next training run."
                                             : "Inspect retained data, extra reads and timing.");
    }
    if (v.armed && !running && !archive && !setup) {
        Note("The armed plan needs a valid compiled graph and matching watch.", DebuggerWarning());
        if (ui::LinkButton("Disarm capture")) v.armed.reset();
    }
    if (v.armed && !running && !archive && setup) {
        Note("Armed for the next Train run", DebuggerSuccess());
        Note(studio_pins::Title(marker_.graph, *v.armed) + "    " + Rule(*v.armed));
        if (ui::LinkButton("Disarm capture")) v.armed.reset();
        ImGui::SetItemTooltip("Leave the live watch enabled without collecting a rolling window.");
    }
    if (v.tab == 1 && !running && !archive) {
        if (!setup) {
            Note("In Breakpoints, add an enabled pin watch to a clean compiled graph. Review and rebind after "
                 "edits. Sparse CSR and preference pairs have no live observer.");
        } else {
            const auto &watches = marker_.watches;
            selected_watch_ = std::clamp(selected_watch_, 0, int(watches.size()) - 1);
            auto title = [&](int i) { return studio_pins::Title(marker_.graph, watches[i]); };
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
            if (ImGui::BeginCombo("##pin", title(selected_watch_).c_str())) {
                for (int i = 0; i < int(watches.size()); ++i) {
                    ImGui::PushID(i);
                    const bool available = watches[i].rule.enabled && watches[i].pin >= 0;
                    ImGui::BeginDisabled(!available);
                    if (ImGui::Selectable(title(i).c_str(), i == selected_watch_)) selected_watch_ = i;
                    ImGui::EndDisabled();
                    ImGui::SetItemTooltip("%s", title(i).c_str());
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            const auto &t = watches[selected_watch_];
            Note(title(selected_watch_), DebuggerBright());
            Note(Rule(t), DebuggerInfo());
            if (t.rule.enabled && t.pin >= 0)
                Setup(v, t, *config);
            else
                Note("Choose an enabled directed pin. Muted and module-only rules cannot record a pin.");
        }
    } else if (!w) {
        if (archive)
            Note(!shown_training_read_ ? "Reading training run..."
                                       : "No verified rolling interval for this recording. A backward snapshot "
                                         "cannot supply consecutive batches.");
        else if (running)
            Note("No rolling recorder attached to this run. Configure the next run in Breakpoints.");
        else if (v.armed)
            Note("Start Train in Studio. The current plan applies to one run.");
        else
            Note("Choose Set up to attach a rolling interval to an enabled pin watch.");
    } else {
        const auto &graph = archive ? Recording() : live_->Marker().graph;
        Note(studio_pins::Title(graph, w->target), DebuggerBright());
        Note(Rule(w->target) + "    " + w->run, DebuggerInfo());
        if (archive)
            Note("Recorded evidence only. Live actions are unavailable.");
        else if (!running && !MarkerMatchesCanvas())
            Note("Recorded graph differs from the canvas. Inspect this interval read-only.", DebuggerWarning());
        if (v.tab == 2)
            Cost(*w, true);
        else {
            const bool wide = ImGui::GetContentRegionAvail().x >= 780.f;
            if (w->hit >= 0 && !v.hit_seen) {
                v.hit_seen = true;
                v.selected = w->hit;
                v.offset = w->rows[w->hit].offset;
            }
            if (w->hit < 0 || v.selected < 0 || v.selected >= int(w->rows.size()))
                v.selected = int(w->rows.size()) - 1;
            if (ImGui::BeginTable("##interval", wide ? 2 : 1, ImGuiTableFlags_SizingStretchProp)) {
                if (wide) {
                    ImGui::TableSetupColumn("Chart", ImGuiTableColumnFlags_WidthStretch, 1.3f);
                    ImGui::TableSetupColumn("Inspector", ImGuiTableColumnFlags_WidthStretch, 1.f);
                }
                ImGui::TableNextColumn();
                BeginCard("##window");
                CardHeading(w->target.rule.condition == 0 ? "First value by batch" : "Signed peak by batch");
                Decision(*w, archive ? nullptr : live_.get());
                if (w->state == rolling::State::Ended && !archive && live_->Read().paused)
                    Note("Training remains paused. Return to Breakpoints to step or continue.",
                         DebuggerWarning());
                if (!wide && !w->rows.empty() && ui::LinkButton(v.inspect ? "Chart" : "Inspect"))
                    v.inspect = !v.inspect;
                if (wide || !v.inspect) Timeline(v, *w);
                EndCard();
                if (wide || !v.inspect) Cost(*w, false);
                if (wide) ImGui::TableNextColumn();
                if (!w->rows.empty() && (wide || v.inspect)) Inspect(v, *w);
                BeginCard("##evidence");
                CardHeading("Evidence");
                Note(w->saved      ? "Saved training interval"
                     : w->hit >= 0 ? "Observed in training"
                                   : "Temporary training summaries");
                Note("A batch can contribute to an accumulated update. A peak may move between offsets and a "
                     "slot can hold a different sample.");
                if (w->hit >= 0 && !w->target.rule.condition)
                    Note("An ordinary arrival is a match. It does not indicate numerical failure.");
                EndCard();
                ImGui::EndTable();
            }
        }
    }
    ImGui::EndChild();
}

} // namespace cyxwiz
