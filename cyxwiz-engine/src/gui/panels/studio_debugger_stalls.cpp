#include "../../core/async_task_manager.h"
#include "../../core/engine_instance.h"
#include "../../core/file_dialogs.h"
#include "../../core/live_graph_compile.h"
#include "../../core/project_manager.h"
#include "../../core/studio_stalls_presentation.h"
#include "../../core/user_folders.h"
#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>

namespace cyxwiz {
namespace {
using namespace stalls;
namespace fs = std::filesystem;

std::string Decimal(double value, int digits = 2) {
    if (!std::isfinite(value) || value < 0) return "Unavailable";
    char s[64];
    std::snprintf(s, sizeof(s), "%.*f", digits, value);
    return s;
}
std::string Time(double ms) {
    if (ms < 0 || !std::isfinite(ms)) return "Unavailable";
    if (ms >= 10000) return Decimal(ms / 1000, 3) + " s";
    if (ms > 0 && ms < 0.0001) return "< 0.0001 ms";
    return Decimal(ms, ms > 0 && ms < 1 ? 4 : 2) + " ms";
}
std::string Percent(double pct) {
    return std::string(pct < 0 ? "-" : pct > 0 ? "+" : "") + Decimal(std::abs(pct)) + "%";
}
std::string Context(Sample s) {
    return s.batch > 0 ? "Epoch " + std::to_string(s.epoch) + "   Batch " + std::to_string(s.batch)
                       : "Preparation";
}
void Note(const std::string& s) {
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
    ImGui::TextWrapped("%s", s.c_str());
    ImGui::PopStyleColor();
}
void Stat(const char* name, const std::string& value) {
    ImGui::TextColored(DebuggerMuted(), "%s", name);
    SameLineIfFits(ImGui::CalcTextSize(value.c_str()).x);
    ImGui::TextWrapped("%s", value.c_str());
}
bool Action(const char* label, const char* tip, bool enabled = true, bool same = false) {
    if (same) SameLineIfFits(ui::ButtonWidth(label, ui::ButtonSize::Small));
    const bool clicked = ui::SecondaryButton(label, enabled, tip, ui::ButtonSize::Small);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
    return clicked;
}
void Meter(float fraction, ImVec4 color) {
    ImVec2 a = ImGui::GetCursorScreenPos();
    float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(a, {a.x + width, a.y + 5}, DebuggerU32(DebuggerMuted(), .18f), 2);
    draw->AddRectFilled(a, {a.x + width * std::clamp(fraction, 0.f, 1.f), a.y + 5}, DebuggerU32(color), 2);
    ImGui::Dummy({width, 5});
}

// Publish only finished objects on the UI thread. Switching projects or
// retrying replaces the request, so a late completion cannot rebind the new
// selection.
template <class T> struct Request {
    bool pending = true;
    T data;
};
template <class T, class Work> std::shared_ptr<Request<T>> Read(const char* label, Work work) {
    auto slot = std::make_shared<Request<T>>();
    auto data = std::make_shared<T>();
    AsyncTaskManager::Instance().RunAsync(
        label, [work, data](LambdaTask&) { work(*data); }, nullptr,
        [slot, data](bool ok, const std::string&) {
            if (ok) slot->data = std::move(*data);
            slot->pending = false;
        });
    return slot;
}

struct Launch {
    std::string file;
    std::vector<Interval> rows;
    bool partial = false;
};
struct Logs {
    std::string error, file;
    Benchmark bench;
    std::vector<Launch> launches;
};
struct LogPage {
    std::shared_ptr<Request<Logs>> request;
    size_t selected = 0, launch = 0;
    char pathText[1024]{};
    void Load(bool startup, const std::string& name) {
        selected = launch = 0;
        auto instance = core::EngineInstanceNumber();
        request = Read<Logs>("Studio Debugger: read timing log", [startup, name, instance](Logs& result) {
            std::vector<fs::path> paths;
            if (!name.empty())
                paths.emplace_back(std::u8string(name.begin(), name.end()));
            else if (startup) {
                auto root = core::CurrentRunFileLocations().log_dir;
                paths.push_back(root / core::EngineInstanceLogName(instance));
                for (int i = 1; i <= 4; ++i)
                    paths.push_back(root / core::EngineInstanceOlderLogName(instance, i));
            }
            for (auto& path : paths) {
                std::error_code ec;
                if (!fs::is_regular_file(path, ec)) continue;
                std::ifstream input(path, std::ios::binary);
                constexpr size_t limit = 2 * 1024 * 1024;
                std::string text(limit + 1, '\0');
                input.read(text.data(), std::streamsize(text.size()));
                text.resize(size_t(input.gcount()));
                bool partial = text.size() > limit;
                if (partial) {
                    if (!startup) {
                        result.error = "Benchmark exceeds 2 MiB. Select one complete trial log.";
                        return;
                    }
                    auto end = text.rfind('\n', limit);
                    text.resize(end == text.npos ? 0 : end);
                }
                auto filename = path.filename().u8string();
                result.file.assign(filename.begin(), filename.end());
                if (startup) {
                    auto rows = Startup(text);
                    if (!rows.empty()) result.launches.push_back({result.file, std::move(rows), partial});
                } else {
                    result.bench = ParseBenchmark(text);
                    result.error = result.bench.error;
                }
            }
            if (startup && result.launches.empty())
                result.error = "No paired timestamps in the first 2 MiB. Choose an "
                               "engine log with debug logging enabled.";
            else if (result.file.empty())
                result.error = "The selected file could not be read.";
        });
    }
    void Show(bool startup, bool inspect) {
        if (!inspect) {
            if (Action("Open log", startup ? "Read studio framing and task "
                                             "timestamps from a local engine log"
                                           : "Choose one capture benchmark log with "
                                             "paired training trials")) {
                if (auto path = FileDialogs::OpenFile("Open timing log", {{"Timing logs", "log,txt"}}))
                    Load(startup, *path);
            }
            if (startup && Action("Recent launches",
                                  "Read this engine instance's current and four previous logs", true, true))
                Load(true, {});
            if (Action("Use path", "Paste a local log path without opening a file dialog", true, true))
                ImGui::OpenPopup("Timing log");
            if (ImGui::BeginPopup("Timing log")) {
                if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
                ImGui::SetNextItemWidth(std::min(430.f, ImGui::GetMainViewport()->Size.x - 90.f));
                bool enter = ImGui::InputTextWithHint("##file", "Full path to a log file", pathText,
                                                      sizeof(pathText), ImGuiInputTextFlags_EnterReturnsTrue);
                if ((Action("Read log", "Read a single log in the background", pathText[0] != 0) || enter) &&
                    pathText[0]) {
                    std::string name = pathText;
                    if (name.size() > 2 && name.front() == '"' && name.back() == '"')
                        name = name.substr(1, name.size() - 2);
                    Load(startup, name);
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
            if (startup && !request) Load(true, {});
        }
        if (!request) {
            if (inspect) {
                CardHeading("Trial details");
                Note("Select a trial to see both timings, evaluation, file work and stored bytes.");
                return;
            }
            Note("Compare training with capture off and on. Choose a benchmark log "
                 "with the same steps and identical final weights in each pair.");
            return;
        }
        if (request->pending) {
            Note("Reading timing evidence...");
            return;
        }
        const auto& data = request->data;
        if (!data.error.empty()) {
            Note(data.error);
            return;
        }
        if (startup) {
            if (data.launches.empty()) {
                Note("Launch evidence unavailable.");
                return;
            }
            if (!inspect) {
                ImGui::SetNextItemWidth(-1);
                if (ImGui::BeginCombo("##launch", data.launches[launch].file.c_str())) {
                    for (size_t i = 0; i < data.launches.size(); ++i)
                        if (ImGui::Selectable(data.launches[i].file.c_str(), launch == i)) {
                            launch = i;
                            selected = 0;
                        }
                    ImGui::EndCombo();
                }
            }
            auto& file = data.launches[launch];
            if (inspect) {
                auto& r = file.rows[selected];
                CardHeading(r.frame ? "Framing gap" : "Background task");
                ImGui::TextWrapped("%s", r.name.c_str());
                Stat("Elapsed", Time(double(r.ms)));
                Stat("From", r.from);
                Stat("To", r.to);
                Note("These are log timestamps. File access, logging and scheduling "
                     "may overlap. The gap cannot identify the cause of a freeze.");
                return;
            }
            Note("Time between log entries. Concurrent tasks can overlap. Select a "
                 "row for both timestamps.");
            if (file.partial) Note("Showing the first 2 MiB of this log.");
            double longest = 1;
            for (auto& r : file.rows)
                longest = std::max(longest, double(r.ms));
            for (size_t i = 0; i < file.rows.size(); ++i) {
                auto& r = file.rows[i];
                ImGui::PushID(int(i));
                auto label = Time(double(r.ms)) + "   " + r.from.substr(11);
                if (ImGui::Selectable(label.c_str(), selected == i)) selected = i;
                ImGui::TextWrapped("%s", r.name.c_str());
                Meter(float(r.ms / longest), r.frame ? DebuggerWarning() : DebuggerInfo());
                ImGui::PopID();
            }
            return;
        }
        auto& b = data.bench;
        if (b.trials.empty()) {
            Note("Capture evidence unavailable.");
            return;
        }
        if (inspect) {
            const auto& t = b.trials[selected];
            CardHeading("Paired trial");
            Stat("Trial", std::to_string(t.id));
            Stat("Training steps", std::to_string(t.steps));
            Stat("Capture off", Time(t.off));
            Stat("Capture on", Time(t.on));
            Stat("Change", Percent(t.Delta()));
            ImGui::Separator();
            Stat("Evaluation", Time(t.evaluation));
            Stat("File work", Time(t.files));
            Stat("Tensor reads", std::to_string(t.reads));
            Stat("Stored", std::to_string(t.stored) + " bytes");
            Note("Final weights matched. A paired change includes run-to-run "
                 "variation. File and evaluation time may overlap other work.");
            return;
        }
        ImGui::TextWrapped("%s", data.file.c_str());
        Note(b.device + "   " + b.fixture);
        Stat("Median paired change", Percent(b.median));
        Stat("Median off", Time(b.off));
        Stat("Median on", Time(b.on));
        double longest = 0;
        for (auto& t : b.trials)
            longest = std::max({longest, t.off, t.on});
        for (size_t i = 0; i < b.trials.size(); ++i) {
            auto& t = b.trials[i];
            ImGui::PushID(int(i));
            std::string label = "Trial " + std::to_string(t.id) + "    " + Percent(t.Delta());
            if (ImGui::Selectable(label.c_str(), selected == i)) selected = i;
            Stat("Off", Time(t.off));
            Meter(float(t.off / longest), DebuggerMuted());
            Stat("On", Time(t.on));
            Meter(float(t.on / longest), DebuggerInfo());
            ImGui::PopID();
        }
    }
};

struct Evidence {
    Trace trace;
    std::string device, status;
    uint64_t reads = 0, readBytes = 0, uploads = 0, uploadBytes = 0;
    void Assign(const TrainingTraceSummary& data) {
        trace = Collect(data);
        device = data.effective_backend + "   " + data.effective_device_name;
        status = data.status;
        reads = data.arrayfire_host_sync_count;
        readBytes = data.arrayfire_host_sync_bytes;
        uploads = data.host_upload_count;
        uploadBytes = data.host_upload_bytes;
    }
};
struct Source {
    std::string project, run;
    bool history = false;
    bool operator==(const Source&) const = default;
};

std::string Describe(const Event& e) {
    return e.key + "   " + e.label + "   " + (e.Timed() ? Time(e.ms) : "Marker");
}
void Details(const Event& e) {
    Note("Event " + e.key + "    " + (e.lane == Lane::Preparation ? "Preparation" : Context(e.sample)));
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerBright());
    ImGui::TextWrapped("%s", e.label.c_str());
    ImGui::PopStyleColor();
    if (e.Located()) Stat("Start", Decimal(e.Start(), 4) + " ms");
    if (e.lane == Lane::Preparation) Stat("Scope", "Run");
    if (e.end >= 0)
        Stat("End", Decimal(e.end, 4) + " ms");
    else
        Note("Event order only. No run clock was recorded.");
    if (e.Timed()) Stat("Host duration", Time(e.ms));
    Stat("Thread", e.thread.empty() ? "Unknown" : e.thread);
    if (e.lane == Lane::Read) {
        Stat("Read", std::to_string(e.bytes) + " bytes");
        Note(e.reason);
        Note("A host read is a marker. Its batch context is approximate and its "
             "duration is unknown.");
    } else if (e.lane == Lane::Fetch) {
        if (!e.loader) {
            Note("This request has no queue or worker sample.");
            return;
        }
        const auto& l = *e.loader;
        auto count = [](int n) { return n < 0 ? std::string("Unknown") : std::to_string(n); };
        ImGui::Separator();
        CardHeading("Consumer wait");
        Stat("Queue wait", Time(l.wait_ms));
        if (e.Timed() && l.wait_ms >= 0 && std::isfinite(l.wait_ms)) {
            const double share = l.wait_ms / e.ms;
            Stat("Share of fetch", Decimal(100 * share, 1) + "%");
            Meter(float(share), DebuggerWarning());
        }
        Stat("Queue at request", l.ready >= 0 && l.capacity > 0
                                     ? count(l.ready) + " / " + count(l.capacity) + " ready"
                                     : "Unobserved");
        if (l.ready == 0 && l.capacity > 0) Note("Queue was empty when requested.");
        Stat("Producer", Time(l.producer_ms));
        Stat("Conversion", Time(l.conversion_ms));
        Note("Producer work may overlap training. Wait is already included in "
             "fetch time.");
        ImGui::Separator();
        CardHeading("Data Loader");
        Stat("Requested workers", count(l.requested));
        Stat("Allowed", count(l.allowed));
        Stat("Helpers used", count(l.helpers));
        Stat("Prefetch setting", count(l.prefetch));
        if (l.resident)
            Note(l.prepared ? "Resident feature setup." : "Reused resident features.");
        else if (l.helpers > 0)
            Note("Parallel column gather.");
        else if (l.helpers == 0)
            Note("Inline gather.");
        if (l.parquet) Stat("Parquet columns", count(l.columns));
    } else
        Note("Host elapsed time can include dispatch or synchronization. Device "
             "kernel duration is unknown.");
}
} // namespace

struct StudioDebuggerPanel::StallsState {
    LogPage cost, startup;
    int inspectPage = 0;
    Source source;
    Evidence current;
    std::shared_ptr<Request<Evidence>> saved;
    std::shared_ptr<Request<StudioRecording>> graph;
    uint64_t revision = 0, checkedRevision = 0;
    int checkedNode = -1;
    StudioMatch match;
    const StudioRecording* checkedGraph = nullptr;
    bool assigned = false;
    std::string key, zoom;
    std::vector<int> path;
    Filter filter;
    char search[96]{};
    char lookup[96]{};
    std::vector<std::string> group;
    bool openGroup = false;
    void Pick(const Event* item) {
        if (!item) return;
        key = item->key;
        path.clear();
        zoom.clear();
    }
    void Clear() {
        filter = {};
        search[0] = 0;
        zoom.clear();
    }
    void Reset(Source next) {
        source = std::move(next);
        current = {};
        saved.reset();
        graph.reset();
        assigned = false;
        key.clear();
        checkedNode = -1;
        checkedGraph = nullptr;
        match = {};
        path.clear();
        group.clear();
        openGroup = false;
        Clear();
    }
    void Scope(const Trace& trace) {
        int index = -1;
        if (filter.sample) {
            auto it = std::find(trace.samples.begin(), trace.samples.end(), *filter.sample);
            index = int(it - trace.samples.begin());
        }
        auto choose = [&](int i) {
            if (i < 0)
                filter.sample.reset();
            else
                filter.sample = trace.samples[i];
            zoom.clear();
        };
        const int count = int(trace.samples.size());
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float width = ImGui::GetContentRegionAvail().x;
        const float arrows = ui::ButtonWidth(ICON_FA_CHEVRON_LEFT, ui::ButtonSize::Small) +
                             ui::ButtonWidth(ICON_FA_CHEVRON_RIGHT, ui::ButtonSize::Small) + 2 * gap;
        const bool inlineArrows = width - arrows > ImGui::CalcTextSize("Epoch 123   Batch 1234").x + 30;
        if (inlineArrows) {
            if (Action(ICON_FA_CHEVRON_LEFT, "Previous retained sample", index >= 0)) choose(index - 1);
            ImGui::SameLine();
        }
        ImGui::SetNextItemWidth(inlineArrows ? width - arrows : -1.f);
        auto label = filter.sample ? Context(*filter.sample) : "All samples";
        if (ImGui::BeginCombo("##sample", label.c_str())) {
            for (int i = -1; i < count; ++i) {
                if (ImGui::Selectable(i < 0 ? "All samples" : Context(trace.samples[i]).c_str(), i == index))
                    choose(i);
                if (i == index) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        if (!inlineArrows && Action(ICON_FA_CHEVRON_LEFT, "Previous retained sample", index >= 0))
            choose(index - 1);
        if (Action(ICON_FA_CHEVRON_RIGHT, "Next retained sample", index + 1 < count, true)) choose(index + 1);
        if (ImGui::GetContentRegionAvail().x > 465.f)
            ImGui::SetNextItemWidth(173);
        else
            ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##lane", Name(filter.lane))) {
            for (int i = int(Lane::Count); i >= 0; --i)
                if (ImGui::Selectable(Name(Lane(i)), Lane(i) == filter.lane)) {
                    filter.lane = Lane(i);
                    zoom.clear();
                }
            ImGui::EndCombo();
        }
        SameLineIfFits(160);
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::InputTextWithHint("##query", "Event ID, stage or thread", search, sizeof(search))) {
            filter.query = search;
            zoom.clear();
        }
        if (ImGui::Checkbox("Timed only", &filter.timed)) zoom.clear();
        if (Action("Clear", "Show all retained events and reset zoom", true, true)) Clear();
    }
    void Picker(const Trace& trace) {
        if (openGroup) {
            ImGui::OpenPopup("Choose event");
            openGroup = false;
            lookup[0] = 0;
        }
        ImGui::SetNextWindowSize({std::min(410.f, std::max(240.f, ImGui::GetWindowWidth() - 8)), 320});
        if (ImGui::BeginPopup("Choose event")) {
            if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
            ImGui::SetNextItemWidth(-1);
            bool enter = ImGui::InputTextWithHint("##pick", "Search this group by ID or operation", lookup,
                                                  sizeof(lookup), ImGuiInputTextFlags_EnterReturnsTrue);
            const Event* first = nullptr;
            for (auto& id : group) {
                auto* e = trace.Find(id);
                if (!e) continue;
                auto name = Describe(*e);
                if (lookup[0] && !ContainsIgnoreCase(name, lookup)) continue;
                if (!first) first = e;
                ImGui::PushID(id.c_str());
                if (ImGui::Selectable(id.c_str(), id == key)) {
                    Pick(e);
                    ImGui::CloseCurrentPopup();
                }
                ImGui::TextWrapped("%s", e->label.c_str());
                Note(Context(e->sample) +
                     (e->end >= 0 ? "   " + Decimal(e->end, 4) + " ms" : "   Order only"));
                ImGui::PopID();
            }
            if (!first) Note("No retained matches.");
            if (first && enter) {
                Pick(first);
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
    void Plot(const Trace& trace, const Window& w) {
        const auto* z = trace.Find(zoom);
        const bool focused = z && z->Located() && !w.ordered;
        const double lo = focused ? z->Start() : w.begin, hi = focused ? z->end : w.end;
        Note(w.ordered ? "Event order   /   No shared clock"
                       : Time(lo) + "   to   " + Time(hi) + "   /   Run clock");
        const float width = ImGui::GetContentRegionAvail().x;
        const float gutter = ImGui::CalcTextSize("Preparation").x + 12;
        const bool stack = width < gutter + 155;
        const float lineStart = ImGui::GetCursorPosX();
        const float valueWidth = width >= 430.f ? ImGui::CalcTextSize("1000.0000 ms").x + 20.f : 0.f;
        const float span = std::max(1.f, width - (stack ? 0 : gutter) - valueWidth - 2);
        const float h = std::max(27.f, ImGui::GetFrameHeight());
        for (int i = 0; i < int(Lane::Count); ++i) {
            auto lane = Lane(i);
            auto targets = Targets(w, lane, span, focused ? z : nullptr);
            if (targets.empty()) continue;
            ImGui::PushID(i);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(Name(lane));
            if (!stack) ImGui::SameLine(lineStart + gutter);
            auto origin = ImGui::GetCursorScreenPos();
            auto* draw = ImGui::GetWindowDrawList();
            auto point = [&](float x, float y) { return ImVec2(origin.x + x, origin.y + y); };
            draw->AddRectFilled(origin, point(span, h), DebuggerU32(DebuggerMuted(), .08f), 4);
            for (int k = 1; k < 4; ++k)
                draw->AddLine(point(span * k / 4, 0), point(span * k / 4, h),
                              DebuggerU32(DebuggerMuted(), .22f));
            ImGui::Dummy({span, h});
            auto after = ImGui::GetCursorScreenPos();
            if (valueWidth) {
                size_t count = 0;
                for (auto& t : targets)
                    count += t.items.size();
                auto* one = targets.front().items.front();
                auto value = count > 1      ? std::to_string(count) + " events"
                             : one->Timed() ? Time(one->ms)
                                            : "Marker";
                draw->AddText(point(span + valueWidth - ImGui::CalcTextSize(value.c_str()).x,
                                    (h - ImGui::GetTextLineHeight()) / 2),
                              DebuggerU32(DebuggerText()), value.c_str());
            }
            for (auto& t : targets) {
                auto* first = t.items.front();
                ImGui::SetCursorScreenPos(point(t.left, 0));
                ImGui::PushID(first->key.c_str());
                if (ImGui::InvisibleButton("##hit", {std::max(1.f, t.right - t.left), h})) {
                    if (t.items.size() == 1)
                        Pick(first);
                    else {
                        group.clear();
                        for (auto* e : t.items)
                            group.push_back(e->key);
                        openGroup = true;
                    }
                }
                bool hovered = ImGui::IsItemHovered();
                bool selected = false;
                auto color = lane == Lane::Fetch                             ? DebuggerWarning()
                             : lane == Lane::Read                            ? DebuggerMuted()
                             : lane == Lane::Forward || lane == Lane::Update ? DebuggerSuccess()
                                                                             : DebuggerInfo();
                for (auto* e : t.items) {
                    selected |= e->key == key;
                    if (w.ordered) continue;
                    auto px = [&](double ms) {
                        return span * float(std::clamp((ms - lo) / (hi - lo), 0., 1.));
                    };
                    float a = px(e->Located() ? e->Start() : e->end), b = px(e->end);
                    if (b - a < 1)
                        draw->AddLine(point(b, 5), point(b, h - 5), DebuggerU32(color), 2);
                    else
                        draw->AddRectFilled(point(a, 6), point(b, h - 6), DebuggerU32(color, .85f), 2);
                }
                if (w.ordered || hovered || selected || t.items.size() > 1)
                    draw->AddRectFilled(point(t.left, 1), point(t.right, h - 1),
                                        DebuggerU32(color, hovered ? .42f : .2f), 4);
                if (selected)
                    draw->AddRect(point(t.left, 1), point(t.right, h - 1), DebuggerU32(DebuggerBright()), 4);
                if (t.items.size() > 1) {
                    auto count = std::to_string(t.items.size());
                    auto size = ImGui::CalcTextSize(count.c_str());
                    const float mid = (t.left + t.right) / 2;
                    draw->AddRectFilled(point(mid - size.x / 2 - 3, 3), point(mid + size.x / 2 + 3, h - 3),
                                        DebuggerU32(DebuggerPanelBg()), 3);
                    draw->AddText(point((t.left + t.right - size.x) / 2, (h - size.y) / 2),
                                  DebuggerU32(DebuggerBright()), count.c_str());
                }
                if (hovered) {
                    if (t.items.size() > 1)
                        ImGui::SetTooltip("Choose one of %zu nearby events", t.items.size());
                    else
                        ImGui::SetTooltip("%s\n%s", Describe(*first).c_str(), Context(first->sample).c_str());
                }
                ImGui::PopID();
            }
            ImGui::SetCursorScreenPos(after);
            ImGui::PopID();
        }
        Picker(trace);
    }
    void Timeline(const Evidence& data) {
        const auto& trace = data.trace;
        Scope(trace);
        auto w = Select(trace, filter);
        if (key.empty())
            Pick(w.waited && w.waited->loader->wait_ms > 0 ? w.waited
                 : w.longest                               ? w.longest
                 : w.rows.empty()                          ? nullptr
                                                           : w.rows.front());
        const auto* selected = trace.Find(key);
        auto it = std::find(w.rows.begin(), w.rows.end(), selected);
        const bool visible = it != w.rows.end();
        if (!visible && !key.empty()) {
            Note(key + (selected ? " is outside the filter." : " expired from retained history."));
            if (selected && Action("Reveal selection", "Clear filters and show the event")) Clear();
        }
        if (w.rows.empty()) {
            Note("No matching events. Try clearing the filters.");
            return;
        }
        if (Action("Prev", "Previous visible event", visible && it != w.rows.begin())) Pick(*std::prev(it));
        if (Action("Next", "Next visible event", visible && std::next(it) != w.rows.end(), true))
            Pick(*std::next(it));
        if (Action("Latest", "Last visible event", true, true)) Pick(w.rows.back());
        if (Action(zoom.empty() ? "Zoom" : "Reset zoom", "Zoom the lanes to the selected measured interval",
                   !zoom.empty() || (visible && selected->Located() && !w.ordered), true))
            zoom = zoom.empty() ? key : "";
        if (selected && Action(filter.sample            ? "All samples"
                               : selected->sample.batch ? "This batch"
                                                        : "Preparation",
                               "Switch between this event's context and all retained samples", true, true)) {
            bool all = filter.sample.has_value();
            Clear();
            if (!all) filter.sample = selected->sample;
        }
        ImGui::Separator();
        if (w.waited) {
            Stat("Longest queue wait", Time(w.waited->loader->wait_ms));
            SameLineIfFits(90);
            if (ui::LinkButton(("Fetch " + w.waited->key).c_str())) Pick(w.waited);
        }
        if (w.longest) {
            Stat("Longest host stage", Time(w.longest->ms));
            SameLineIfFits(105);
            if (ui::LinkButton(
                    (std::string(Name(w.longest->lane)) + " " + w.longest->key + "##longest").c_str()))
                Pick(w.longest);
        }
        if (!w.ordered) {
            Stat("Covered / span", Time(w.covered) + " / " + Time(w.end - w.begin));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Union of visible host intervals. Gaps have no known cause.");
        }
        Plot(trace, w);
        Note("Host time only. Blank space has no assigned cause. Select a numbered group to inspect its "
             "events.");
        ImGui::Separator();
        ImGui::TextColored(DebuggerMuted(), "%zu of %zu retained events", w.rows.size(), trace.events.size());
        if (ImGui::GetContentRegionAvail().x >= 550.f &&
            ImGui::BeginTable("##retained", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthFixed, 58);
            ImGui::TableSetupColumn("Stage or operation", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Epoch / batch", ImGuiTableColumnFlags_WidthFixed, 100);
            ImGui::TableSetupColumn("Host time", ImGuiTableColumnFlags_WidthFixed, 88);
            ImGui::TableSetupColumn("End (ms)", ImGuiTableColumnFlags_WidthFixed, 98);
            ImGui::TableHeadersRow();
            ImGuiListClipper rows;
            rows.Begin(int(w.rows.size()));
            while (rows.Step())
                for (int i = rows.DisplayStart; i < rows.DisplayEnd; ++i) {
                    auto& e = *w.rows[i];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    if (ImGui::Selectable(e.key.c_str(), key == e.key, ImGuiSelectableFlags_SpanAllColumns))
                        Pick(&e);
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("%s\n%s", Describe(e).c_str(), e.thread.c_str());
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(e.label.c_str());
                    ImGui::TableNextColumn();
                    if (e.lane == Lane::Preparation)
                        ImGui::TextUnformatted("Run");
                    else
                        ImGui::Text("%d / %d", e.sample.epoch, e.sample.batch);
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(e.Timed() ? Time(e.ms).c_str() : "Marker");
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(e.end >= 0 ? Decimal(e.end, 4).c_str() : "Order only");
                }
            ImGui::EndTable();
            return;
        }
        const float row = ImGui::GetTextLineHeightWithSpacing() * 2 + 6;
        ImGuiListClipper clip;
        clip.Begin(int(w.rows.size()), row);
        while (clip.Step())
            for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                auto* e = w.rows[i];
                ImGui::PushID(e->key.c_str());
                const float top = ImGui::GetCursorPosY();
                auto label = e->key + "   " + Name(e->lane) + (e->Timed() ? "   " + Time(e->ms) : "");
                if (ImGui::Selectable(label.c_str(), key == e->key)) Pick(e);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("%s\n%s", Describe(*e).c_str(), e->thread.c_str());
                auto context = Context(e->sample);
                ImGui::TextColored(DebuggerMuted(), "%s", context.c_str());
                ImGui::SetCursorPosY(top + row - ImGui::GetStyle().ItemSpacing.y);
                ImGui::Dummy({0, 0});
                ImGui::PopID();
            }
    }
};

void StudioDebuggerPanel::RenderStalls(bool inspector) {
    if (!stalls_) stalls_ = std::make_shared<StallsState>();
    auto& s = *stalls_;
    ImGui::PushID(timeline_page_);
    const bool local = !inspector && !inspector_beside_workspace_;
    if (inspector_beside_workspace_) s.inspectPage = 0;
    bool details = inspector || (local && s.inspectPage == timeline_page_);
    if (local) {
        auto back = timeline_page_ == 1   ? "Back to timeline"
                    : timeline_page_ == 2 ? "Back to trials"
                                          : "Back to launches";
        if (Action(details ? back : "Inspect", details ? "Keep the selection and return to the list"
                                                       : "Show details for the current selection")) {
            details = !details;
            s.inspectPage = details ? timeline_page_ : 0;
        }
    }
    ImGui::BeginChild(details ? "##details" : "##list",
                      {0, std::max(175.f, ImGui::GetContentRegionAvail().y)}, false);
    auto render = [&]() {
        if (timeline_page_ > 1) {
            (timeline_page_ == 2 ? s.cost : s.startup).Show(timeline_page_ == 3, details);
            return;
        }
        const auto& current = session_.training_trace;
        bool history = !shown_training_run_.empty();
        Source source{StudioProjectKey(ProjectManager::Instance().GetProjectRoot()),
                      history ? shown_training_run_ : current.run_id, history};
        if (s.source != source) s.Reset(source);
        if (source.run.empty()) {
            if (details) {
                CardHeading("Event details");
                Note("Select a retained stage to inspect its host time, queue or graph links.");
                return;
            }
            CardHeading("No training trace");
            Note("Start training or select a training recording in Overview > Runs. "
                 "Use Runtime Trace to inspect the latest trace.");
            return;
        }
        if (history && !shown_training_read_) {
            Note("Reading training history...");
            return;
        }
        const bool direct = current.run_id == source.run;
        if (!direct && !s.saved) {
            s.saved =
                Read<Evidence>("Studio Debugger: match training trace", [id = source.run](Evidence& out) {
                    if (auto t = TrainingTraceCollector::LoadLastTrace(); t && t->run_id == id)
                        out.Assign(*t);
                });
        }
        if (!details) {
            Note(std::string(history                              ? "Selected recording   "
                             : session_.training_trace_historical ? "Recorded trace   "
                                                                  : "Training trace   ") +
                 source.run);
        }
        if (!direct && s.saved->pending) {
            Note("Checking the retained trace for this run...");
            return;
        }
        if (direct && (!s.assigned || s.revision != training_trace_revision_)) {
            s.current.Assign(current);
            s.assigned = true;
            s.revision = training_trace_revision_;
        }
        auto& data = direct ? s.current : s.saved->data;
        auto& trace = data.trace;
        if (trace.events.empty()) {
            if (!direct) {
                CardHeading("No matching events");
                Note("The latest trace does not contain retained events for this "
                     "recording. Layer snapshots can still be reviewed in Model.");
                if (!details && Action("Retry", "Check the retained training trace again")) s.saved.reset();
            } else
                Note("Waiting for retained preparation, fetch or batch events. Some "
                     "recordings only contain summary totals.");
            return;
        }
        if (!details) {
            Note(data.status + "   " + data.device);
            s.Timeline(data);
            return;
        }
        auto* item = trace.Find(s.key);
        if (!item) {
            Note(s.key.empty() ? "Select a fetch, stage or marker in the timeline."
                               : s.key + " is no longer retained.");
            return;
        }
        const auto& e = *item;
        Details(e);
        if (direct && e.key.starts_with("#")) {
            auto id = source.run + "/" + e.key.substr(1);
            auto present = [&](auto& events) {
                return std::any_of(events.begin(), events.end(),
                                   [&](auto& row) { return row.sequence && EventKey(row) == id; });
            };
            bool fetch = e.lane == Lane::Fetch && present(current.loader_events);
            if ((fetch || present(current.recent_events)) &&
                Action("Open in Events", "Select this exact event in the thread timeline")) {
                selected_runtime_event_key_ = id;
                event_scope_ = 0;
                event_batch_ = 0;
                event_filter_[0] = 0;
                timed_only_ = false;
                timeline_zoom_.reset();
                timeline_page_ = 0;
                s.inspectPage = 0;
                compact_pane_ = CompactPane::Workspace;
            }
            if (fetch && Action("Data Loader", "Open this retained request in Data Loader", true, true)) {
                loader_key_ = id;
                section_view_[int(active_section_)] = 8;
                compact_pane_ = CompactPane::Workspace;
                s.inspectPage = 0;
            }
        }
        if (e.node >= 0) {
            ImGui::Separator();
            CardHeading("Browse graph");
            const StudioRecording* recorded = nullptr;
            if (history)
                recorded = &Recording();
            else if (live_ && live_->Read().run == source.run)
                recorded = &live_->Marker().graph;
            else {
                if (!s.graph)
                    s.graph = Read<StudioRecording>(
                        "Studio Debugger: read timing graph", [run = source.run](StudioRecording& graph) {
                            if (auto record = LoadTrainingRunRecord(run, CaptureRead::History);
                                record && record->run_id == run)
                                graph = StudioRecording::Decode(record->studio_graph);
                        });
                if (!s.graph->pending) recorded = &s.graph->data;
            }
            Stat("Event owner", "#" + std::to_string(e.node));
            if (!recorded || !recorded->Find(e.node)) {
                Note(!recorded ? "Reading the recorded graph..."
                               : "No graph link was retained for this owner.");
            } else {
                const auto& graph = *recorded;
                int at = s.path.empty() ? e.node : s.path.back();
                auto* node = graph.Find(at);
                if (!node) {
                    s.path.clear();
                    return;
                }
                ImGui::TextWrapped("%s   #%d", node->name.c_str(), at);
                const auto revision = live_compile_ ? live_compile_->GraphRevision() : 0;
                auto validate = [&] {
                    s.match = {};
                    if (current_graph && focus_node_callback_ && source.project == graph.project)
                        s.match = MatchStudioGraph(graph, current_graph(), at);
                    s.checkedRevision = revision;
                    s.checkedNode = at;
                    s.checkedGraph = recorded;
                };
                if (!live_compile_ || s.checkedNode != at || s.checkedRevision != revision ||
                    s.checkedGraph != recorded)
                    validate();
                const auto& match = s.match;
                if (Action("Show on canvas", "Requires a matching project, revision and node pins",
                           match.allowed)) {
                    validate();
                    if (match.allowed) focus_node_callback_(at);
                }
                if (!match.allowed)
                    Note(match.reason.empty() ? "Canvas unavailable for this project." : match.reason);
                if (Action("Back", "Previous node without changing the event", !s.path.empty()))
                    s.path.pop_back();
                if (Action("Owner", "Return to the recorded event owner", !s.path.empty(), true))
                    s.path.clear();
                if (match.allowed) {
                    std::set<std::pair<int, int>> links;
                    for (auto& edge : graph.edges) {
                        if (edge[0] == at) links.emplace(1, edge[2]);
                        if (edge[2] == at) links.emplace(0, edge[0]);
                    }
                    for (auto [out, id] : links) {
                        auto* other = graph.Find(id);
                        if (!other) continue;
                        auto label = std::string(out ? "To   #" : "From   #") + std::to_string(id);
                        if (ui::LinkButton(label.c_str())) {
                            if (s.path.size() == 64) s.path.erase(s.path.begin());
                            s.path.push_back(id);
                        }
                        SameLineIfFits(ImGui::CalcTextSize(other->name.c_str()).x);
                        ImGui::TextWrapped("%s", other->name.c_str());
                    }
                }
            }
        }
        ImGui::Separator();
        CardHeading("Same context");
        std::map<std::string, std::vector<const Event*>> operations;
        std::vector<const Event*> peers;
        for (auto& other : trace.events) {
            if (other.sample != e.sample || other.key == e.key) continue;
            if (other.lane == Lane::Read)
                operations[other.label].push_back(&other);
            else
                peers.push_back(&other);
        }
        if (peers.empty() && operations.empty()) Note("No other retained events in this context.");
        for (auto* other : peers) {
            if (ui::LinkButton(other->key.c_str())) {
                s.Clear();
                s.Pick(other);
            }
            auto label = std::string(Name(other->lane)) + (other->Timed() ? "   " + Time(other->ms) : "");
            SameLineIfFits(ImGui::CalcTextSize(label.c_str()).x);
            ImGui::TextWrapped("%s", label.c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", Describe(*other).c_str());
        }
        ImGui::Separator();
        if (!operations.empty()) {
            CardHeading("Nearby host reads");
            Note("Approximate batch context. Expand an operation for exact IDs.");
            for (auto& [operation, entries] : operations) {
                ImGui::PushID(operation.c_str());
                bool expanded = ImGui::TreeNode("##reads", "%zu %s", entries.size(),
                                                entries.size() == 1 ? "read" : "reads");
                SameLineIfFits(ImGui::CalcTextSize(operation.c_str()).x);
                ImGui::TextWrapped("%s", operation.c_str());
                if (expanded) {
                    for (auto* r : entries) {
                        if (ui::LinkButton(r->key.c_str())) {
                            s.Clear();
                            s.Pick(r);
                        }
                        SameLineIfFits(120);
                        ImGui::TextWrapped("%s", Time(r->end).c_str());
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::Separator();
        }
        CardHeading("Whole run");
        Stat("Host reads",
             std::to_string(data.reads) + "   /   " + std::to_string(data.readBytes) + " bytes");
        Stat("Uploads",
             std::to_string(data.uploads) + "   /   " + std::to_string(data.uploadBytes) + " bytes");
        Note("Totals can include events outside the retained window.");
    };
    render();
    ImGui::EndChild();
    ImGui::PopID();
}
} // namespace cyxwiz
