#include "studio_stalls_presentation.h"
#include "training_trace_collector.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <sstream>

namespace cyxwiz::stalls {
const char* Name(Lane lane) {
    constexpr const char* labels[] = {"Preparation", "Fetch",    "Forward",   "Loss",      "Backward",
                                      "Update",      "Callback", "Host read", "All stages"};
    return labels[static_cast<int>(lane)];
}

static Lane Classify(const TrainingTraceEvent& e) {
    if (e.batch < 1) return Lane::Count;
    if (e.stage == "GetNextBatch") return Lane::Fetch;
    if (e.stage == "Forward") return Lane::Forward;
    if (e.stage == "ComputeLoss") return Lane::Loss;
    if (e.stage == "Backward") return Lane::Backward;
    if (e.stage == "UpdateParameters") return Lane::Update;
    if (e.stage == "BatchCallback") return Lane::Callback;
    if (e.stage == "ArrayFire.HostSync") return Lane::Read;
    return Lane::Count;
}

const Event* Trace::Find(std::string_view key) const {
    for (auto& e : events)
        if (e.key == key) return &e;
    return nullptr;
}

size_t Trace::Storage() const {
    size_t n = sizeof(*this) + events.capacity() * sizeof(Event) + samples.capacity() * sizeof(Sample);
    for (auto& e : events)
        for (const auto* s : {&e.label, &e.key, &e.thread, &e.reason})
            if (s->capacity() > std::string{}.capacity()) n += s->capacity() + 1;
    return n;
}

Trace Collect(const TrainingTraceSummary& trace) {
    Trace out;
    if (trace.run_id.empty()) return out;
    // A loader request or a preparation stage may also be in the recent ring.
    // Keep the dedicated record. An ordinal is only meaningful in its own legacy
    // list.
    out.events.reserve(trace.recent_events.size() + trace.loader_events.size() +
                       trace.materialization_events.size());
    std::set<uint64_t> seen;
    std::set<std::pair<int, int>> samples;
    auto add = [&](const auto& rows, Lane source, const char* prefix) {
        size_t index = 0;
        for (const auto& e : rows) {
            ++index;
            if (!e.run_id.empty() && e.run_id != trace.run_id) continue;
            const auto lane = source == Lane::Count ? Classify(e) : source;
            if (lane == Lane::Count) continue;
            if (e.sequence && !seen.insert(e.sequence).second) continue;
            auto& item = out.events.emplace_back();
            item.key = e.sequence ? "#" + std::to_string(e.sequence) : prefix + std::to_string(index);
            item.label = lane == Lane::Read && !e.arrayfire_host_sync_operation.empty()
                             ? e.arrayfire_host_sync_operation
                             : e.stage;
            item.thread = e.thread_id;
            item.reason = e.arrayfire_host_sync_reason;
            item.lane = lane;
            if (lane != Lane::Preparation) item.sample = {e.epoch, e.batch};
            samples.emplace(item.sample.epoch, item.sample.batch);
            if (std::isfinite(e.run_ms) && e.run_ms >= 0) item.end = e.run_ms;
            if (lane != Lane::Read && std::isfinite(e.duration_ms) && e.duration_ms > 0)
                item.ms = e.duration_ms;
            item.node = e.loader ? e.loader->node : e.node_id;
            item.loader = e.loader;
            item.bytes = e.arrayfire_host_sync_bytes;
        }
    };
    add(trace.materialization_events, Lane::Preparation, "P");
    add(trace.loader_events, Lane::Fetch, "L");
    add(trace.recent_events, Lane::Count, "E");
    for (auto [epoch, batch] : samples)
        out.samples.push_back({epoch, batch});
    std::stable_sort(out.events.begin(), out.events.end(), [](auto& a, auto& b) {
        if (a.key.front() != '#' || b.key.front() != '#') return a.key.front() == '#';
        return a.key.size() != b.key.size() ? a.key.size() < b.key.size() : a.key < b.key;
    });
    return out;
}

static bool Matches(std::string_view s, std::string_view q) {
    return std::search(s.begin(), s.end(), q.begin(), q.end(), [](unsigned char a, unsigned char b) {
               return std::tolower(a) == std::tolower(b);
           }) != s.end();
}

Window Select(const Trace& trace, const Filter& f) {
    Window w;
    std::vector<std::pair<double, double>> spans;
    for (auto& e : trace.events) {
        if (f.sample && *f.sample != e.sample) continue;
        if (f.lane != Lane::Count && f.lane != e.lane) continue;
        if (f.timed && !e.Timed()) continue;
        if (!f.query.empty() && !Matches(e.key, f.query) && !Matches(e.label, f.query) &&
            !Matches(e.thread, f.query) && !Matches(e.reason, f.query) && !Matches(Name(e.lane), f.query))
            continue;
        w.rows.push_back(&e);
        if (e.Timed() && (!w.longest || w.longest->ms < e.ms)) w.longest = &e;
        if (e.loader && std::isfinite(e.loader->wait_ms) && e.loader->wait_ms >= 0 &&
            (!w.waited || e.loader->wait_ms > w.waited->loader->wait_ms))
            w.waited = &e;
        if (e.end < 0) {
            w.ordered = true;
            continue;
        }
        const double start = e.Located() ? e.Start() : e.end;
        if (w.begin < 0 || start < w.begin) w.begin = start;
        w.end = std::max(w.end, e.end);
        if (e.Located()) spans.emplace_back(start, e.end);
    }
    // Merge nested or concurrent host spans. Uncovered time has no known cause.
    std::sort(spans.begin(), spans.end());
    double until = 0;
    for (auto [start, end] : spans) {
        w.covered += std::max(0., end - std::max(start, until));
        until = std::max(until, end);
    }
    if (w.begin >= w.end) w.ordered = true;
    return w;
}

std::vector<Target> Targets(const Window& w, Lane lane, float width, const Event* zoom) {
    std::vector<Target> targets;
    if (width <= 0) return targets;
    const float size = std::min(26.f, width);
    const bool zoomed = zoom && zoom->Located() && !w.ordered;
    const double lo = zoomed ? zoom->Start() : w.begin, hi = zoomed ? zoom->end : w.end;
    size_t i = 0;
    for (auto* e : w.rows) {
        ++i;
        if (e->lane != lane) continue;
        double a = e->Located() ? e->Start() : e->end;
        if (!w.ordered && (a > hi || e->end < lo)) continue;
        const float x =
            w.ordered ? width * (float(i) - .5f) / float(w.rows.size()) : width * float((a - lo) / (hi - lo));
        const float y = w.ordered ? x : width * float((e->end - lo) / (hi - lo));
        const float left = std::clamp(std::min(x, (x + y - size) / 2), 0.f, width - size);
        targets.push_back({left, std::clamp(std::max(left + size, y), left, width), {e}});
    }
    std::sort(targets.begin(), targets.end(), [](auto& a, auto& b) { return a.left < b.left; });
    std::vector<Target> result;
    for (auto& t : targets) {
        if (result.empty() || result.back().right <= t.left)
            result.push_back(std::move(t));
        else {
            result.back().right = std::max(result.back().right, t.right);
            result.back().items.push_back(t.items.front());
        }
    }
    return result;
}

namespace {
template <class T> bool Number(std::string_view s, T& out) {
    if (s.empty()) return false;
    auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && std::isfinite(double(out)) && out >= 0;
}
double Median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2;
}
template <class F> bool Lines(std::string_view text, F read) {
    while (!text.empty()) {
        auto pos = text.find('\n');
        auto line = text.substr(0, pos);
        if (line.ends_with('\r')) line.remove_suffix(1);
        if (line.size() <= 8192 && !read(line)) return false;
        if (pos == text.npos) break;
        text.remove_prefix(pos + 1);
    }
    return true;
}
} // namespace

Benchmark ParseBenchmark(std::string_view text) {
    Benchmark b;
    std::set<int> ids;
    std::vector<double> off, on, delta;
    const bool valid = Lines(text, [&](std::string_view line) {
        if (line.starts_with("training device: ") && !line.starts_with("training device: every run")) {
            if (!b.device.empty() && b.device != line.substr(17)) return false;
            b.device = line.substr(17);
        }
        if (line.starts_with("capture_fixture ")) {
            if (!b.fixture.empty()) return false;
            b.fixture = line.substr(16);
        }
        if (!line.starts_with("capture_pair ")) return true;
        if (b.fixture.empty() || b.trials.size() >= 128) return false;
        std::istringstream in{std::string(line)};
        Trial t;
        std::string field;
        if (!(in >> field >> t.id) || t.id < 1 || !ids.insert(t.id).second) return false;
        std::map<std::string, std::string> m;
        while (in >> field) {
            auto eq = field.find('=');
            if (eq == field.npos || !m.emplace(field.substr(0, eq), field.substr(eq + 1)).second)
                return false;
        }
        if (m["weights"] != "identical" || !Number(m["off_ms"], t.off) || !Number(m["on_ms"], t.on) ||
            t.off <= 0 || t.on <= 0 || !std::isfinite(t.Delta()) ||
            !Number(m["evaluation_ms"], t.evaluation) || !Number(m["files_ms"], t.files) ||
            !Number(m["stored"], t.stored) || !Number(m["steps"], t.steps) || !t.steps ||
            (!b.trials.empty() && t.steps != b.trials.front().steps) || !Number(m["tensor_reads"], t.reads))
            return false;
        off.push_back(t.off);
        on.push_back(t.on);
        delta.push_back(t.Delta());
        b.trials.push_back(t);
        return true;
    });
    if (!valid) {
        b.trials.clear();
        b.error = "Mixed, incomplete or unmatched trials. Load one benchmark with "
                  "identical weights and equal steps.";
    } else if (b.trials.empty())
        b.error = "No valid capture pairs. Use a single benchmark log with "
                  "matching weights.";
    else {
        b.median = Median(delta);
        b.off = Median(off);
        b.on = Median(on);
    }
    return b;
}

namespace {
std::optional<int64_t> Stamp(std::string_view s) {
    if (s.size() < 25 || s[0] != '[' || s[11] != ' ' || s[24] != ']') return {};
    int y, m, d, h, min, sec, ms;
    if (!Number(s.substr(1, 4), y) || !Number(s.substr(6, 2), m) || !Number(s.substr(9, 2), d) ||
        !Number(s.substr(12, 2), h) || !Number(s.substr(15, 2), min) || !Number(s.substr(18, 2), sec) ||
        !Number(s.substr(21, 3), ms) || h > 23 || min > 59 || sec > 59)
        return {};
    using namespace std::chrono;
    auto date = year(y) / m / d;
    if (!date.ok()) return {};
    return duration_cast<milliseconds>(sys_days(date).time_since_epoch()).count() +
           ((h * 60 + min) * 60 + sec) * 1000 + ms;
}
} // namespace
std::vector<Interval> Startup(std::string_view text) {
    std::vector<Interval> rows;
    struct Start {
        int64_t ms;
        std::string stamp, name;
    };
    std::map<std::string, Start> tasks;
    std::optional<Start> bar;
    Lines(text, [&](std::string_view line) {
        // A load triggered by the first training command is not launch work.
        if (line.find("NodeEditor: Starting training from graph") != line.npos) return false;
        auto stamp = Stamp(line);
        if (!stamp) return true;
        auto time = std::string(line.substr(1, 23));
        auto finish = [&](const Start& start, bool frame) {
            if (*stamp >= start.ms) rows.push_back({start.name, start.stamp, time, *stamp - start.ms, frame});
        };
        auto pos = line.find("Studio bar: ");
        if (pos != line.npos) {
            auto width = line.substr(pos + 12);
            width = width.substr(0, width.find(" px"));
            int px;
            if (Number(width, px))
                bar = Start{*stamp, time, "Studio bar " + std::to_string(px) + " px to frame"};
        } else if (bar && line.find("Framed all ") != line.npos) {
            finish(*bar, true);
            bar.reset();
        } else {
            pos = line.find("Starting task '");
            bool start = pos != line.npos;
            if (!start) pos = line.find("Task '");
            if (pos == line.npos) return true;
            auto value = line.substr(pos + (start ? 15 : 6));
            auto id = value.find("' (ID: ");
            auto close = value.find(')');
            if (id == value.npos || close == value.npos || close < id + 7 || close > 220) return true;
            auto key = std::string(value.substr(0, close + 1));
            if (start && tasks.size() < 256)
                tasks[key] = {*stamp, time, std::string(value.substr(0, id))};
            else if (!start && value.substr(close + 1).starts_with(" completed:")) {
                if (auto it = tasks.find(key); it != tasks.end()) {
                    finish(it->second, false);
                    tasks.erase(it);
                }
            }
        }
        return rows.size() < 128;
    });
    return rows;
}
} // namespace cyxwiz::stalls
