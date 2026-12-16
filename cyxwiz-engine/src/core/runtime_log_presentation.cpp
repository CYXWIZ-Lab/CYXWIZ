#include "runtime_log_presentation.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cyxwiz::logs {

namespace {

std::tm ToTm(std::time_t time, bool utc) {
    std::tm value{};
#ifdef _WIN32
    if (utc)
        gmtime_s(&value, &time);
    else
        localtime_s(&value, &time);
#else
    if (utc)
        gmtime_r(&time, &value);
    else
        localtime_r(&time, &value);
#endif
    return value;
}

std::string Format(std::chrono::system_clock::time_point timestamp, bool utc,
                   const char *pattern, const char *suffix) {
    const auto time = std::chrono::system_clock::to_time_t(timestamp);
    const std::tm parts = ToTm(time, utc);
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                      timestamp.time_since_epoch())
                      .count() %
                  1000;
    if (millis < 0)
        millis += 1000;
    std::ostringstream out;
    out << std::put_time(&parts, pattern) << '.' << std::setfill('0') << std::setw(3)
        << millis << suffix;
    return out.str();
}

}  // namespace

size_t LevelIndex(RuntimeLogLevel level) {
    const auto index = static_cast<size_t>(level);
    return index < kLevelLabels.size() ? index : 2;
}

const char *LevelLabel(RuntimeLogLevel level) { return kLevelLabels[LevelIndex(level)]; }

uint32_t ProblemBadge::Update(uint64_t accepted, bool visible) {
    if (visible || !seen_ || accepted < *seen_) seen_ = accepted;
    return static_cast<uint32_t>(std::min<uint64_t>(
        accepted - *seen_, (std::numeric_limits<uint32_t>::max)()));
}

bool IsProblemLevel(RuntimeLogLevel level) {
    return level == RuntimeLogLevel::Error || level == RuntimeLogLevel::Critical;
}

std::string FormatCount(uint64_t value) {
    std::string out = std::to_string(value);
    for (size_t pos = out.size(); pos > 3; pos -= 3)
        out.insert(pos - 3, ",");
    return out;
}

std::string FormatLocalTime(std::chrono::system_clock::time_point timestamp) {
    return Format(timestamp, false, "%H:%M:%S", "");
}

std::string FormatUtcTimestamp(std::chrono::system_clock::time_point timestamp) {
    return Format(timestamp, true, "%Y-%m-%dT%H:%M:%S", "Z");
}

std::string FormatLocalTimestamp(std::chrono::system_clock::time_point timestamp) {
    return Format(timestamp, false, "%Y-%m-%d %H:%M:%S", "");
}

std::string DeviceLabel(const RuntimeLogEvent &event) {
    if (!event.backend.empty() && event.device_id >= 0)
        return event.backend + " \xC2\xB7 " + std::to_string(event.device_id);
    if (!event.backend.empty())
        return event.backend;
    if (event.device_id >= 0)
        return "device " + std::to_string(event.device_id);
    return {};
}

MessageLine FirstLine(const std::string &message) {
    MessageLine line;
    const size_t eol = message.find_first_of("\r\n");
    if (eol == std::string::npos) {
        line.text = message;
        return line;
    }
    line.text = message.substr(0, eol);
    line.more_lines = message.find_first_not_of("\r\n", eol) != std::string::npos;
    return line;
}

std::string DetailsTitle(const RuntimeLogEvent &event) {
    std::string title = FirstLine(event.message).text;
    constexpr size_t kMax = 90;
    if (title.size() > kMax) {
        size_t cut = kMax;
        while (cut > 0 && (static_cast<unsigned char>(title[cut]) & 0xC0) == 0x80)
            --cut;  // keep UTF-8 sequences whole
        title = title.substr(0, cut) + "...";
    }
    return title;
}

std::vector<MessageSegment> SplitMessageValues(const std::string &line) {
    std::vector<MessageSegment> out;
    auto push = [&out](MessageSegment::Kind kind, std::string text) {
        if (text.empty()) return;
        if (kind == MessageSegment::Kind::Text && !out.empty() &&
            out.back().kind == MessageSegment::Kind::Text) {
            out.back().text += text;
            return;
        }
        out.push_back({kind, std::move(text)});
    };
    const auto key_char = [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '_' || c == '.';
    };
    size_t pos = 0;
    std::string text;
    while (pos < line.size()) {
        // A key starts at a word boundary with a letter and ends at '='
        // followed by a non-space; otherwise the word is plain text.
        const bool boundary = pos == 0 || line[pos - 1] == ' ' || line[pos - 1] == '(' || line[pos - 1] == ',';
        if (boundary && std::isalpha(static_cast<unsigned char>(line[pos]))) {
            size_t end = pos;
            while (end < line.size() && key_char(static_cast<unsigned char>(line[end]))) ++end;
            if (end < line.size() - 1 && line[end] == '=' && line[end + 1] != ' ') {
                size_t value_end = end + 1;
                while (value_end < line.size() && line[value_end] != ' ') ++value_end;
                std::string value = line.substr(end + 1, value_end - end - 1);
                std::string trailing;
                while (!value.empty() && (value.back() == ',' || value.back() == ')' || value.back() == ';')) {
                    trailing.insert(trailing.begin(), value.back());
                    value.pop_back();
                }
                if (!value.empty()) {
                    push(MessageSegment::Kind::Text, text);
                    text.clear();
                    push(MessageSegment::Kind::Key, line.substr(pos, end - pos));
                    push(MessageSegment::Kind::Value, value);
                    text = trailing;
                    pos = value_end;
                    continue;
                }
            }
            text += line.substr(pos, end - pos);
            pos = end;
            continue;
        }
        text += line[pos];
        ++pos;
    }
    push(MessageSegment::Kind::Text, text);
    return out;
}

std::vector<DisplayRow> BuildDisplayRows(const std::vector<RuntimeLogEvent> &events) {
    std::vector<DisplayRow> rows;
    rows.reserve(events.size());
    // One header per run: lines from other threads may sit between a run's
    // lines without reopening it; another run's line does.
    const std::string *last_run = nullptr;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto &event = events[i];
        if (!event.run_id.empty() && (!last_run || *last_run != event.run_id)) {
            DisplayRow header;
            header.kind = DisplayRow::Kind::RunHeader;
            header.first = header.last = i;
            rows.push_back(header);
            last_run = &event.run_id;
        }
        if (!rows.empty() && rows.back().kind == DisplayRow::Kind::Event) {
            const auto &last = events[rows.back().last];
            if (last.level == event.level && last.category == event.category &&
                last.message == event.message && last.run_id == event.run_id) {
                rows.back().last = i;
                ++rows.back().count;
                continue;
            }
        }
        DisplayRow row;
        row.first = row.last = i;
        rows.push_back(row);
    }
    return rows;
}

std::string ShownSource(const RuntimeLogEvent& e) {
    if (e.source.empty() || e.source == "cyxwiz" || e.source == "unknown") return std::string();
    return e.source;
}

std::string RunHeaderText(const RuntimeLogEvent &e) {
    std::string text = "Run " + e.run_id;
    if (const std::string source = ShownSource(e); !source.empty()) text += " \xC2\xB7 " + source;
    const std::string device = DeviceLabel(e);
    if (!device.empty()) text += " \xC2\xB7 " + device;
    if (!e.device_name.empty()) text += " \xC2\xB7 " + e.device_name;
    text += " \xC2\xB7 started " + FormatLocalTime(e.timestamp_utc).substr(0, 8);
    return text;
}

std::string RepeatText(size_t count, std::chrono::system_clock::time_point first,
                       std::chrono::system_clock::time_point last) {
    return "repeated " + FormatCount(count) + " times, " + FormatLocalTime(first) + " to " +
           FormatLocalTime(last);
}

StatusView BuildStatusView(const StatusInput &in) {
    StatusView view;
    view.live = !in.paused;
    view.state = in.paused ? "Paused at #" + FormatCount(in.high_water) : "Live";
    view.showing = "Showing " + FormatCount(in.shown) + " of " + FormatCount(in.matched) +
                   " matched";
    view.retained = "Retained " + FormatCount(in.stats.size) + " / " +
                    FormatCount(in.stats.capacity);
    view.evicted = "Evicted " + FormatCount(in.stats.evicted_count);
    view.losses = "Dropped " + FormatCount(in.stats.dropped_count) + " \xC2\xB7 Rejected " +
                  FormatCount(in.stats.rejected_count) + " \xC2\xB7 Suppressed " +
                  FormatCount(in.stats.suppressed_count);
    view.has_losses = in.stats.dropped_count != 0 || in.stats.rejected_count != 0 ||
                      in.stats.suppressed_count != 0;
    view.high_water = "High-water #" + FormatCount(in.high_water);
    if (in.hidden_through != 0)
        view.hidden = "Cleared view hides events through #" + FormatCount(in.hidden_through);
    if (in.truncated && in.matched > in.shown) {
        view.truncation = "Display limited to the newest " + FormatCount(in.display_limit) +
                          " rows. Narrow the filter or export to see all.";
    }
    const bool filtered = in.matched != in.stats.size;
    if (in.shown == in.matched) {
        view.sentence = filtered ? "showing all " + FormatCount(in.matched) + " matching events"
                                 : "showing all " + FormatCount(in.matched) + " events kept";
    } else {
        view.sentence = "showing the newest " + FormatCount(in.shown) + " of " +
                        FormatCount(in.matched) + (filtered ? " matching events" : " events kept");
    }
    view.tooltip = view.retained + "\n" + view.evicted + "\n" + view.losses + "\n" + view.high_water;
    return view;
}

std::vector<std::pair<std::string, std::string>> DetailFields(const RuntimeLogEvent &e) {
    std::vector<std::pair<std::string, std::string>> fields;
    auto add = [&fields](const char *key, const std::string &value) {
        if (!value.empty())
            fields.emplace_back(key, value);
    };
    add("Time (UTC)", FormatUtcTimestamp(e.timestamp_utc));
    add("Local time", FormatLocalTimestamp(e.timestamp_utc));
    add("Sequence", "#" + FormatCount(e.sequence));
    add("Level", LevelLabel(e.level));
    add("Category", e.category);
    add("Source", e.source);
    add("Event", e.event_name);
    add("Thread", e.thread_id);
    add("Code", e.primary_error_code);
    std::string issues;
    for (const auto &code : e.issue_codes)
        issues += (issues.empty() ? "" : ", ") + code;
    add("Issue codes", issues);
    add("Run", e.run_id);
    add("Task", e.task_id != 0 ? std::to_string(e.task_id) : std::string());
    add("Backend", e.backend);
    add("Device", e.device_id >= 0 ? std::to_string(e.device_id) : std::string());
    add("Device name", e.device_name);
    add("Node", e.node_id >= 0 ? std::to_string(e.node_id) : std::string());
    add("Dataset", e.dataset_name);
    add("Phase", e.diagnostic_phase);
    add("Component", e.component);
    for (const auto &[key, value] : e.details)
        fields.emplace_back(key, value.empty() ? std::string("(empty)") : value);
    return fields;
}

std::vector<DetailGroup> DetailGroups(const RuntimeLogEvent &e) {
    std::vector<DetailGroup> groups;
    auto group = [&groups](const char *title) -> DetailGroup & {
        groups.push_back({title, {}});
        return groups.back();
    };
    auto add = [](DetailGroup &g, const char *key, const std::string &value) {
        if (!value.empty()) g.fields.emplace_back(key, value);
    };
    auto &when = group("When");
    add(when, "Local", FormatLocalTimestamp(e.timestamp_utc));
    add(when, "UTC", FormatUtcTimestamp(e.timestamp_utc));
    add(when, "Sequence", "#" + FormatCount(e.sequence));

    auto &where = group("Where");
    add(where, "Run", e.run_id);
    add(where, "Task", e.task_id != 0 ? std::to_string(e.task_id) : std::string());
    std::string device = DeviceLabel(e);
    if (!e.device_name.empty()) device += (device.empty() ? "" : " \xC2\xB7 ") + e.device_name;
    add(where, "Device", device);
    add(where, "Node", e.node_id >= 0 ? std::to_string(e.node_id) : std::string());
    add(where, "Dataset", e.dataset_name);
    add(where, "Thread", e.thread_id);

    auto &what = group("What");
    add(what, "Level", LevelLabel(e.level));
    add(what, "Category", e.category);
    add(what, "Source", ShownSource(e));
    add(what, "Event", e.event_name);
    add(what, "Code", e.primary_error_code);
    std::string issues;
    for (const auto &code : e.issue_codes) issues += (issues.empty() ? "" : ", ") + code;
    add(what, "Issue codes", issues);
    add(what, "Phase", e.diagnostic_phase);
    add(what, "Component", e.component);
    std::string file, line, function;
    for (const auto &[key, value] : e.details) {
        if (key == "source_file") file = value;
        else if (key == "source_line") line = value;
        else if (key == "source_function") function = value;
        else what.fields.emplace_back(key, value.empty() ? std::string("(empty)") : value);
    }

    auto &source = group("Source");
    if (!file.empty()) {
        const size_t slash = file.find_last_of("/\\");
        add(source, "File", (slash == std::string::npos ? file : file.substr(slash + 1)) +
                                (line.empty() ? "" : ":" + line));
    }
    add(source, "Function", function);

    groups.erase(std::remove_if(groups.begin(), groups.end(),
                                [](const DetailGroup &g) { return g.fields.empty(); }),
                 groups.end());
    return groups;
}

std::string FormatRow(const RuntimeLogEvent &e) {
    std::ostringstream out;
    out << '#' << e.sequence << ' ' << FormatUtcTimestamp(e.timestamp_utc)
        << " level=" << LevelLabel(e.level) << " category=" << e.category;
    if (!e.source.empty())
        out << " source=" << e.source;
    if (!e.primary_error_code.empty())
        out << " code=" << e.primary_error_code;
    if (!e.run_id.empty())
        out << " run=" << e.run_id;
    if (e.task_id != 0)
        out << " task=" << e.task_id;
    if (!e.backend.empty())
        out << " backend=" << e.backend;
    if (e.device_id >= 0)
        out << " device_id=" << e.device_id;
    if (!e.thread_id.empty())
        out << " thread=" << e.thread_id;
    out << " | " << e.message;
    return out.str();
}

size_t CountFieldFilters(bool category, bool source, bool code, bool run, bool backend,
                         bool task, bool device) {
    return static_cast<size_t>(category) + static_cast<size_t>(source) +
           static_cast<size_t>(code) + static_cast<size_t>(run) +
           static_cast<size_t>(backend) + static_cast<size_t>(task) +
           static_cast<size_t>(device);
}

}  // namespace cyxwiz::logs
