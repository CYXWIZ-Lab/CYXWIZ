#include "../src/core/runtime_log_presentation.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool HasField(const std::vector<std::pair<std::string, std::string>>& fields,
              const std::string& key, const std::string& value) {
    for (const auto& [k, v] : fields)
        if (k == key && v == value) return true;
    return false;
}

bool HasKey(const std::vector<std::pair<std::string, std::string>>& fields,
            const std::string& key) {
    for (const auto& field : fields)
        if (field.first == key) return true;
    return false;
}

// The export failure seen on the Dell run (2026-09-25).
cyxwiz::RuntimeLogEvent ExportFailure() {
    cyxwiz::RuntimeLogEvent e;
    e.sequence = 51237;
    e.timestamp_utc = std::chrono::system_clock::time_point(
        std::chrono::milliseconds(1790370828487LL));  // 2026-09-25T21:13:48.487Z
    e.level = cyxwiz::RuntimeLogLevel::Error;
    e.category = "system";
    e.source = "cyxwiz";
    e.event_name = "spdlog";
    e.thread_id = "14820";
    e.primary_error_code = "CW-S-0501";
    e.issue_codes = {"CW-S-0501"};
    e.message =
        "Model export failed: ArrayFire Exception (There was a mismatch between an "
        "array and the current backend:503): Error in af_retain_array\n"
        "In file src\\api\\unified\\array.cpp:50: Input array does not belong to "
        "current backend";
    e.details = {{"file", "export_dialog.cpp:457"}};
    return e;
}

void TestProblemBadge() {
    cyxwiz::logs::ProblemBadge badge;
    Check(badge.Update(0, false) == 0, "empty baseline");
    Check(badge.Update(1, false) == 1, "first error after empty startup");
    Check(badge.Update(1, false) == 1, "polling twice must not duplicate an error");
    Check(badge.Update(4, false) == 4, "errors accumulate while hidden");
    Check(badge.Update(4, true) == 0, "showing Logs acknowledges earlier errors");
    Check(badge.Update(5, false) == 1, "one more error since last visible");
    Check(badge.Update(UINT64_MAX, false) == UINT32_MAX, "badge saturates");
}

void TestFormatting() {
    using namespace cyxwiz::logs;
    Check(FormatCount(0) == "0", "zero");
    Check(FormatCount(999) == "999", "no separator under 1000");
    Check(FormatCount(1184) == "1,184", "thousands");
    Check(FormatCount(51244) == "51,244", "tens of thousands");
    Check(FormatCount(1234567) == "1,234,567", "millions");
    const auto e = ExportFailure();
    Check(FormatUtcTimestamp(e.timestamp_utc) == "2026-09-25T21:13:48.487Z", "UTC timestamp");
    Check(FormatLocalTime(e.timestamp_utc).size() == 12, "local time HH:MM:SS.mmm");
    Check(FormatLocalTime(e.timestamp_utc).substr(8) == ".487", "milliseconds kept");
}

void TestLevelsAndDevice() {
    using namespace cyxwiz::logs;
    Check(std::string(LevelLabel(cyxwiz::RuntimeLogLevel::Warning)) == "Warn", "warn label");
    Check(IsProblemLevel(cyxwiz::RuntimeLogLevel::Critical), "critical is a problem");
    Check(!IsProblemLevel(cyxwiz::RuntimeLogLevel::Warning), "warning is not counted");
    cyxwiz::RuntimeLogEvent e;
    Check(DeviceLabel(e).empty(), "no device -> empty, not backend:-1");
    e.backend = "cuda";
    Check(DeviceLabel(e) == "cuda", "backend only");
    e.device_id = 0;
    Check(DeviceLabel(e) == "cuda \xC2\xB7 0", "backend and id");
    e.backend.clear();
    e.device_id = 2;
    Check(DeviceLabel(e) == "device 2", "id only");
}

void TestMessages() {
    using namespace cyxwiz::logs;
    const auto e = ExportFailure();
    const auto line = FirstLine(e.message);
    Check(line.more_lines, "multi-line message flagged");
    Check(line.text.rfind("Model export failed", 0) == 0 && line.text.find('\n') == std::string::npos,
          "first line only");
    Check(!FirstLine("single").more_lines, "single line");
    Check(!FirstLine("trailing\n").more_lines, "trailing newline is not more lines");
    const auto title = DetailsTitle(e);
    Check(title.size() <= 93 && title.substr(title.size() - 3) == "...", "long title cut");
}

void TestStatus() {
    using namespace cyxwiz::logs;
    StatusInput in;
    in.stats.size = 4096;
    in.stats.capacity = 4096;
    in.stats.evicted_count = 312;
    in.shown = 1000;
    in.matched = 1208;
    in.high_water = 51244;
    in.truncated = true;
    auto view = BuildStatusView(in);
    Check(view.live && view.state == "Live", "live state");
    Check(view.showing == "Showing 1,000 of 1,208 matched", "showing text");
    Check(view.retained == "Retained 4,096 / 4,096", "retained text");
    Check(view.evicted == "Evicted 312", "evicted text");
    Check(view.losses == "Dropped 0 \xC2\xB7 Rejected 0 \xC2\xB7 Suppressed 0" && !view.has_losses,
          "losses text");
    Check(view.high_water == "High-water #51,244", "high-water text");
    Check(view.truncation.rfind("Display limited to the newest 1,000 rows.", 0) == 0,
          "truncation notice");
    in.paused = true;
    in.truncated = false;
    in.hidden_through = 51200;
    in.stats.dropped_count = 3;
    view = BuildStatusView(in);
    Check(!view.live && view.state == "Paused at #51,244", "paused state");
    Check(view.truncation.empty(), "no notice without truncation");
    Check(view.hidden == "Cleared view hides events through #51,200", "cleared view text");
    Check(view.has_losses, "dropped events surfaced");
}

void TestDetails() {
    using namespace cyxwiz::logs;
    const auto e = ExportFailure();
    const auto fields = DetailFields(e);
    Check(HasField(fields, "Time (UTC)", "2026-09-25T21:13:48.487Z"), "utc field");
    Check(HasField(fields, "Sequence", "#51,237"), "sequence field");
    Check(HasField(fields, "Thread", "14820"), "thread shown");
    Check(HasField(fields, "Issue codes", "CW-S-0501"), "issue codes");
    Check(HasField(fields, "file", "export_dialog.cpp:457"), "detail pairs appended");
    Check(!HasKey(fields, "Run") && !HasKey(fields, "Device"), "empty fields skipped");
    const auto row = FormatRow(e);
    Check(row.find("#51237 2026-09-25T21:13:48.487Z level=Error") == 0, "row prefix");
    Check(row.find("thread=14820") != std::string::npos, "thread in copied row");
    Check(CountFieldFilters(true, false, true, false, false, true, false) == 3, "filter count");
}

void TestMessageValues() {
    using namespace cyxwiz::logs;
    const auto parts = SplitMessageValues(
        "Epoch 1 [25/192] seq_loss=60.4670 token_acc=0.13% (139.4s, 0.2 batches/s) lr=0.000999 grad_norm=11.2");
    size_t keys = 0, values = 0;
    for (const auto& part : parts) {
        keys += part.kind == MessageSegment::Kind::Key;
        values += part.kind == MessageSegment::Kind::Value;
    }
    Check(keys == 4 && values == 4, "four key=value pairs found");
    Check(parts.front().kind == MessageSegment::Kind::Text && parts.front().text == "Epoch 1 [25/192] ",
          "leading text kept");
    Check(parts[1].kind == MessageSegment::Kind::Key && parts[1].text == "seq_loss" &&
              parts[2].kind == MessageSegment::Kind::Value && parts[2].text == "60.4670",
          "first pair split at the equals sign");
    const auto plain = SplitMessageValues("Opened graph in Node Editor: scout.cyxgraph");
    Check(plain.size() == 1 && plain[0].kind == MessageSegment::Kind::Text, "a line without pairs is one text");
    const auto url = SplitMessageValues("GET http://host/a?b=c d");
    Check(url.size() == 1, "a pair inside a word is not split");
    const auto comma = SplitMessageValues("done (loss=1.5, acc=2%)");
    Check(comma.size() == 7 && comma[0].text == "done (" && comma[2].text == "1.5" && comma[3].text == ", " &&
              comma[5].text == "2%" && comma[6].text == ")",
          "trailing comma and bracket stay text");
}

void TestDisplayRows() {
    using namespace cyxwiz::logs;
    std::vector<cyxwiz::RuntimeLogEvent> events;
    auto add = [&events](const char* message, const char* run) {
        cyxwiz::RuntimeLogEvent e;
        e.sequence = events.size() + 1;
        e.category = "training";
        e.message = message;
        e.run_id = run;
        events.push_back(e);
    };
    add("startup", "");
    add("startup", "");
    add("startup", "");
    add("device bound", "train-1");
    add("Epoch 1 [1/10]", "train-1");
    add("Epoch 1 [1/10]", "train-1");
    add("other thread", "");
    add("Epoch 1 [2/10]", "train-1");
    const auto rows = BuildDisplayRows(events);
    Check(rows.size() == 6, "three startups fold, one header, five rows");
    Check(rows[0].kind == DisplayRow::Kind::Event && rows[0].count == 3 && rows[0].first == 0 && rows[0].last == 2,
          "identical consecutive lines fold with first and last");
    Check(rows[1].kind == DisplayRow::Kind::RunHeader && rows[1].first == 3, "header where the run begins");
    Check(rows[2].kind == DisplayRow::Kind::Event && rows[2].first == 3, "the bind row follows its header");
    Check(rows[3].count == 2, "repeated step line folds");
    Check(rows[4].first == 6 && rows[4].kind == DisplayRow::Kind::Event, "an unattributed line sits between");
    Check(rows[5].kind == DisplayRow::Kind::Event && rows[5].first == 7, "the same run is not headed again");
    add("other run", "train-2");
    add("back", "train-1");
    const auto two = BuildDisplayRows(events);
    Check(two.size() == 10 && two[6].kind == DisplayRow::Kind::RunHeader && two[8].kind == DisplayRow::Kind::RunHeader,
          "another run's line opens its own header, and the first run's return opens one again");

    cyxwiz::RuntimeLogEvent bind;
    bind.run_id = "train-1797422845217";
    bind.source = "TrainingExecutor";
    bind.backend = "arrayfire";
    bind.device_id = 0;
    bind.device_name = "Intel Iris Pro";
    bind.timestamp_utc = std::chrono::system_clock::time_point(std::chrono::milliseconds(1790370828487LL));
    const auto header = RunHeaderText(bind);
    Check(header.rfind("Run train-1797422845217 \xC2\xB7 TrainingExecutor \xC2\xB7 arrayfire \xC2\xB7 0 \xC2\xB7 Intel Iris Pro \xC2\xB7 started ", 0) == 0,
          "run header text");
    Check(header.size() == std::string("Run train-1797422845217 · TrainingExecutor · arrayfire · 0 · Intel Iris Pro · started ").size() + 8,
          "header ends with HH:MM:SS");
    Check(RepeatText(12, bind.timestamp_utc, bind.timestamp_utc).rfind("repeated 12 times, ", 0) == 0, "repeat text");
}

void TestDetailGroups() {
    using namespace cyxwiz::logs;
    auto e = ExportFailure();
    e.details = {{"source_file", "src/gui/panels/export_dialog.cpp"}, {"source_line", "457"},
                 {"source_function", "ExportDialog::Run"}, {"format", "cyxmodel"}};
    const auto groups = DetailGroups(e);
    Check(groups.size() == 4, "When, Where (the thread), What and Source");
    Check(groups[0].title == "When" && HasField(groups[0].fields, "Sequence", "#51,237"), "when group");
    Check(groups[1].title == "Where" && groups[1].fields.size() == 1 && HasField(groups[1].fields, "Thread", "14820"),
          "where group holds only the thread without a run");
    Check(groups[2].title == "What" && HasField(groups[2].fields, "Code", "CW-S-0501") &&
              HasField(groups[2].fields, "format", "cyxmodel"),
          "what group holds the code and the event's own details");
    Check(groups[3].title == "Source" && HasField(groups[3].fields, "File", "export_dialog.cpp:457") &&
              HasField(groups[3].fields, "Function", "ExportDialog::Run"),
          "source group joins file and line");
    auto bare = e;
    bare.thread_id.clear();
    Check(DetailGroups(bare).size() == 3 && DetailGroups(bare)[1].title == "What", "an empty group is left out");
    e.run_id = "train-1";
    e.task_id = 36;
    e.backend = "arrayfire";
    e.device_id = 0;
    e.device_name = "Intel Iris Pro";
    const auto with_run = DetailGroups(e);
    Check(with_run.size() == 4 && with_run[1].title == "Where" &&
              HasField(with_run[1].fields, "Device", "arrayfire \xC2\xB7 0 \xC2\xB7 Intel Iris Pro") &&
              HasField(with_run[1].fields, "Task", "36"),
          "where group with run, task and device");
}

void TestStatusSentence() {
    using namespace cyxwiz::logs;
    StatusInput in;
    in.stats.size = 1915;
    in.shown = 1915;
    in.matched = 1915;
    Check(BuildStatusView(in).sentence == "showing all 1,915 events kept", "unfiltered, all shown");
    in.matched = 1208;
    in.shown = 1000;
    in.truncated = true;
    Check(BuildStatusView(in).sentence == "showing the newest 1,000 of 1,208 matching events", "filtered, limited");
    Check(!BuildStatusView(in).tooltip.empty(), "counts move to the tooltip");
}

}  // namespace

void TestShownSource() {
    cyxwiz::RuntimeLogEvent e;
    e.source = "cyxwiz";
    Check(cyxwiz::logs::ShownSource(e).empty(), "the Engine's own logger says nothing");
    e.source = "unknown";
    Check(cyxwiz::logs::ShownSource(e).empty(), "the store's stand-in says nothing");
    e.source = "training_manager";
    Check(cyxwiz::logs::ShownSource(e) == "training_manager", "another logger shows");
    e.run_id = "train-1";
    Check(cyxwiz::logs::RunHeaderText(e).find("training_manager") != std::string::npos, "header names it");
    e.source = "unknown";
    Check(cyxwiz::logs::RunHeaderText(e).find("unknown") == std::string::npos, "header skips the stand-in");
}

int main() {
    TestProblemBadge();
    TestFormatting();
    TestLevelsAndDevice();
    TestMessages();
    TestStatus();
    TestDetails();
    TestMessageValues();
    TestDisplayRows();
    TestDetailGroups();
    TestStatusSentence();
    TestShownSource();
    if (failures) {
        std::cerr << failures << " runtime log presentation check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "Runtime log presentation tests passed\n";
    return EXIT_SUCCESS;
}
