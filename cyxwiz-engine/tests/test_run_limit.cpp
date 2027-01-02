// Where a run ends before its epochs do (core/run_limit.h) and what a run says
// about itself (core/run_notes.h): the minutes count training alone and go on
// over a resume, a run on some of its rows calls itself a try, the wait for
// data comes with what to change, and the settings a record keeps are read back
// as they were.

#include "core/run_limit.h"
#include "core/run_notes.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using cyxwiz::LoaderSettings;
using cyxwiz::RunLimit;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void TestClock() {
    cyxwiz::RunClock::Time now{};
    const auto pass = [&now](int seconds) { now += std::chrono::seconds(seconds); };
    cyxwiz::RunClock clock;
    clock.SetNow([&now] { return now; });
    pass(500);
    Check(clock.Seconds() == 0.0, "nothing counts before the first epoch");
    clock.Start(0.0);
    pass(90);
    Check(clock.Seconds() == 90.0, "training counts from the first epoch on");
    pass(30);
    clock.Exclude(30.0);
    Check(clock.Seconds() == 90.0, "a pause does not count");
    cyxwiz::RunClock resumed;
    resumed.SetNow([&now] { return now; });
    resumed.Start(90.0);
    pass(10);
    Check(resumed.Seconds() == 100.0, "a resumed run goes on from what it had trained");
}

void TestLimits() {
    LoaderSettings settings;
    Check(cyxwiz::ReachedRunLimit(settings, 1000000, 1e9) == RunLimit::None, "without a limit no run reaches one");
    settings.stop_after_steps = 10;
    settings.stop_after_minutes = 2;
    Check(cyxwiz::ReachedRunLimit(settings, 9, 119.9) == RunLimit::None, "one step and a moment before both limits");
    Check(cyxwiz::ReachedRunLimit(settings, 10, 0.0) == RunLimit::Steps, "the last step ends the run");
    Check(cyxwiz::ReachedRunLimit(settings, 9, 120.0) == RunLimit::Minutes, "so does the last minute");

    const std::string steps = cyxwiz::RunLimitCode(RunLimit::Steps, settings);
    const std::string minutes = cyxwiz::RunLimitCode(RunLimit::Minutes, settings);
    Check(steps == "stop_after_steps_10" && minutes == "stop_after_minutes_2", "each has its code in the run's record");
    Check(cyxwiz::RunLimitWords(steps) == "it trained the 10 optimizer steps of Stop after steps", cyxwiz::RunLimitWords(steps));
    Check(cyxwiz::RunLimitWords(minutes) == "it trained for the 2 minutes of Stop after minutes", cyxwiz::RunLimitWords(minutes));
    Check(cyxwiz::RunLimitWords("stop_after_steps_1") == "it trained the one optimizer step of Stop after steps",
          "one step is said as one");
    Check(cyxwiz::RunLimitWords("completed_all_epochs").empty() && cyxwiz::RunLimitWords("user_cancelled").empty() &&
              cyxwiz::RunLimitWords("").empty(),
          "another end has no such words");
}

void TestTryNote() {
    LoaderSettings settings;
    Check(cyxwiz::TryRunNote(settings).empty(), "a run on every row is no try");
    settings.rows = LoaderSettings::Rows::Share;
    settings.rows_share = 0.1;
    Check(Has(cyxwiz::TryRunNote(settings), "A try on 10% of the Train rows"), cyxwiz::TryRunNote(settings));
    settings.rows_share = 0.005;
    Check(Has(cyxwiz::TryRunNote(settings), "0.5% of"), "a small share is said as it is");
    settings.rows_share = 1.0;
    Check(cyxwiz::TryRunNote(settings).empty(), "a share of 1 is every row");
    settings.rows = LoaderSettings::Rows::OneBatch;
    Check(Has(cyxwiz::TryRunNote(settings), "one batch"), cyxwiz::TryRunNote(settings));
}

void TestDataWait() {
    using cyxwiz::DataWaitWords;
    // A batch of a table with 20 number columns, converted by `workers`; from a queue or not.
    const auto table = [](int workers, bool queued) {
        cyxwiz::LoaderSample made;
        made.allowed = workers;
        made.columns = 20;
        if (queued) made.wait_ms = 3.0f;
        return made;
    };
    Check(DataWaitWords(-1.0, table(0, false), true, 8).empty() && DataWaitWords(std::nan(""), table(0, false), true, 8).empty(),
          "nothing is said before it was measured");
    Check(DataWaitWords(0.04, table(0, false), true, 8) == "The model waited for its batches 4% of the training time.",
          "a short wait is told without advice");
    const std::string first = DataWaitWords(0.5, table(0, false), true, 8);
    Check(Has(first, "50%") && Has(first, "set Prefetch to 2"), "a long wait with nothing made ahead: " + first);
    const std::string more = DataWaitWords(0.5, table(2, true), true, 8);
    Check(Has(more, "raise Worker threads"), "with batches ahead, more workers for a table: " + more);
    const std::string full = DataWaitWords(0.5, table(8, true), true, 8);
    Check(!Has(full, "raise Worker threads") && Has(full, "at its most") && Has(full, "Do less work on each row"),
          "with every worker in use: " + full);
    Check(Has(DataWaitWords(1.7, table(8, true), true, 8), "100%"), "never more than all of the time");

    // Files are read once, before the first batch: their batches are one thread's.
    cyxwiz::LoaderSample files;
    files.wait_ms = 3.0f;
    const std::string pictures = DataWaitWords(0.5, files, true, 8);
    Check(!Has(pictures, "Worker threads") && Has(pictures, "Do less work on each row"), "files, with batches ahead: " + pictures);
    Check(Has(DataWaitWords(0.5, cyxwiz::LoaderSample{}, true, 8), "set Prefetch to 2"), "files, with none ahead: make them ahead");
    // A table whose rows wait on the device, and one with a single column: nothing for more threads to do.
    cyxwiz::LoaderSample held = table(2, true), narrow = table(0, true);
    held.resident = true;
    narrow.columns = 1;
    Check(!Has(DataWaitWords(0.5, held, true, 8), "Worker threads") && !Has(DataWaitWords(0.5, narrow, true, 8), "Worker threads"),
          "nor is a thread asked for that would have nothing to do");
    const std::string tokens = DataWaitWords(0.5, cyxwiz::LoaderSample{}, false, 8);
    Check(!Has(tokens, "Prefetch") && !Has(tokens, "Worker threads"), "data that is not made ahead is not told to: " + tokens);
}

void TestSettingsAreKept() {
    Check(cyxwiz::ChangedLoaderSettings({}).empty(), "a run without the settings records none");
    LoaderSettings all;
    all.rows = LoaderSettings::Rows::Share;
    all.rows_share = 0.123456789;
    all.similar_lengths = true;
    all.weight_column = "importance";
    all.rows_per_class = 4;
    all.views_per_row = 2;
    all.batch_by = LoaderSettings::CountBy::Length;
    all.batch_length = 0.1;
    all.batches_per_epoch = 100;
    all.validation_batch_size = 64;
    all.stop_after_steps = 5000;
    all.stop_after_minutes = 30;
    std::string error;
    const auto text = cyxwiz::ChangedLoaderSettings(all);
    Check(cyxwiz::ReadLoaderSettings(text, error) == all && error.empty(),
          "what a record keeps reads back as the settings the run had" + error);
    LoaderSettings one;
    one.rows = LoaderSettings::Rows::OneBatch;
    Check(cyxwiz::ReadLoaderSettings(cyxwiz::ChangedLoaderSettings(one), error) == one, "one batch too");
}

void TestSettingThatChoosesRows() {
    LoaderSettings settings;
    settings.similar_lengths = true;
    settings.batches_per_epoch = 3;
    settings.validation_batch_size = 8;
    settings.stop_after_steps = 1;
    Check(cyxwiz::SettingThatChoosesRows(settings) == nullptr, "an order and a length leave the rows as they are");
    const auto named = [](LoaderSettings with, const std::string& name) {
        const char* setting = cyxwiz::SettingThatChoosesRows(with);
        Check(setting && name == setting, name + " is named as the screen names it");
    };
    LoaderSettings with;
    with.rows = LoaderSettings::Rows::Share;
    named(with, "Rows to use");
    with = {};
    with.weight_column = "w";
    named(with, "Weight column");
    with = {};
    with.rows_per_class = 2;
    named(with, "Rows per class");
    with = {};
    with.views_per_row = 2;
    named(with, "Views of a row");
}

}  // namespace

int main() {
    TestClock();
    TestLimits();
    TestTryNote();
    TestDataWait();
    TestSettingsAreKept();
    TestSettingThatChoosesRows();
    std::printf(failures ? "%d check(s) failed\n" : "Run limits passed\n", failures);
    return failures ? 1 : 0;
}
