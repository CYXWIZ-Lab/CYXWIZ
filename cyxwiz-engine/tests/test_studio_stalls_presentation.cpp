#include "core/studio_stalls_presentation.h"
#include "core/training_trace_collector.h"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace cyxwiz;
using namespace cyxwiz::stalls;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAIL " << what << '\n';
        std::exit(1);
    }
}
int main(int argc, char** argv) {
    TrainingTraceSummary t;
    t.run_id = "r";
    auto make = [](int id, const char* stage, double end, float duration) {
        TrainingTraceEvent e;
        e.sequence = id;
        e.stage = stage;
        e.run_ms = end;
        e.duration_ms = duration;
        e.epoch = 1;
        e.batch = 1;
        return e;
    };
    auto prep = make(1, "prepare", 2, 2);
    auto fetch = make(2, "GetNextBatch", 16, 14);
    fetch.loader.emplace();
    fetch.loader->wait_ms = 0;
    auto read = make(4, "ArrayFire.HostSync", 24, 0);
    read.arrayfire_host_sync_operation = "Metric read";
    auto other = make(5, "Forward", 80, 5);
    other.run_id = "different";
    t.materialization_events = {prep};
    t.loader_events = {fetch};
    t.recent_events = {fetch, make(3, "Backward", 44, 28), read, other};
    auto trace = Collect(t);
    Check(trace.events.size() == 4 && trace.samples.size() == 2, "deduplicate and reject wrong run");
    auto all = Select(trace, {});
    Check(all.covered == 44 && all.longest->ms == 28 && all.waited->loader->wait_ms == 0,
          "union and measured zero");
    Filter f;
    f.sample = Sample{1, 1};
    auto w = Select(trace, f);
    Check(w.covered == 42 && w.rows.size() == 3 && w.begin == 2, "run preparation isolated");
    f.query = "metric";
    Check(Select(trace, f).rows.front()->key == "#4", "operation lookup");
    f.timed = true;
    Check(Select(trace, f).rows.empty(), "no invented sync time");
    f = {};
    f.lane = Lane::Read;
    auto markers = Targets(w, Lane::Read, 320);
    Check(markers.size() == 1 && markers.front().right - markers.front().left >= 25.99f, "minimum target");
    t.recent_events.push_back(make(6, "ArrayFire.HostSync", 24.001, 0));
    t.recent_events.push_back(make(7, "Forward", 30, 10));
    trace = Collect(t);
    w = Select(trace, {});
    Check(w.covered == 44 && Targets(w, Lane::Read, 300).front().items.size() == 2,
          "overlap and clustered reads");
    Check(Targets(w, Lane::Read, 16, trace.Find("#2")).empty(), "zoom excludes distant marker");
    t.recent_events = {make(0, "Backward", -1, 10)};
    trace = Collect(t);
    Check(!trace.Find("#4") && trace.Find("E1") && Select(trace, {}).ordered,
          "legacy ordinal with expired selection");
    t.loader_events.front().loader->wait_ms = -1;
    Check(!Select(Collect(t), {}).waited, "unobserved wait");
    auto pair = [](int id, int on) {
        return "capture_pair " + std::to_string(id) + " off_ms=10 on_ms=" + std::to_string(on) +
               " steps=1 evaluation_ms=1 files_ms=2 stored=32 tensor_reads=8 "
               "weights=identical\n";
    };
    std::string log = "capture_fixture seed=4\n" + pair(1, 11) + pair(2, 9) + pair(3, 50);
    Check(ParseBenchmark(log).median == 10, "median paired change");
    Check(!ParseBenchmark(log + pair(3, 11)).error.empty(), "reject duplicate");
    Check(!ParseBenchmark(log + "capture_pair 4 weights=changed").error.empty(), "reject partial results");
    Check(!ParseBenchmark(log + "capture_fixture seed=3").error.empty(), "reject mixed configurations");
    auto starts = Startup("[2026-12-31 23:59:59.999] [debug] Starting task 'A' (ID: 5)\n"
                          "[2027-01-01 00:00:00.000] Task 'A' (ID: 8) completed: Completed\n"
                          "[2027-01-01 00:00:00.003] Task 'A' (ID: 5) completed: Completed\n"
                          "[2027-01-01 00:00:00.011] Studio bar: 810 px; anything\n"
                          "[2027-01-01 00:00:00.012] Framed all 12 nodes\n"
                          "[2027-01-01 00:00:00.015] NodeEditor: Starting training from graph\n"
                          "[2027-01-01 00:00:00.020] Studio bar: 810 px; later\n"
                          "[2027-01-01 00:00:00.021] Framed all 12 nodes\n");
    Check(starts.size() == 2 && starts[0].ms == 4 && starts[1].frame && starts[1].ms == 1,
          "cross-day log and exact task id");
    for (int i = 1; i < argc; ++i) {
        std::ifstream file(argv[i], std::ios::binary);
        std::ostringstream contents;
        contents << file.rdbuf();
        auto s = contents.str();
        if (s.find("capture_fixture ") != s.npos) {
            auto b = ParseBenchmark(s);
            Check(b.trials.size() == 5, "real matched pairs");
            std::cout << b.device << " paired median " << b.median << "%\n";
        } else {
            bool frame = false;
            for (auto& interval : Startup(s))
                if (interval.frame) {
                    frame = true;
                    std::cout << interval.name << " " << interval.ms << " ms\n";
                }
            Check(frame, "real launch");
        }
    }
    t.recent_events.clear();
    t.loader_events.clear();
    t.materialization_events.clear();
    for (int i = 1; i <= 264; i++) {
        auto e = make(i, i <= 64 ? "GetNextBatch" : i % 2 ? "ArrayFire.HostSync" : "Forward", i, 1);
        e.batch = i;
        if (i <= 64)
            t.loader_events.push_back(e);
        else
            t.recent_events.push_back(e);
    }
    using Clock = std::chrono::steady_clock;
    constexpr int n = 1000;
    auto start = Clock::now();
    for (int i = 0; i < n; ++i)
        trace = Collect(t);
    auto middle = Clock::now();
    size_t targets = 0;
    for (int i = 0; i < n; ++i) {
        w = Select(trace, {});
        for (int l = 0; l < int(Lane::Count); ++l)
            targets += Targets(w, Lane(l), 320).size();
    }
    auto finish = Clock::now();
    std::cout << "264 events, retained model estimate " << trace.Storage() << " bytes, build "
              << std::chrono::duration<double, std::micro>(middle - start).count() / n
              << " us, select + 8 lanes "
              << std::chrono::duration<double, std::micro>(finish - middle).count() / n << " us, targets "
              << targets / n << '\n';
    std::cout << "Find stalls checks passed\n";
}
