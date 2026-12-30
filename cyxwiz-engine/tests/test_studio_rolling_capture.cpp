// Exercise real directed calls without training a full model. The controller
// thread only handles pause decisions. ArrayFire stays on the test worker.
#include "core/rolling_capture.h"
#include "core/debug_run_paths.h"
#include "core/model_builder.h"
#include "core/layer_capture_store.h"
#include "oracle/training_oracle_test.h"
#include <arrayfire.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using namespace cyxwiz;
namespace rc = rolling;
namespace fs = std::filesystem;

void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void Exercise(const std::string &id, bool backward, bool invalid, bool partial, rc::Keep keep) {
    LiveMarker marker;
    marker.graph.revision = 17;
    marker.graph.project = "rolling-tests";
    marker.graph.nodes = {{10, int(gui::NodeType::Dense), "Observed", {{0, 11, 0}, {1, 12, 0}}}};
    marker.watches = {{10, 0, backward, {invalid ? 2 : 1, 3.f}, 12, false, 2}};
    StudioLiveDebug live(marker);
    auto rec = live.rolling = std::make_shared<rc::Recorder>(marker.watches.front(), rc::Plan{6, 2, 8, keep});
    TrainingRunRecord run;
    run.run_id = id;
    run.studio_graph = marker.graph.Encode();
    Check(SaveTrainingRunRecord(run), "save training record");
    live.Bind(id, {{0, 0, 10, "Observed"}});
    std::vector<float> data(1024, .125f);
    const Tensor normal({4, 256}, data.data());
    data[64] = 3.f;
    const Tensor equal({4, 256}, data.data());
    data[711] = invalid ? std::numeric_limits<float>::infinity() : 5.f;
    const Tensor breach({4, 256}, data.data());
    bool accepted = false;
    std::jthread controller([&](std::stop_token stop) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!stop.stop_requested() && std::chrono::steady_clock::now() < limit) {
            if (live.Read().paused) {
                const auto hit = rec->Read();
                live.Release(false, true);
                if (invalid) {
                    accepted = !hit.CanFollow() && live.Read().paused;
                    live.EndRolling();
                    accepted &= live.Read().paused;
                    live.Release(false);
                } else {
                    accepted = hit.CanFollow() && !live.Read().paused;
                    if (!accepted) live.Release(false);
                }
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!stop.stop_requested()) live.Release(false);
    });
    const int last = invalid ? 4 : partial ? 5 : 6;
    for (int b = 1; b <= last; ++b) {
        live.BeginBatch(b - 1, 4, false, 1, b);
        auto observe = [&](const Tensor &t) {
            if (backward)
                live.ObserveBackward(0, t, 1, b);
            else
                live.Observe(0, normal, t, 1, b);
        };
        observe(breach); // This is call one and must never fire.
        if (b != 2 && b != 5) observe(b == 4 ? breach : b == 3 ? equal : normal);
        live.EndPass(backward);
    }
    controller.request_stop();
    controller.join();
    live.Finish();
    Check(accepted, "incorrect follow-up guard");
    const auto stored = rc::Load(id, marker.graph);
    Check(bool(stored), "interval did not survive reload");
    const auto &w = *stored;
    Check(w.state == (invalid   ? rc::State::Ended
                      : partial ? rc::State::Partial
                                : rc::State::Complete),
          "incorrect completion state");
    Check(w.hit == 3 && w.Later() == last - 4 && w.rows[3].call == 2 && w.rows[3].offset == 711 &&
              w.rows[3].order == 2 && !w.prior && w.rows[2].value == 3.f,
          "wrong hit or prior");
    Check(!w.rows[1].Observed() && (invalid || !w.rows[4].Observed()), "missing call was replaced");
    if (keep == rc::Keep::Summary)
        Check(!w.values, "unexpected values");
    else
        Check(w.values && (*w.values)[711 - w.start] == data[711] &&
                  (keep == rc::Keep::Full ? w.values->size() == 1024 : w.start == 704),
              "wrong trigger page");
    auto edited = marker.graph;
    edited.project = "different";
    Check(!rc::Load(id, edited), "wrong project");
    edited = marker.graph;
    edited.nodes.front().pins.pop_back();
    Check(!rc::Load(id, edited), "missing pin");
    const auto file = GetDebugRunStoreRoot() / id / "rolling.bin";
    Check(fs::file_size(file) == w.Used(), "packed size");
    fs::resize_file(file, w.Used() - 1);
    Check(!rc::Load(id, marker.graph), "truncated capture");
    fs::resize_file(file, 512 * 1024 + 1);
    Check(!rc::Load(id, marker.graph), "oversized capture");
}
} // namespace

int main() try {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_studio_rolling_capture")) return 1;
    cyxwiz::test::PinTrainingDevice();
    const auto root =
        fs::temp_directory_path() /
        ("rolling-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Check(fs::create_directory(root), "test root");
    {
        ScopedDebugRunRootOverrideForTesting isolated(root);
        const auto small = rc::Allocate({8, 2, 1, rc::Keep::Full}, 65536);
        Check(small.total == 992 && small.before == 2 && small.values == 64 && small.after == 2, "1 KiB budget");
        const auto hit_only = rc::Allocate({6, 2, 1, rc::Keep::Full}, 160);
        Check(hit_only.total == 992 && hit_only.before == 0 && hit_only.after == 0 && hit_only.values == 160,
              "a full tensor can fill the budget without room for follow-up");
        const auto full = rc::Allocate({8, 2, 257, rc::Keep::Full}, 65536);
        Check(full.total == 257 * 1024 && full.before == 5 && full.values == 65536, "257 KiB budget");
        for (int c = 1; c <= 512; ++c) {
            auto b = rc::Allocate({16, 8, c, rc::Keep::Full}, size_t(c) * 256);
            Check(b.total <= size_t(c) * 1024, "budget exceeded");
        }
        rc::Recorder rec({10, 0, false, {2}, 12}, {0, 2, 1, rc::Keep::Page});
        rec.BeginBatch(0, 1, 1);
        rec.EndPass(false, PinStatus::Unobserved);
        Check(rec.Read().Earlier() == 0 && rec.Read().Used() == 352, "current counted as history");
        rec.End();
        Check(rec.Read().rows.empty() && rec.Read().state == rc::State::Cancelled, "cancel");
        Exercise("complete", false, false, false, rc::Keep::Full);
        Exercise("partial", true, false, true, rc::Keep::Summary);
        Exercise("nonfinite", true, true, false, rc::Keep::Page);
    }
    fs::remove_all(root);
    std::cout << "Rolling capture tests passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
