#pragma once

#include "studio_recording.h"
#include <atomic>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>

namespace cyxwiz {
class Tensor;
class IBatcher;
namespace health { class Session; }
namespace rolling { class Recorder; }
namespace update_history { struct Step; }
struct TrainingConfiguration;
namespace debug_prep { struct History; }
struct BuiltModuleProvenance;

struct WatchRule {
    int condition = 2; // 0 = every call, 1 = signed maximum, 2 = nonfinite
    float threshold = 1;
    bool enabled = true;
    bool Breach() const { return condition != 0; }
};
inline constexpr size_t kGraphWatch = static_cast<size_t>(-1);
enum class PinStatus { Muted, Waiting, Unbound, Unobserved, Unsupported, Skipped, Unwired,
                       NoDerivative, ZeroFill, Unavailable, NoMatch, Matched, Stepped };
struct PinCoverage {
    PinStatus status = PinStatus::Waiting;
    int epoch = 0, batch = 0;
    size_t call = 0;
};
struct LiveWatch {
    int node;
    size_t layer;
    bool backward = false;
    WatchRule rule;
    int pin = -1;            // Negative for a legacy module watch.
    bool returning = false;  // dL/dX on an input, before accumulation.
    int call = 0;            // Zero matches any invocation.
};
struct LiveMarker {
    StudioRecording graph;
    std::vector<LiveWatch> watches;
    bool Observes(bool backward) const {
        for (const auto& w : watches)
            if (w.rule.enabled && w.backward == backward) return true;
        return false;
    }
    int Anchor() const { return watches.empty() ? -1 : watches.front().node; }
};

struct LiveValues {
    std::vector<size_t> shape;
    std::vector<float> data;
};
struct LiveCall {
    int node = -1;
    size_t module = 0;
    std::string name;
    int epoch = 0, batch = 0;
    LiveValues input, output;
    bool backward = false;
    size_t invocation = 0, order = 0;
    int updates = 0;
    int pin = -1, source = -1, source_pin = -1, slot = -1;
    bool returning = false, mapped = false;
    size_t source_call = 0;
    int match = -1;
    WatchRule rule;
    float value = 0;
    std::optional<float> prior;
    int prior_epoch = 0, prior_batch = 0;
    std::optional<size_t> sample;
    // Keep the matched page for history even when outside the normal preview.
    std::vector<float> match_page;
};

// One owner per training run. Only the training worker touches device tensors.
// The render thread receives immutable, bounded host previews.
class StudioLiveDebug {
public:
    // UI session preference. Freeze the choice for each run at launch.
    inline static bool record_next_runs = false;
    const bool record_history;
    std::shared_ptr<rolling::Recorder> rolling; // Optional, attached before dispatch.
    bool record_updates = true; // Subset of history. Set only before worker dispatch.
    std::shared_ptr<health::Session> health_session; // Optional, frozen before launch.
    // Set once before dispatch. Consume only after the real Train fit has finished.
    std::function<std::shared_ptr<const debug_prep::History>(
        const std::string&, const TrainingConfiguration&, IBatcher*, IBatcher*, IBatcher*)> on_prepared;
    void SetPreparation(std::shared_ptr<const debug_prep::History> history) {
        std::lock_guard lock(mutex_);
        preparation_ = std::move(history);
    }
    std::shared_ptr<const debug_prep::History> PreparationFor(const std::string& id) const {
        std::lock_guard lock(mutex_);
        return !id.empty() && view_.run == id ? preparation_ : nullptr;
    }
    explicit StudioLiveDebug(LiveMarker marker, bool record = false)
        : record_history(record), marker_(std::move(marker)), armed_(marker_.Observes(false) || marker_.Observes(true)) {}
    struct View {
        std::string run, message, coverage;
        std::vector<PinCoverage> pins;
        bool paused = false, boundary = false, can_capture = false, capturing = false;
        int sequence = 0;
        std::vector<std::shared_ptr<const LiveCall>> calls;
    };
    View Read() const { std::lock_guard lock(mutex_); return view_; }
    void Bind(const std::string& id, const std::vector<BuiltModuleProvenance>& modules,
              const TrainingConfiguration* config = nullptr);
    bool PinMode() const { return pin_mode_; }
    void Unsupported(const char* reason);
    void GraphPin(int node, int pin, bool backward, bool returning, const Tensor* input,
                  const Tensor* value, int epoch, int batch, int source = -1, int output = -1,
                  const char* reason = "", int slot = -1, size_t source_call = 0);
    void SequentialPin(size_t module, bool returning, const Tensor& value, int epoch, int batch);
    void Skipped(int node, int epoch, int batch);
    bool Armed() const { return armed_.load(); }
    bool Watching(bool backward) const { return Armed() && directions_[backward]; }
    void BeginBatch(int completed_updates, size_t samples, bool spatial, int epoch = 0, int batch = 0);
    void Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch);
    void ObserveBackward(size_t index, const Tensor& gradient, int epoch, int batch);
    void EndPass(bool backward = false);
    struct Page {
        int sequence;
        bool output;
        size_t start;
        std::vector<float> data;
        std::string error;
    };
    void RequestPage(int sequence, bool output, size_t offset);
    std::shared_ptr<const Page> ReadPage(bool output) const;
    void Release(bool next, bool follow = false);
    void EndRolling();
    void Boundary(bool confirmed, bool can_capture);
    void RequestSample();
    bool TakeRequest();
    void Sample(size_t index, const Tensor& input, const Tensor& output, int epoch, int step);
    void FinishSample(const std::string& error);
    void Finish();
    const LiveMarker& Marker() const { return marker_; }
private:
    friend class TrainingExecutor;
    double held_seconds_ = 0.0;  // at breakpoints since the executor took them; the training thread's
    // The worker alone builds the first complete window, then hands it to disk.
    std::shared_ptr<update_history::Step> pending_update_;
    std::shared_ptr<LiveCall> Copy(size_t index, const Tensor* in, const Tensor& out, int epoch, int batch);
    struct Point {
        int node, pin;
        bool backward, returning, mapped;
        int source = -1, source_pin = -1, slot = -1;
        size_t source_call = 0;
    };
    void StopAt(size_t index, const Tensor* input, const Tensor& output, int epoch, int batch,
                const Point& point);
    void Report(int node, int pin, bool backward, bool returning, PinStatus status,
                int epoch, int batch, size_t call = 0);
    bool pin_mode_ = false;
    std::map<int, size_t> by_node_;
    std::map<std::tuple<int, int, bool, bool>, size_t> pin_calls_;
    struct Prior {
        int epoch, batch, type;
        size_t generation;
        LiveValues values;
    };
    using Identity = std::tuple<size_t, int, int, bool, bool, size_t>;
    std::map<Identity, Prior> history_;
    size_t order_ = 0, generation_ = 0, samples_ = 0;
    int updates_ = 0;
    bool spatial_ = false, directions_[2] = {};
    std::set<int> on_pictures_;  // a graph's nodes whose batches lie last, [H, W, C, N]
    struct Binding {
        size_t layer = kGraphWatch;
        bool first = true, last = true, discrete = false;
        int input = -1, output = -1;
        std::optional<WatchRule> rule[2];
        size_t calls[2] = {};
    };
    std::vector<Binding> bindings_;
    std::shared_ptr<Page> pending_[2];
    std::shared_ptr<const Page> pages_[2];
    LiveMarker marker_;
    std::atomic<bool> armed_;
    mutable std::mutex mutex_;
    std::shared_ptr<const debug_prep::History> preparation_;
    std::condition_variable wake_;
    View view_;
    std::vector<std::pair<int,std::string>> modules_;
    bool step_ = false, visited_ = false, request_ = false;
    std::vector<std::shared_ptr<const LiveCall>> sample_;
};
} // namespace cyxwiz
