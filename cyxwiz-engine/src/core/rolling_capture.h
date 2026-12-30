#pragma once

#include "studio_live_debug.h"
#include <array>
#include <cstdint>

namespace cyxwiz::rolling {

enum class Keep { Page, Full, Summary };
enum class State { Waiting, Paused, Following, Complete, Ended, Partial, Clear, Cancelled, Unavailable };
struct Plan {
    int before = 6, after = 2, kib = 8;
    Keep keep = Keep::Page;
};
struct Allocation {
    int before, after;
    size_t values, total;
};
constexpr size_t kHeader = 256, kSummary = 96, kPage = 64;
Allocation Allocate(Plan plan, size_t count, size_t match = 0);

struct Row {
    int32_t epoch = 0, batch = 0, updates = 0, call = 0, order = 0;
    int32_t source = -1, output = -1, source_call = 0, slot = -1, module = -1;
    int32_t offset = -1, rank = 0, type = -1, sample = -1, status = int(PinStatus::Unobserved);
    float value = 0;
    std::array<uint32_t, 8> shape{};
    size_t Count() const;
    bool Observed() const { return rank != 0; }
};
static_assert(sizeof(Row) == kSummary);

struct Window {
    LiveWatch target{};
    Plan plan;
    std::string run, project;
    uint64_t revision = 0, dropped = 0, reads = 0, bytes = 0;
    State state = State::Waiting;
    int hit = -1, start = 0;
    bool safe = false, saved = false, failed = false;
    std::optional<float> prior;
    double capture_ms = 0, save_ms = 0, paused_ms = 0;
    std::vector<Row> rows;
    std::shared_ptr<const std::vector<float>> values;
    int Earlier() const { return hit >= 0 ? hit : rows.empty() ? 0 : int(rows.size()) - 1; }
    int Later() const { return hit < 0 ? 0 : int(rows.size()) - hit - 1; }
    size_t Used() const { return kHeader + rows.size() * kSummary + (values ? values->size() * 4 : 0); }
    Allocation Budget() const;
    bool CanFollow() const;
};

// The training thread alone calls Observe and Finish. UI commands never read
// a device tensor. Only the bounded metadata is copied when the dock draws.
class Recorder {
  public:
    Recorder(LiveWatch target, Plan plan);
    void Bind(const std::string &run, const StudioRecording &graph, bool bound);
    void BeginBatch(int epoch, int batch, int updates);
    void Observe(const Tensor &tensor, Row row, const LiveCall *hit);
    bool EndPass(bool backward, PinStatus status);
    bool Accepts(int node, int pin, bool backward, bool returning, size_t call) const;
    bool Following() const { return following_.load(); }
    bool Resume(bool follow);
    void End();
    void PausedFor(double ms);
    void Finish();
    Window Read() const {
        std::lock_guard guard(mutex_);
        return window_;
    }
    const LiveWatch &Target() const { return window_.target; }

  private:
    void Append(const Row &row);
    Window window_;
    mutable std::mutex mutex_;
    std::atomic<bool> following_{false};
    bool observed_ = false;
    Row batch_;
};

bool Save(const Window &w);
std::optional<Window> Load(const std::string &run, const StudioRecording &graph);

} // namespace cyxwiz::rolling
