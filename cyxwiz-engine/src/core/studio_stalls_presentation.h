#pragma once

#include "loader_sample.h"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {
struct TrainingTraceSummary;
namespace stalls {
enum class Lane { Preparation, Fetch, Forward, Loss, Backward, Update, Callback, Read, Count };
const char* Name(Lane lane);
struct Sample {
    int epoch = 0, batch = 0;
    bool operator==(const Sample&) const = default;
};
struct Event {
    std::string key, label, thread, reason;
    Lane lane;
    Sample sample;
    double end = -1, ms = -1;
    int node = -1;
    uint64_t bytes = 0;
    std::optional<LoaderSample> loader;
    bool Timed() const { return ms > 0; }
    bool Located() const { return Timed() && end >= ms; }
    double Start() const { return end - ms; }
};
struct Trace {
    std::vector<Event> events;
    std::vector<Sample> samples;
    const Event* Find(std::string_view key) const;
    size_t Storage() const;
};
Trace Collect(const TrainingTraceSummary& trace);
struct Filter {
    std::optional<Sample> sample;
    Lane lane = Lane::Count;
    bool timed = false;
    std::string query;
};
struct Window {
    std::vector<const Event*> rows;
    double begin = -1, end = -1, covered = 0;
    const Event* longest = nullptr;
    const Event* waited = nullptr;
    bool ordered = false;
};
Window Select(const Trace& trace, const Filter& filter);
struct Target {
    float left, right;
    std::vector<const Event*> items;
};
std::vector<Target> Targets(const Window& window, Lane lane, float width, const Event* zoom = nullptr);

struct Trial {
    int id = 0;
    double off = 0, on = 0, evaluation = 0, files = 0;
    uint64_t steps = 0, stored = 0, reads = 0;
    double Delta() const { return 100 * (on - off) / off; }
};
struct Benchmark {
    std::string fixture, device, error;
    std::vector<Trial> trials;
    double median = 0, off = 0, on = 0;
};
Benchmark ParseBenchmark(std::string_view text);
struct Interval {
    std::string name, from, to;
    int64_t ms = 0;
    bool frame = false;
};
std::vector<Interval> Startup(std::string_view text);
} // namespace stalls
} // namespace cyxwiz
