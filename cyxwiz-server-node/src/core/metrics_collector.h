// metrics_collector.h - What this machine does right now: its processor, memory and graphics cards
#pragma once

#include "core/system_metrics.h"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace cyxwiz::servernode::core {

// Measures each second while somebody asks for the figures or the node is busy,
// and otherwise not at all: that costs a computer on its battery, and wakes a
// graphics card that sleeps.
class MetricsCollector {
public:
    MetricsCollector();
    ~MetricsCollector();

    void StartCollection();
    void StopCollection();

    // Then it also measures while nobody asks. A job that did after a pause would
    // wait for the figures, and they would show a card that waits.
    void MeasureWhile(std::function<bool()> busy);

    // The figures of the last second. After a pause they are measured now, which
    // takes a third of a second.
    SystemMetrics GetCurrentMetrics();

    // The graphics cards of this computer and their memory. Measures nothing.
    std::vector<GPUMetrics> Cards();

    // How often it measured, for tests
    int Measured() const;

private:
    void CollectionLoop();
    SystemMetrics Measure();

    std::thread collection_thread_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;   // for the thread: somebody asks, or it ends
    std::condition_variable fresh_;  // for who asks: there are new figures
    bool running_ = false;
    std::function<bool()> busy_;
    std::chrono::steady_clock::time_point asked_, measured_at_;
    int measured_ = 0;
    SystemMetrics current_metrics_;

    // What each system asks its figures with
    struct Sources;
    std::unique_ptr<Sources> sources_;
};

} // namespace cyxwiz::servernode::core
