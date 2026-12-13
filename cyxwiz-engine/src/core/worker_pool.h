#pragma once

// Threads kept for the life of their owner, for work that repeats every batch
// (an audio batcher decoding its clips): a thread per item per batch costs its
// creation each time. No ArrayFire state: work that computes on a device binds
// its backend itself.

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cyxwiz {

class WorkerPool {
public:
    // `workers` threads, started by the first Run that has work for them; 0 or
    // 1: Run works on the calling thread.
    explicit WorkerPool(int workers) : workers_(workers) {}
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    // work(i) for every i in [0, count), and returns when all are done. One Run
    // at a time. The first exception stops the items not yet started and is
    // thrown here, not on the worker, where it would end the process.
    void Run(size_t count, const std::function<void(size_t)>& work);

private:
    void Work();

    const int workers_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    const std::function<void(size_t)>* work_ = nullptr;  // the Run in progress
    size_t next_ = 0, count_ = 0, running_ = 0;
    std::exception_ptr error_;
    bool stop_ = false;
};

}  // namespace cyxwiz
