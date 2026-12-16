#include "worker_pool.h"

#include <utility>

namespace cyxwiz {

WorkerPool::~WorkerPool() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_.notify_all();
    for (auto& thread : threads_) thread.join();
}

void WorkerPool::Run(size_t count, const std::function<void(size_t)>& work) {
    if (workers_ <= 1 || count <= 1) {
        for (size_t i = 0; i < count; ++i) work(i);
        return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    // Before the work is set: when a thread cannot be started, those already
    // running find none, instead of work that ended with this call.
    while (threads_.size() < static_cast<size_t>(workers_)) threads_.emplace_back([this] { Work(); });
    work_ = &work;
    next_ = 0;
    count_ = count;
    error_ = nullptr;
    start_.notify_all();
    done_.wait(lock, [this] { return next_ >= count_ && running_ == 0; });
    work_ = nullptr;
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void WorkerPool::Work() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        start_.wait(lock, [this] { return stop_ || next_ < count_; });
        if (stop_) return;
        const size_t item = next_++;
        ++running_;
        const auto& work = *work_;
        lock.unlock();
        std::exception_ptr error;
        try {
            work(item);
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        --running_;
        if (error) {
            if (!error_) error_ = error;
            next_ = count_;
        }
        if (next_ >= count_ && running_ == 0) done_.notify_one();
    }
}

}  // namespace cyxwiz
