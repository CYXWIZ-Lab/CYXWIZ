#pragma once

#include "sql_transform.h"

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace cyxwiz {

// Prepare needs only the latest count. One thread owns the connection and
// closes it off the UI thread. Replacing a preview never waits for a query.
class SqlPreviewWorker {
public:
    ~SqlPreviewWorker() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            if (active_) active_->Interrupt();
        }
        ready_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    // Jobs own their input and result state, and publish any errors there.
    template<class Job>
    void Submit(Job job) {
        static_assert(std::is_nothrow_invocable_v<Job&, SqlTransform&>);
        std::function<void(SqlTransform&)> next(std::move(job));
        {
            std::lock_guard lock(mutex_);
            if (!thread_.joinable()) thread_ = std::thread([this] { Work(); });
            if (active_) active_->Interrupt();
            pending_.swap(next);
        }
        ready_.notify_one();
    }

    void Cancel() {
        std::function<void(SqlTransform&)> dropped;
        std::lock_guard lock(mutex_);
        if (active_) active_->Interrupt();
        pending_.swap(dropped);
    }

private:
    void Work() {
        for (;;) {
            std::function<void(SqlTransform&)> job;
            SqlTransform transform;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return stopping_ || pending_; });
                if (stopping_) return;
                job.swap(pending_);
                active_ = &transform;
            }
            job(transform);
            {
                std::lock_guard lock(mutex_);
                active_ = nullptr;
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::function<void(SqlTransform&)> pending_;
    SqlTransform* active_ = nullptr;  // valid only under mutex_
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace cyxwiz
