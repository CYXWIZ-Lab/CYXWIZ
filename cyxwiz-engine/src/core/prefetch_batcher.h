#pragma once
#include <chrono>

#include "dataset_batcher.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <arrayfire.h>
#include <spdlog/spdlog.h>

namespace cyxwiz {

class PrefetchBatcher final : public IBatcher {
public:
    // A worker must activate the captured route before touching its source.
    // Injection permits testing activation failures without changing device state globally.
    using DeviceActivator = std::function<void(af::Backend, int)>;

    PrefetchBatcher(IBatcher& source, size_t queue_depth, std::string name,
                    DeviceActivator activate_device = ActivateDevice)
        : source_(&source)
        , queue_depth_(std::max<size_t>(1, queue_depth))
        , name_(std::move(name))
        , activate_device_(std::move(activate_device)) {}

    PrefetchBatcher(std::shared_ptr<IBatcher> source,
                    size_t queue_depth,
                    std::string name,
                    DeviceActivator activate_device = ActivateDevice)
        : owned_source_(std::move(source))
        , source_(owned_source_.get())
        , queue_depth_(std::max<size_t>(1, queue_depth))
        , name_(std::move(name))
        , activate_device_(std::move(activate_device)) {
        if (!source_) throw std::invalid_argument("PrefetchBatcher requires a source");
    }

    // Inspect the prepared source during setup, before GetNextBatch starts the worker.
    const IBatcher* PreparedSource() const { return source_; }
    void TraceSourcePrefix(size_t rows) { source_->TracePrefix(rows); }

    ~PrefetchBatcher() override {
        StopWorker();
    }

    Batch GetNextBatch() override {
        StartWorker();

        std::unique_lock<std::mutex> lock(mutex_);
        const auto ready = queue_.size();
        const auto start = std::chrono::steady_clock::now();
        not_empty_cv_.wait(lock, [this]() {
            return stop_requested_ || !queue_.empty() || source_complete_ ||
                   worker_error_ != nullptr;
        });

        // A later read can fail while earlier batches are queued. Preserve
        // the same order of batches and errors as a synchronous reader.
        if (queue_.empty() && worker_error_) {
            const auto error = worker_error_;
            lock.unlock();
            std::rethrow_exception(error);
        }

        if (queue_.empty()) {
            return {};
        }

        Batch batch = std::move(queue_.front());
        batch.loader.ready = static_cast<int>(ready);
        batch.loader.capacity = static_cast<int>(queue_depth_);
        batch.loader.wait_ms = ready ? 0.f : std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        queue_.pop();
        lock.unlock();
        not_full_cv_.notify_one();
        return batch;
    }

    bool BeginEpoch(uint64_t seed) override {
        StopWorker();
        const bool exact = source_->BeginEpoch(seed);
        ClearState();
        return exact;
    }

    void Reset() override {
        StopWorker();
        source_->Reset();
        ClearState();
    }

    bool IsEpochComplete() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (worker_error_) {
            // Keep the consumer loop alive for one more GetNextBatch call so
            // the stored worker exception is rethrown instead of appearing as
            // a clean end of epoch.
            return false;
        }
        if (!started_) {
            return source_->IsEpochComplete();
        }
        return source_complete_ && queue_.empty();
    }

    size_t GetNumBatches() const override { return source_->GetNumBatches(); }
    size_t GetNumSamples() const override { return source_->GetNumSamples(); }

    // Before the worker starts (an epoch just begun) the source skips, as
    // reading would have; once batches are queued they are read and dropped.
    void SkipBatches(size_t batches) override {
        bool started = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            started = started_;
        }
        if (!started) {
            std::lock_guard<std::mutex> source_lock(source_mutex_);
            source_->SkipBatches(batches);
            return;
        }
        IBatcher::SkipBatches(batches);
    }

    // Items by number, their part, name and the classes come from the source
    // (TOFIX242 2.3d, TRN-15): without these, layer snapshots and sample
    // lookups switched off whenever prefetch was on. The queue is left alone
    // (these do not move the source's cursor); a source read is serialised
    // with the worker's, since a batcher is not safe for two threads at once.
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override {
        std::lock_guard<std::mutex> lock(source_mutex_);
        return source_->GetSourceSamples(indices);
    }
    bool HasPhase(BatcherPhase phase) const override { return source_->HasPhase(phase); }
    std::optional<std::vector<size_t>> PhaseItems() const override { return source_->PhaseItems(); }
    size_t SourceSampleCount() const override { return source_->SourceSampleCount(); }
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override {
        return source_->SourceSamplePart(index);
    }
    std::string SourceSampleName(size_t index) const override { return source_->SourceSampleName(index); }
    bool ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows,
                          std::vector<std::string>& values, std::string& error) const override {
        std::lock_guard<std::mutex> lock(source_mutex_);
        return source_->ColumnTextAtRows(column, rows, values, error);
    }
    bool ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows,
                             std::vector<double>& values, std::string& error) const override {
        std::lock_guard<std::mutex> lock(source_mutex_);
        return source_->ColumnNumbersAtRows(column, rows, values, error);
    }
    bool ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows, std::vector<int32_t>& items,
                           std::string& error) const override {
        std::lock_guard<std::mutex> lock(source_mutex_);
        return source_->ItemNumbersAtRows(part, rows, items, error);
    }
    bool VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                          std::string& error) const override {
        std::lock_guard<std::mutex> lock(source_mutex_);
        return source_->VisitPartColumns(columns, visit, error);
    }
    std::vector<std::string> ClassNames() const override { return source_->ClassNames(); }
    // Normalize from the training rows (TOFIX253 Part B) measures the
    // source's Train part before the first epoch, before the worker starts.
    std::optional<std::vector<size_t>> TrainSourceItems() const override { return source_->TrainSourceItems(); }
    std::optional<TrainChannelMoments> MeasureTrainChannels() const override { return source_->MeasureTrainChannels(); }
    std::string SourceItemWord() const override { return source_->SourceItemWord(); }
    std::vector<std::string> FeatureColumnNames() const override { return source_->FeatureColumnNames(); }

    void AdoptSourceOwnership(std::shared_ptr<IBatcher> source) {
        StopWorker();
        if (!source || source.get() != source_) {
            throw std::invalid_argument(
                "PrefetchBatcher ownership source must match its wrapped source");
        }
        owned_source_ = std::move(source);
        source_ = owned_source_.get();
    }

    void SetRoleTransform(const RoleTransform& transform) override {
        StopWorker();
        source_->SetRoleTransform(transform);
    }
    const RoleTransform* GetRoleTransform() const override { return source_->GetRoleTransform(); }
    std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                               const std::function<bool()>& stopped = {}) override {
        StopWorker();
        return source_->PrepareFittedSteps(given, may_fit, stopped);
    }
    void PrepareData(const std::function<bool()>& stopped = {}) override {
        StopWorker();
        source_->PrepareData(stopped);
    }
    void TellRun(TrainingConfiguration& config) const override { source_->TellRun(config); }

    void SetFlatten(bool flatten) override {
        StopWorker();
        source_->SetFlatten(flatten);
    }

    void SetDropLast(bool drop_last) override {
        StopWorker();
        source_->SetDropLast(drop_last);
    }

    void SetBatchInspectionEnabled(bool enable) override {
        StopWorker();
        source_->SetBatchInspectionEnabled(enable);
    }

    void SetSparseFeatureOutput(bool enable) override {
        StopWorker();
        source_->SetSparseFeatureOutput(enable);
    }

    void SetPhase(BatcherPhase phase) override {
        StopWorker();
        source_->SetPhase(phase);
    }

private:
    static void ActivateDevice(af::Backend backend, int device) {
        af::setBackend(backend);
        af::setDevice(device);
    }

    // After the source started a pass: nothing queued, the worker not started
    void ClearState() {
        std::lock_guard<std::mutex> lock(mutex_);
        source_complete_ = false;
        started_ = false;
        worker_error_ = nullptr;
        ClearQueue();
    }

    void StartWorker() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (started_) {
            return;
        }

        stop_requested_ = false;
        source_complete_ = false;
        worker_error_ = nullptr;
        // ArrayFire's backend and device are per thread: the worker prepares
        // batches on the consumer's (device-resident features, TOFIX178 S0-b).
        const af::Backend backend = af::getActiveBackend();
        const int device = af::getDevice();
        worker_ = std::thread([this, backend, device]() {
            try {
                activate_device_(backend, device);
            } catch (...) {
                // Publish the original activation error just like a source error.
                // Continuing here would prepare batches on an unintended route.
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    worker_error_ = std::current_exception();
                    source_complete_ = true;
                }
                not_empty_cv_.notify_all();
                return;
            }
            WorkerLoop();
        });
        started_ = true;
        spdlog::info("PrefetchBatcher '{}': started async queue with depth={}",
                     name_, queue_depth_);
    }

    void StopWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_requested_ = true;
        }
        not_empty_cv_.notify_all();
        not_full_cv_.notify_all();

        if (worker_.joinable()) {
            worker_.join();
        }

        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        started_ = false;
        source_complete_ = false;
        ClearQueue();
    }

    void WorkerLoop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                not_full_cv_.wait(lock, [this]() {
                    return stop_requested_ || queue_.size() < queue_depth_;
                });
                if (stop_requested_) {
                    return;
                }
            }

            Batch batch;
            try {
                std::lock_guard<std::mutex> source_lock(source_mutex_);
                const auto start = std::chrono::steady_clock::now();
                batch = source_->GetNextBatch();
                batch.loader.producer_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                worker_error_ = std::current_exception();
                source_complete_ = true;
                not_empty_cv_.notify_all();
                return;
            }

            std::unique_lock<std::mutex> lock(mutex_);
            if (stop_requested_) {
                return;
            }
            if (!batch.IsValid()) {
                source_complete_ = true;
                lock.unlock();
                not_empty_cv_.notify_all();
                return;
            }

            // Publish the final batch and completion together. A second
            // source read can start expensive work or throw past the end.
            const bool last = batch.last;
            queue_.push(std::move(batch));
            if (last) source_complete_ = true;
            lock.unlock();
            not_empty_cv_.notify_one();
            if (last) return;
        }
    }

    void ClearQueue() {
        std::queue<Batch> empty;
        queue_.swap(empty);
    }

    std::shared_ptr<IBatcher> owned_source_;
    IBatcher* source_ = nullptr;
    size_t queue_depth_;
    std::string name_;
    DeviceActivator activate_device_;

    mutable std::mutex mutex_;
    // Held while the source makes a batch or looks items up by number.
    mutable std::mutex source_mutex_;
    std::condition_variable not_empty_cv_;
    std::condition_variable not_full_cv_;
    std::queue<Batch> queue_;
    std::thread worker_;
    bool started_ = false;
    bool stop_requested_ = false;
    bool source_complete_ = false;
    std::exception_ptr worker_error_;
};

} // namespace cyxwiz
