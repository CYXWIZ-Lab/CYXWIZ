#pragma once

#include "studio_recording.h"
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>

namespace cyxwiz {
class Tensor;
struct BuiltModuleProvenance;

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
    size_t invocation = 0;
};
struct LiveMarker {
    StudioRecording graph;
    int node = -1;
    size_t layer = 0;
    int condition = 0;
    float threshold = 1;
    bool backward = false;
    // Extra targets share the same graph, direction and stop criterion.
    std::vector<std::pair<int, size_t>> watches;
};

// One owner per training run. Only the training worker touches device tensors.
// The render thread receives immutable, bounded host previews.
class StudioLiveDebug {
public:
    explicit StudioLiveDebug(LiveMarker marker) : marker_(std::move(marker)), armed_(marker_.node >= 0) {}
    struct View {
        std::string run, message;
        bool paused = false, boundary = false, can_capture = false, capturing = false;
        int sequence = 0;
        std::vector<std::shared_ptr<const LiveCall>> calls;
    };
    View Read() const { std::lock_guard lock(mutex_); return view_; }
    void Bind(const std::string& id, const std::vector<BuiltModuleProvenance>& modules);
    bool Armed() const { return armed_.load(); }
    void Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch);
    void ObserveBackward(size_t index, const Tensor& gradient, int epoch, int batch);
    void EndPass();
    struct Page {
        int sequence;
        bool output;
        size_t start;
        std::vector<float> data;
        std::string error;
    };
    void RequestPage(int sequence, bool output, size_t offset);
    std::shared_ptr<const Page> ReadPage(bool output) const;
    void Release(bool next);
    void Boundary(bool confirmed, bool can_capture);
    void RequestSample();
    bool TakeRequest();
    void Sample(size_t index, const Tensor& input, const Tensor& output, int epoch, int step);
    void FinishSample(const std::string& error);
    void Finish();
    const LiveMarker& Marker() const { return marker_; }
private:
    std::shared_ptr<const LiveCall> Copy(size_t index, const Tensor* in, const Tensor& out, int epoch, int batch);
    void StopAt(size_t index, const Tensor* input, const Tensor& output, int epoch, int batch);
    size_t invocation_ = 0;
    std::shared_ptr<Page> pending_[2];
    std::shared_ptr<const Page> pages_[2];
    LiveMarker marker_;
    std::atomic<bool> armed_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    View view_;
    std::vector<size_t> targets_;
    std::vector<std::pair<int,std::string>> modules_;
    bool step_ = false, visited_ = false, request_ = false;
    std::vector<std::shared_ptr<const LiveCall>> sample_;
};
} // namespace cyxwiz
