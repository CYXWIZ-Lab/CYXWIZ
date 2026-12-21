#include "studio_live_debug.h"
#include "debug_host_read.h"
#include "model_builder.h"
#include <algorithm>
#include <spdlog/spdlog.h>

namespace cyxwiz {
namespace {
LiveValues Preview(const Tensor& t) {
    LiveValues result;
    result.shape = t.Shape();
    const auto count = std::min<size_t>(t.NumElements(), 512);
    if (count) {
        result.data.resize(count);
        const af::array flat = t.GetRowMajorFlatArray();
        ReadDebugValues(flat(af::seq(0, static_cast<int>(count)-1)), result.data.data(),
                        "StudioLiveDebug", "selected call preview");
    }
    return result;
}
bool Matches(const Tensor& output, const LiveMarker& marker) {
    if (!marker.condition) return true;
    const af::array flat = output.GetRowMajorFlatArray();
    const auto value = marker.condition == 1 ? af::max(flat, 0) : af::max((af::isNaN(flat) || af::isInf(flat)).as(f32), 0);
    float result = 0;
    ReadDebugValues(value, &result, "StudioLiveDebug", "breakpoint condition");
    return marker.condition == 1 ? result > marker.threshold : result != 0;
}
} // namespace

void StudioLiveDebug::Bind(const std::string& id, const std::vector<BuiltModuleProvenance>& modules) {
    std::lock_guard lock(mutex_);
    view_.run = id;
    for (const auto& p : modules) {
        if (!p.module_index || *p.module_index >= modules.size()) continue;
        const auto index = *p.module_index;
        if (modules_.size() <= index) modules_.resize(index+1, {-1, {}});
        modules_[index] = {p.node_id, p.node_name};
        if ((p.node_id == marker_.node && p.compiled_layer_index == marker_.layer) ||
            std::any_of(marker_.watches.begin(), marker_.watches.end(), [&](const auto& key) {
                return key.first == p.node_id && key.second == p.compiled_layer_index;
            })) targets_.push_back(index);
    }
    if (armed_ && targets_.empty()) {
        armed_ = false;
        view_.message = "No observable module for this marker. Training continues.";
    }
}

std::shared_ptr<const LiveCall> StudioLiveDebug::Copy(size_t index, const Tensor* in, const Tensor& out,
                                                      int epoch, int batch) {
    auto call = std::make_shared<LiveCall>();
    call->module = index;
    call->node = modules_.at(index).first;
    call->name = modules_[index].second;
    call->epoch = epoch;
    call->batch = batch;
    call->backward = !in;
    call->invocation = invocation_;
    if (in) call->input = Preview(*in);
    call->output = Preview(out);
    return call;
}

void StudioLiveDebug::Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch) {
    if (!marker_.backward) StopAt(index, &input, output, epoch, batch);
}

void StudioLiveDebug::ObserveBackward(size_t index, const Tensor& gradient, int epoch, int batch) {
    if (marker_.backward) StopAt(index, nullptr, gradient, epoch, batch);
}

void StudioLiveDebug::StopAt(size_t index, const Tensor* input, const Tensor& output, int epoch, int batch) {
    if (!armed_ || index >= modules_.size()) return;
    ++invocation_;
    bool stepping;
    {
        std::lock_guard lock(mutex_);
        stepping = step_;
    }
    if (!stepping && std::find(targets_.begin(), targets_.end(), index) == targets_.end()) return;
    visited_ = true;
    if (!stepping && !Matches(output, marker_)) return;
    const auto call = Copy(index, input, output, epoch, batch);
    std::unique_lock lock(mutex_);
    if (!armed_) return;
    if (!stepping) view_.calls.clear();
    if (view_.calls.size() == 32) view_.calls.erase(view_.calls.begin());
    view_.calls.push_back(call);
    ++view_.sequence;
    view_.paused = true;
    view_.message = input ? "Paused after forward" : "Paused before backward";
    spdlog::info("Studio Debugger: {} {} node {} module {} epoch {} batch {} call {}",
                 view_.run, view_.message, call->node, index, epoch, batch, invocation_);
    // Only the training thread can access the tensors. A release invalidates both
    // queued reads and any response in flight, even if the same layer runs again.
    while (view_.paused) {
        wake_.wait(lock, [&] { return !view_.paused || pending_[0] || pending_[1]; });
        if (!view_.paused) break;
        auto page = std::move(pending_[pending_[0] ? 0 : 1]);
        const Tensor& tensor = page->output ? output : *input;
        lock.unlock();
        try {
            const auto size = tensor.NumElements();
            if (page->start >= size) throw std::out_of_range("Outside this tensor");
            const auto length = std::min<size_t>(64, size - page->start);
            page->data.resize(length);
            const af::array flat = tensor.GetRowMajorFlatArray();
            ReadDebugValues(flat(af::seq(double(page->start), double(page->start + length - 1))),
                            page->data.data(), "StudioLiveDebug", "paused tensor page");
        } catch (const std::exception& e) {
            page->data.clear();
            page->error = e.what();
        }
        lock.lock();
        if (view_.paused && view_.sequence == page->sequence) pages_[page->output] = page;
    }
}

void StudioLiveDebug::RequestPage(int sequence, bool output, size_t offset) {
    std::lock_guard lock(mutex_);
    if (!view_.paused || view_.sequence != sequence || (!output && marker_.backward)) return;
    const size_t start = offset / 64 * 64;
    if (pages_[output] && pages_[output]->start == start) return;
    pending_[output] = std::make_shared<Page>(Page{sequence, output, start, {}, {}});
    wake_.notify_all();
}

std::shared_ptr<const StudioLiveDebug::Page> StudioLiveDebug::ReadPage(bool output) const {
    std::lock_guard lock(mutex_);
    return pages_[output];
}

void StudioLiveDebug::EndPass() {
    invocation_ = 0;
    std::lock_guard lock(mutex_);
    if (!armed_) return;
    if (step_ || !visited_) {
        armed_ = false;
        view_.message = step_ ? (marker_.backward ? "Backward pass complete" : "Forward pass complete") : "This path bypassed the marked layer. Training continues.";
        step_ = false;
    }
    visited_ = false;
}

void StudioLiveDebug::Release(bool next) {
    std::lock_guard lock(mutex_);
    if (next && !view_.paused) return;
    step_ = next;
    armed_ = next;
    if (view_.paused) view_.message = next ? "Stepping" : "Continued";
    for (auto& page : pages_) page.reset();
    for (auto& request : pending_) request.reset();
    view_.paused = false;
    wake_.notify_all();
}

void StudioLiveDebug::Boundary(bool confirmed, bool can_capture) {
    std::lock_guard lock(mutex_);
    view_.boundary = confirmed;
    view_.can_capture = confirmed && can_capture;
    if (!confirmed) request_ = false;
}
void StudioLiveDebug::RequestSample() {
    std::lock_guard lock(mutex_);
    if (view_.can_capture && !view_.capturing) request_ = true;
}
bool StudioLiveDebug::TakeRequest() {
    std::lock_guard lock(mutex_);
    if (!request_) return false;
    view_.capturing = true;
    request_ = false;
    sample_.clear();
    return true;
}
void StudioLiveDebug::Sample(size_t index, const Tensor& in, const Tensor& out, int epoch, int step) {
    if (index < modules_.size() && sample_.size() < 32) sample_.push_back(Copy(index, &in, out, epoch, step));
}
void StudioLiveDebug::FinishSample(const std::string& error) {
    std::lock_guard lock(mutex_);
    view_.capturing = false;
    view_.calls = error.empty() ? std::move(sample_) : decltype(sample_){};
    ++view_.sequence;
    view_.message = error.empty() ? "Evaluation capture (no update)" : error;
}
void StudioLiveDebug::Finish() {
    Release(false);
    Boundary(false, false);
    std::lock_guard lock(mutex_);
    if (view_.message.empty() && marker_.node >= 0) view_.message = "Training ended without a hit";
}
} // namespace cyxwiz
