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
        if (p.node_id == marker_.node && p.compiled_layer_index == marker_.layer) target_ = index;
    }
    if (armed_ && !target_) {
        armed_ = false;
        view_.message = "No observable module for this marker. Training continues.";
    }
}

std::shared_ptr<const LiveCall> StudioLiveDebug::Copy(size_t index, const Tensor& in, const Tensor& out,
                                                      int epoch, int batch) {
    auto call = std::make_shared<LiveCall>();
    call->module = index;
    call->node = modules_.at(index).first;
    call->name = modules_[index].second;
    call->epoch = epoch;
    call->batch = batch;
    call->input = Preview(in);
    call->output = Preview(out);
    return call;
}

void StudioLiveDebug::Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch) {
    if (!armed_ || index >= modules_.size()) return;
    bool stepping;
    {
        std::lock_guard lock(mutex_);
        stepping = step_;
    }
    if (!stepping && (target_ != index || visited_)) return;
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
    view_.message = "Paused after forward";
    spdlog::info("Studio Debugger: {} stopped after node {} module {} epoch {} batch {}",
                 view_.run, call->node, index, epoch, batch);
    wake_.wait(lock, [&] { return !view_.paused; });
}

void StudioLiveDebug::EndForward() {
    std::lock_guard lock(mutex_);
    if (!armed_) return;
    if (step_ || !visited_) {
        armed_ = false;
        view_.message = step_ ? "Forward pass complete" : "This path bypassed the marked layer. Training continues.";
        step_ = false;
    }
    visited_ = false;
}

void StudioLiveDebug::Release(bool next) {
    std::lock_guard lock(mutex_);
    if (next && !view_.paused) return;
    step_ = next;
    armed_ = next;
    if (view_.paused) view_.message = next ? "Stepping forward" : "Continued";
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
    if (index < modules_.size() && sample_.size() < 32) sample_.push_back(Copy(index, in, out, epoch, step));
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
