#include "studio_live_debug.h"
#include "debug_host_read.h"
#include "model_builder.h"
#include "tensor_watch.h"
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
std::vector<float> ReadPageValues(const Tensor& tensor, size_t start) {
    const auto size = tensor.NumElements();
    if (start >= size) throw std::out_of_range("Outside this tensor");
    std::vector<float> page(std::min<size_t>(64, size - start));
    const af::array flat = tensor.GetRowMajorFlatArray();
    ReadDebugValues(flat(af::seq(double(start), double(start + page.size() - 1))),
                    page.data(), "StudioLiveDebug", "paused tensor page");
    return page;
}
} // namespace

void StudioLiveDebug::Bind(const std::string& id, const std::vector<BuiltModuleProvenance>& modules) {
    std::lock_guard lock(mutex_);
    view_.run = id;
    bindings_.resize(modules.size());
    size_t missing = 0;
    for (const auto& p : modules) {
        if (!p.module_index || *p.module_index >= modules.size()) continue;
        const auto index = *p.module_index;
        if (modules_.size() <= index) modules_.resize(index+1, {-1, {}});
        modules_[index] = {p.node_id, p.node_name};
    }
    for (const auto& w : marker_.watches) {
        if (!w.rule.enabled) continue;
        bool bound = false;
        for (const auto& p : modules) {
            if (p.node_id != w.node || p.compiled_layer_index != w.layer ||
                !p.module_index || *p.module_index >= bindings_.size()) continue;
            bindings_[*p.module_index].rule[w.backward] = w.rule;
            directions_[w.backward] = true;
            bound = true;
        }
        if (!bound) ++missing;
    }
    if (missing) view_.coverage = std::to_string(missing) + " enabled watches have no observable module.";
    if (!directions_[0] && !directions_[1]) {
        armed_ = false;
        if (missing) view_.message = "No observable module. Training continues.";
    }
}

void StudioLiveDebug::BeginBatch(int completed_updates, size_t samples, bool spatial) {
    ++generation_;
    samples_ = samples;
    spatial_ = spatial;
    updates_ = completed_updates;
}

std::shared_ptr<LiveCall> StudioLiveDebug::Copy(size_t index, const Tensor* in, const Tensor& out,
                                                      int epoch, int batch) {
    auto call = std::make_shared<LiveCall>();
    call->module = index;
    call->node = modules_.at(index).first;
    call->name = modules_[index].second;
    call->epoch = epoch;
    call->batch = batch;
    call->backward = !in;
    call->invocation = bindings_[index].calls[!in];
    call->order = order_;
    call->updates = updates_;
    if (in) call->input = Preview(*in);
    call->output = Preview(out);
    return call;
}

void StudioLiveDebug::Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch) {
    if (Watching(false)) StopAt(index, &input, output, epoch, batch);
}

void StudioLiveDebug::ObserveBackward(size_t index, const Tensor& gradient, int epoch, int batch) {
    if (Watching(true)) StopAt(index, nullptr, gradient, epoch, batch);
}

void StudioLiveDebug::StopAt(size_t index, const Tensor* input, const Tensor& output, int epoch, int batch) {
    if (!armed_ || index >= modules_.size()) return;
    const bool backward = !input;
    auto& binding = bindings_[index];
    const auto invocation = ++binding.calls[backward];
    ++order_;
    const auto& rule = binding.rule[backward];
    bool stepping;
    {
        std::lock_guard lock(mutex_);
        stepping = step_;
    }
    if (!stepping && !rule) return;
    visited_ = true;
    const Identity key{index, backward, invocation};
    std::optional<int> offset;
    if (!stepping) {
        offset = tensor_watch::Match(output, rule->condition, rule->threshold);
        if (!offset) {
            // Bound history independently of model depth and recurrent call count.
            // Only the same slot of the immediately preceding batch is comparable.
            if (history_.size() < 64 || history_.contains(key))
                history_.insert_or_assign(key, Prior{epoch, batch, int(output.GetDataType()), generation_, Preview(output)});
            return;
        }
    }
    auto call = Copy(index, input, output, epoch, batch);
    if (offset) {
        call->match = *offset;
        call->rule = *rule;
        const size_t j = *offset;
        if (j < call->output.data.size()) call->value = call->output.data[j];
        else {
            call->match_page = ReadPageValues(output, j / 64 * 64);
            call->value = call->match_page[j % 64];
        }
        const auto& shape = call->output.shape;
        if (samples_ && !shape.empty()) {
            if (spatial_ && shape.size() == 4) {
                if (shape.back() == samples_) call->sample = j % samples_;
            } else if (shape.front() == samples_)
                call->sample = j / (output.NumElements() / samples_);
        }
        const auto it = history_.find(key);
        if (it != history_.end()) {
            const auto& old = it->second;
            if (old.generation + 1 == generation_ && old.type == int(output.GetDataType()) &&
                old.values.shape == shape && j < old.values.data.size()) {
                call->prior = old.values.data[j];
                call->prior_epoch = old.epoch;
                call->prior_batch = old.batch;
            }
        }
    }
    std::unique_lock lock(mutex_);
    if (!armed_) return;
    if (!stepping) view_.calls.clear();
    // Keep the first matched coordinate reachable when stepping through a long pass.
    if (view_.calls.size() == 32)
        view_.calls.erase(view_.calls.begin() + (view_.calls.front()->match >= 0 ? 1 : 0));
    view_.calls.push_back(call);
    ++view_.sequence;
    view_.paused = true;
    view_.message = input ? "Paused after forward" : "Paused before backward";
    spdlog::info("Studio Debugger: {} {} node {} module {} epoch {} batch {} call {} order {} match {} value {}",
                 view_.run, view_.message, call->node, index, epoch, batch, invocation, order_, call->match, call->value);
    // Only the training thread can access the tensors. A release invalidates both
    // queued reads and any response in flight, even if the same layer runs again.
    while (view_.paused) {
        wake_.wait(lock, [&] { return !view_.paused || pending_[0] || pending_[1]; });
        if (!view_.paused) break;
        auto page = std::move(pending_[pending_[0] ? 0 : 1]);
        const Tensor& tensor = page->output ? output : *input;
        lock.unlock();
        try {
            page->data = ReadPageValues(tensor, page->start);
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
    if (!view_.paused || view_.sequence != sequence || (!output && view_.calls.back()->backward)) return;
    const size_t start = offset / 64 * 64;
    if (pages_[output] && pages_[output]->start == start) return;
    pending_[output] = std::make_shared<Page>(Page{sequence, output, start, {}, {}});
    wake_.notify_all();
}

std::shared_ptr<const StudioLiveDebug::Page> StudioLiveDebug::ReadPage(bool output) const {
    std::lock_guard lock(mutex_);
    return pages_[output];
}

void StudioLiveDebug::EndPass(bool backward) {
    order_ = 0;
    for (auto& binding : bindings_) binding.calls[backward] = 0;
    std::lock_guard lock(mutex_);
    if (!armed_) return;
    // A skipped forward branch must not cancel the incoming gradient hook.
    if (!backward && directions_[1] && !step_) return;
    if (step_ || !visited_) {
        armed_ = false;
        view_.message = step_ ? (backward ? "Backward pass complete" : "Forward pass complete")
                              : "This path bypassed all watched layers. Training continues.";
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
    if (index < modules_.size() && sample_.size() < 32) {
        auto call = Copy(index, &in, out, epoch, step);
        call->order = 0;
        call->invocation = 1 + std::count_if(sample_.begin(), sample_.end(),
                                            [index](const auto& item) { return item->module == index; });
        sample_.push_back(std::move(call));
    }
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
    if (view_.message.empty() && (directions_[0] || directions_[1])) view_.message = "Training ended without a hit";
}
} // namespace cyxwiz
