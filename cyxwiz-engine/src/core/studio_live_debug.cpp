#include "studio_live_debug.h"
#include "rolling_capture.h"
#include <chrono>
#include "studio_health.h"
#include "studio_pin_binding.h"
#include "debug_host_read.h"
#include "model_builder.h"
#include "tensor_watch.h"
#include <algorithm>
#include <spdlog/spdlog.h>
#include <fmt/format.h>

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

void StudioLiveDebug::Bind(const std::string& id, const std::vector<BuiltModuleProvenance>& modules,
                           const TrainingConfiguration* config) {
    std::lock_guard lock(mutex_);
    view_.run = id;
    if (health_session) health_session->Bind(id, modules, marker_.graph);
    const bool graph = config && config->RunsOnGraphRuntime();
    on_pictures_.clear();
    if (graph)
        for (const CompiledGraphNode& node : config->graph_plan.nodes)
            if (node.on_pictures) on_pictures_.insert(node.node_id);
    bindings_.resize(modules.size());
    for (const auto& p : modules) {
        if (!p.module_index || *p.module_index >= modules.size()) continue;
        const auto index = *p.module_index;
        if (modules_.size() <= index) modules_.resize(index+1, {-1, {}});
        modules_[index] = {p.node_id, p.node_name};
        auto& b = bindings_[index];
        b.layer = p.compiled_layer_index;
        b.discrete = p.node_type == gui::NodeType::Embedding;
        if (marker_.watches.empty()) continue;
        by_node_.try_emplace(p.node_id, index);
        if (const auto* node = marker_.graph.Find(p.node_id)) {
            b.output = StudioBoundaryPin(marker_.graph, *node, false);
            b.input = StudioBoundaryPin(marker_.graph, *node, true);
        }
    }
    // Adapter modules may share one canvas node. Only the outer boundaries
    // correspond to that node's pins on the sequential path.
    for (size_t i = 1; i < modules_.size(); ++i) {
        if (modules_[i].first == modules_[i-1].first && bindings_[i].layer == bindings_[i-1].layer)
            bindings_[i].first = bindings_[i-1].last = false;
    }
    size_t missing = 0;
    for (const auto& w : marker_.watches) {
        auto& coverage = view_.pins.emplace_back();
        if (!w.rule.enabled) {
            coverage.status = PinStatus::Muted;
            continue;
        }
        pin_mode_ |= w.pin >= 0 || w.returning || w.call != 0;
        const auto* node = marker_.graph.Find(w.node);
        const bool directed = w.pin < 0 || (node && std::any_of(node->pins.begin(), node->pins.end(),
            [&](auto port) { return port[0] == !w.returning && port[1] == w.pin; }));
        bool bound = false;
        if (directed && (!w.returning || w.backward) && w.call >= 0) {
            if (graph && w.layer == kGraphWatch && w.pin >= 0) {
                const auto& ops = config->graph_op_node_ids;
                bound = std::find(ops.begin(), ops.end(), w.node) != ops.end();
            }
            for (size_t i = 0; i < modules_.size(); ++i) {
                auto& b = bindings_[i];
                if (modules_[i].first != w.node || b.layer != w.layer) continue;
                if (!graph && w.pin >= 0 &&
                    !(w.returning ? b.first && b.input == w.pin : b.last && b.output == w.pin)) continue;
                b.rule[w.backward] = w.rule;
                bound = true;
            }
        }
        if (bound) directions_[w.backward] = true;
        else {
            coverage.status = PinStatus::Unbound;
            ++missing;
        }
    }
    if (rolling) {
        bool available = false;
        for (size_t i=0; i<marker_.watches.size(); ++i) {
            const auto& w = marker_.watches[i];
            if (w.rule.enabled && view_.pins[i].status != PinStatus::Unbound &&
                rolling->Accepts(w.node, w.pin, w.backward, w.returning, w.call) &&
                rolling->Target().call == w.call && rolling->Target().rule.condition == w.rule.condition &&
                rolling->Target().rule.threshold == w.rule.threshold) available = true;
        }
        rolling->Bind(id, marker_.graph, available);
    }
    if (missing) view_.coverage = std::to_string(missing) + " watch target(s) unavailable in this model.";
    if (!directions_[0] && !directions_[1]) {
        armed_ = false;
        if (missing) view_.message = "No observable target. Training continues.";
    }
}

void StudioLiveDebug::Unsupported(const char* reason) {
    std::lock_guard lock(mutex_);
    armed_ = false;
    view_.message = reason;
    if (rolling) rolling->Bind(view_.run, marker_.graph, false);
    for (auto& p : view_.pins)
        if (p.status != PinStatus::Muted && p.status != PinStatus::Unbound)
            p.status = PinStatus::Unsupported;
}

void StudioLiveDebug::Report(int node, int pin, bool backward, bool returning, PinStatus status,
                             int epoch, int batch, size_t call) {
    std::lock_guard lock(mutex_);
    for (size_t i = 0; i < marker_.watches.size(); ++i) {
        const auto& w = marker_.watches[i];
        auto& p = view_.pins[i];
        if (!w.rule.enabled || w.node != node || w.backward != backward ||
            p.status == PinStatus::Unbound) continue;
        if (status != PinStatus::Skipped &&
            ((w.pin >= 0 && w.pin != pin) || w.returning != returning ||
             (call && w.call && size_t(w.call) != call))) continue;
        p = {status, epoch, batch, call};
    }
}

void StudioLiveDebug::Skipped(int node, int epoch, int batch) {
    if (Watching(true)) Report(node, -1, true, false, PinStatus::Skipped, epoch, batch);
}

void StudioLiveDebug::BeginBatch(int completed_updates, size_t samples, bool spatial, int epoch, int batch) {
    ++generation_;
    if (rolling) rolling->BeginBatch(epoch, batch, completed_updates);
    samples_ = samples;
    spatial_ = spatial;
    updates_ = completed_updates;
    if (pin_mode_) {
        std::lock_guard lock(mutex_);
        for (auto& p : view_.pins)
            if (p.status != PinStatus::Muted && p.status != PinStatus::Unbound)
                p = {};
    }
}

std::shared_ptr<LiveCall> StudioLiveDebug::Copy(size_t index, const Tensor* in, const Tensor& out,
                                                      int epoch, int batch) {
    auto call = std::make_shared<LiveCall>();
    call->module = index;
    if (index < modules_.size()) {
        call->node = modules_[index].first;
        call->name = modules_[index].second;
        call->invocation = bindings_[index].calls[!in];
    }
    call->epoch = epoch;
    call->batch = batch;
    call->backward = !in;
    call->order = order_;
    call->updates = updates_;
    if (in) call->input = Preview(*in);
    call->output = Preview(out);
    return call;
}

void StudioLiveDebug::Observe(size_t index, const Tensor& input, const Tensor& output, int epoch, int batch) {
    if (!Watching(false) || index >= modules_.size()) return;
    const auto& b = bindings_[index];
    if (pin_mode_ && !b.last) return;
    StopAt(index, &input, output, epoch, batch,
           {modules_[index].first, pin_mode_ ? b.output : -1, false, false, pin_mode_});
}

void StudioLiveDebug::ObserveBackward(size_t index, const Tensor& gradient, int epoch, int batch) {
    if (Watching(true)) SequentialPin(index, false, gradient, epoch, batch);
}

void StudioLiveDebug::SequentialPin(size_t index, bool returning, const Tensor& value, int epoch, int batch) {
    if (!Watching(true) || index >= modules_.size()) return;
    const auto& b = bindings_[index];
    if (pin_mode_ && !(returning ? b.first : b.last)) return;
    const int pin = pin_mode_ ? (returning ? b.input : b.output) : -1;
    const int node = modules_[index].first;
    if (returning && b.discrete) {
        Report(node, pin, true, true, PinStatus::NoDerivative, epoch, batch);
        return;
    }
    StopAt(index, nullptr, value, epoch, batch, {node, pin, true, returning, pin_mode_});
}

void StudioLiveDebug::GraphPin(int node, int pin, bool backward, bool returning, const Tensor* input,
                               const Tensor* value, int epoch, int batch, int source, int output,
                               const char* reason, int slot, size_t source_call) {
    if (!Watching(backward)) return;
    const auto it = by_node_.find(node);
    const size_t index = it == by_node_.end() ? kGraphWatch : it->second;
    const std::string_view note(reason ? reason : "");
    const bool discrete = returning && index != kGraphWatch && bindings_[index].discrete;
    if (!note.empty() || discrete || !value || !value->NumElements()) {
        const auto status = note == "Unwired" ? PinStatus::Unwired :
            discrete || note == "No derivative" ? PinStatus::NoDerivative :
            note == "Unused output, zero fill" ? PinStatus::ZeroFill : PinStatus::Unavailable;
        Report(node, pin, backward, returning, status, epoch, batch);
        return;
    }
    StopAt(index, input, *value, epoch, batch, {node, pin, backward, returning, false, source, output, slot, source_call});
}

void StudioLiveDebug::StopAt(size_t index, const Tensor* input, const Tensor& output, int epoch,
                             int batch, const Point& point) {
    if (!armed_) return;
    const bool backward = point.backward;
    if (pin_mode_ && (output.Shape().empty() || !output.NumElements())) {
        Report(point.node, point.pin, backward, point.returning, PinStatus::Unavailable, epoch, batch);
        return;
    }
    const auto invocation = pin_mode_ ?
        ++pin_calls_[{point.node, point.pin, backward, point.returning}] : ++bindings_[index].calls[backward];
    ++order_;
    std::optional<WatchRule> rule;
    bool stepping;
    {
        std::lock_guard lock(mutex_);
        stepping = step_;
        if (!pin_mode_) rule = bindings_[index].rule[backward];
        else for (size_t i = 0; i < marker_.watches.size(); ++i) {
            const auto& w = marker_.watches[i];
            if (w.rule.enabled && w.node == point.node && w.backward == backward &&
                w.returning == point.returning && (w.pin < 0 || w.pin == point.pin) &&
                (w.call == 0 || size_t(w.call) == invocation) && view_.pins[i].status != PinStatus::Unbound) {
                rule = w.rule;
                break;
            }
        }
    }
    const bool follow = rolling && rolling->Following();
    const auto observe = [&](const LiveCall* hit) {
        if (!rolling || !rolling->Accepts(point.node, point.pin, backward, point.returning, invocation)) return;
        rolling::Row row{epoch, batch, updates_, int(invocation), int(order_), point.source,
                         point.source_pin, int(point.source_call), point.slot,
                         index == kGraphWatch ? -1 : int(index)};
        try {
            rolling->Observe(output, row, hit);
        } catch (const std::exception& e) {
            spdlog::warn("Rolling capture ended: {}", e.what());
            EndRolling();
        }
    };
    if (follow) {
        observe(nullptr);
        return;
    }
    if (!stepping && !rule) return;
    visited_ = true;
    const Identity key{index, point.node, point.pin, point.returning, backward, invocation};
    std::optional<int> offset;
    if (!stepping) {
        offset = tensor_watch::Match(output, rule->condition, rule->threshold);
        if (!offset) {
            observe(nullptr);
            Report(point.node, point.pin, backward, point.returning, PinStatus::NoMatch, epoch, batch, invocation);
            // Bound history independently of model depth and recurrent call count.
            // Only the same slot of the immediately preceding batch is comparable.
            if (history_.size() < 64 || history_.contains(key))
                history_.insert_or_assign(key, Prior{epoch, batch, int(output.GetDataType()), generation_, Preview(output)});
            return;
        }
    }
    auto call = Copy(index, input, output, epoch, batch);
    call->node = point.node;
    if (index == kGraphWatch)
        if (const auto* n = marker_.graph.Find(point.node)) call->name = n->name;
    call->invocation = invocation;
    call->backward = backward;
    call->returning = point.returning;
    call->pin = point.pin;
    call->mapped = point.mapped;
    call->source = point.source;
    call->source_pin = point.source_pin;
    call->slot = point.slot;
    call->source_call = point.source_call;
    if (call->name == "Dense N" && !point.returning && !call->output.shape.empty())
        call->name = "Dense " + std::to_string(call->output.shape.back());
    Report(point.node, point.pin, backward, point.returning,
           stepping ? PinStatus::Stepped : PinStatus::Matched, epoch, batch, invocation);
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
            if ((spatial_ || on_pictures_.contains(point.node)) && shape.size() == 4) {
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
    if (offset) observe(call.get());
    std::unique_lock lock(mutex_);
    if (!armed_) return;
    if (!stepping) view_.calls.clear();
    // Keep the first matched coordinate reachable when stepping through a long pass.
    if (view_.calls.size() == 32)
        view_.calls.erase(view_.calls.begin() + (view_.calls.front()->match >= 0 ? 1 : 0));
    view_.calls.push_back(call);
    ++view_.sequence;
    view_.paused = true;
    view_.message = !backward ? "Paused after forward" :
        point.returning ? "Paused on return before accumulation" : "Paused before backward";
    const std::string owner = index == kGraphWatch ? "graph operation" : "module " + std::to_string(index);
    const std::string port = point.pin < 0 ? "module only" :
        (point.returning ? "IN " : "OUT ") + std::to_string(point.pin);
    const std::string match = stepping ? "step" :
        fmt::format("match {} value {}", call->match, call->value);
    spdlog::info("Studio Debugger: {} {} node {} {} epoch {} batch {} call {} order {} {} {}",
                 view_.run, view_.message, call->node, owner, epoch, batch, invocation, order_, match, port);
    // Only the training thread can access the tensors. A release invalidates both
    // queued reads and any response in flight, even if the same layer runs again.
    const auto paused_at = std::chrono::steady_clock::now();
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
    const std::chrono::duration<double> held = std::chrono::steady_clock::now() - paused_at;
    held_seconds_ += held.count();
    if (rolling) rolling->PausedFor(held.count() * 1000.0);
}

void StudioLiveDebug::RequestPage(int sequence, bool output, size_t offset) {
    std::lock_guard lock(mutex_);
    if (!view_.paused || view_.sequence != sequence || (!output && view_.calls.back()->input.shape.empty())) return;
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
    pin_calls_.clear();
    for (auto& binding : bindings_) binding.calls[backward] = 0;
    std::lock_guard lock(mutex_);
    if (!armed_) return;
    if (pin_mode_) {
        for (size_t i = 0; i < view_.pins.size(); ++i) {
            auto& status = view_.pins[i].status;
            if (marker_.watches[i].backward == backward && status == PinStatus::Waiting)
                status = PinStatus::Unobserved;
        }
        if (rolling) {
            auto status = PinStatus::Unobserved;
            for (size_t i=0; i<marker_.watches.size(); ++i) {
                const auto& w = marker_.watches[i];
                if (rolling->Accepts(w.node, w.pin, w.backward, w.returning, w.call))
                    status = view_.pins[i].status;
            }
            if (rolling->EndPass(backward, status)) {
                armed_ = false;
                view_.message = "Rolling interval complete. Training continues.";
            }
        }
        if (!step_) {
            visited_ = false;
            return; // Routing can change on the next batch.
        }
    }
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

void StudioLiveDebug::Release(bool next, bool follow) {
    std::lock_guard lock(mutex_);
    if ((next || follow) && !view_.paused) return;
    if (follow && (next || !rolling)) return;
    if (rolling && !rolling->Resume(follow)) return;
    step_ = next;
    armed_ = next || follow;
    if (view_.paused) view_.message = next ? "Stepping" : "Continued";
    if (!next)
        for (auto& p : view_.pins)
            if (p.status == PinStatus::Waiting) p.status = PinStatus::Unobserved;
    for (auto& page : pages_) page.reset();
    for (auto& request : pending_) request.reset();
    view_.paused = false;
    wake_.notify_all();
}

void StudioLiveDebug::EndRolling() {
    std::lock_guard lock(mutex_);
    if (!rolling) return;
    if (rolling->Following()) armed_ = false;
    rolling->End();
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
    if (rolling) rolling->Finish();
    Release(false);
    if (health_session) health_session->Finish();
    Boundary(false, false);
    std::lock_guard lock(mutex_);
    if (view_.message.empty() && (directions_[0] || directions_[1])) view_.message = "Training ended without a hit";
}
} // namespace cyxwiz
