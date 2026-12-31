#include "update_capture.h"

#include "debug_host_read.h"
#include "model_builder.h"
#include "studio_optimizer_presentation.h"

#include <cyxwiz/optimizers/sgd.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz::update_history {
namespace {
using Clock = std::chrono::steady_clock;
double Elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Row-major flattening may need a device transpose. Bound that temporary
// too, even though only the prefix is ever transferred to the host.
bool Supported(const Tensor& t) {
    return t.GetDataType() == DataType::Float32 && !t.Shape().empty() && t.Shape().size() <= 16 &&
           t.NumElements() && t.NumElements() <= (size_t{1} << 20);
}

std::vector<float> Prefix(const Tensor& t) {
    if (!Supported(t)) return {};
    const size_t n = std::min(kValues, t.NumElements());
    std::vector<float> out(n);
    const auto flat = t.GetRowMajorFlatArray();
    if (n == t.NumElements()) ReadDebugValues(flat, out.data(), "StudioExplainUpdate", "optimizer step");
    else ReadDebugValues(flat(af::seq(0, static_cast<int>(n) - 1)), out.data(), "StudioExplainUpdate",
                         "optimizer step prefix");
    return out;
}

float Scalar(const Tensor& t) {
    if (t.NumElements() != 1 || !Supported(t)) throw std::runtime_error("Invalid optimizer scalar");
    return Prefix(t).front();
}

Parameter* Find(Step& step, const std::string& name) {
    for (auto& p : step.parameters)
        if (p.name == name) return &p;
    return nullptr;
}

void Moments(const Optimizer& optimizer, const OptimizerState& state, Parameter& p) {
    const auto& tensors = state.tensors;
    if (const auto* adam = dynamic_cast<const AdamOptimizer*>(&optimizer)) {
        p.no_decay = adam->GetNoDecayParameters().count(p.name) != 0;
        const auto m = tensors.find("first_moment/" + p.name);
        const auto v = tensors.find("second_moment/" + p.name);
        const auto step = tensors.find("parameter_step/" + p.name);
        if (step == tensors.end() && m == tensors.end() && v == tensors.end()) {
            // Adam initializes a parameter on its first contributing step.
            p.first.assign(p.before.size(), 0);
            p.second.assign(p.before.size(), 0);
            p.step = 1;
        } else if (m != tensors.end() && v != tensors.end() && step != tensors.end() &&
                   step->second.GetDataType() == DataType::Int32 && step->second.NumElements() == 1 &&
                   m->second.Shape() == p.shape && v->second.Shape() == p.shape) {
            const ScopedArrayFireHostSyncAttribution scope(ArrayFireHostSyncCategory::DebugSampleDump,
                                                          "StudioExplainUpdate");
            const int previous = step->second.ReadData<int32_t>()[0];
            if (previous < 0 || previous == std::numeric_limits<int>::max()) return;
            p.step = previous + 1;
            p.first = Prefix(m->second);
            p.second = Prefix(v->second);
        } else p.note = "Adam state was incomplete before this step.";
    } else if (const auto* sgd = dynamic_cast<const SGDOptimizer*>(&optimizer)) {
        p.no_decay = sgd->GetNoDecayParameters().count(p.name) != 0;
        const auto velocity = tensors.find("velocity/" + p.name);
        if (velocity == tensors.end()) p.first.assign(p.before.size(), 0);
        else if (velocity->second.Shape() == p.shape) p.first = Prefix(velocity->second);
    }
}

void PruneBranches(Step& s) {
    for (auto it = s.branches.begin(); it != s.branches.end();) {
        const auto* p = Find(s, it->first);
        const auto& a = it->second;
        if (s.accumulated != 1 || !p || p->frozen || p->gradient.empty() || a.module != p->module ||
            a.node != p->node || a.shape != p->shape || a.call != p->call || a.heads.empty())
            it = s.branches.erase(it);
        else ++it;
    }
    if (s.accumulated != 1) s.branch_note = "The first backward pass covers only part of this update.";
}
}  // namespace

void ObserveBatch(Pending& pending, int batch, bool mean, float weight, const Tensor* device_weight,
                  const std::map<std::string, Tensor>& gradients) noexcept {
    if (batch > static_cast<int>(kBatches)) return;
    try {
        const auto start = Clock::now();
        auto& s = *pending;
        s.mean = mean;
        const double denominator = !mean ? 1 : (device_weight ? Scalar(*device_weight) : weight);
        for (const auto& [name, g] : gradients) {
            if (name.size() > 256 || !Supported(g)) continue;
            Parameter* p = Find(s, name);
            if (!p) {
                if (s.parameters.size() >= kParameters) continue;
                p = &s.parameters.emplace_back();
                p->name = name;
            }
            p->batches.push_back({batch, denominator, Prefix(g)});
        }
        s.capture_ms += Elapsed(start);
    } catch (const std::exception& e) {
        pending.reset();
        spdlog::warn("Skipped optimizer window capture: {}", e.what());
    }
}

void Before(Pending& pending, IExecutableModel& model, const std::vector<BuiltModuleProvenance>& modules,
            const Optimizer& optimizer, const std::map<std::string, Tensor>& gradients,
            const OptimizerStepSettings& settings, int batch, int accumulated) noexcept {
    try {
        const auto start = Clock::now();
        auto& s = *pending;
        if (s.before_step != optimizer.GetStepCount() || batch != accumulated || s.batch != 1) {
            pending.reset();
            return;
        }
        s.last_batch = batch;
        s.accumulated = accumulated;
        s.l1 = settings.regularization_l1;
        s.l2 = settings.regularization_l2;
        s.clip = settings.grad_clip_norm;
        s.lr = optimizer.GetLearningRate();
        // ExportState is all-or-nothing and can copy host-current tensors.
        // Limit the source weight volume and count before requesting it.
        size_t space = size_t{16} << 20;
        size_t count = 0;
        bool fits = true;
        std::vector<Parameter> selected;
        // Only the compiled module is authoritative for a parameter's graph node.
        // Walk modules one at a time so this does not hold another copy of all weights.
        for (const auto& owner : modules) {
            if (!owner.module_index || owner.node_id < 0 ||
                *owner.module_index > static_cast<size_t>(std::numeric_limits<int>::max())) continue;
            const size_t index = *owner.module_index;
            auto* module = model.LayerModule(index);
            if (!module || !module->HasParameters()) continue;
            const auto stats = module->GetStateNames();
            for (const auto& [key, value] : module->GetParameters()) {
                if (std::find(stats.begin(), stats.end(), key) != stats.end()) continue;
                if (module->IsTrainable()) {
                    if (++count > 1024 || value.NumBytes() > space) fits = false;
                    else space -= value.NumBytes();
                }
                const auto name = "layer" + std::to_string(index) + "." + key;
                if (selected.size() == kParameters || !Supported(value) || name.size() > 256) {
                    ++s.omitted;
                    continue;
                }
                auto& p = selected.emplace_back();
                p.module = static_cast<int>(index);
                p.node = owner.node_id;
                p.name = name;
                p.frozen = !module->IsTrainable();
                p.shape = value.Shape();
                p.before = Prefix(value);
                if (auto* batches = Find(s, name)) p.batches = std::move(batches->batches);
                const auto g = gradients.find(name);
                if (g != gradients.end() && g->second.NumElements() == value.NumElements())
                    p.gradient = Prefix(g->second);
            }
        }
        s.parameters = std::move(selected);
        OptimizerState state;
        std::string error;
        const bool exported = (fits || !s.before_step) && optimizer.ExportState(state, error);
        if (!exported) {
            s.optimizer = "Unknown";
            s.note = fits ? "Optimizer state unavailable. Only measured values are shown."
                          : "Optimizer state exceeds the capture budget. Only measured values are shown.";
        } else {
            s.optimizer = state.optimizer_type;
            auto& h = state.hyperparameters;
            s.beta1 = h["beta1"];
            s.beta2 = h["beta2"];
            s.epsilon = h["epsilon"];
            s.weight_decay = h["weight_decay"];
            s.momentum = h["momentum"];
            s.nesterov = h["nesterov"] != 0;
            for (auto& p : s.parameters)
                if (!p.frozen && (gradients.count(p.name) || s.l1 > 0 || s.l2 > 0))
                    Moments(optimizer, state, p);
        }
        PruneBranches(s);
        s.capture_ms += Elapsed(start);
    } catch (const std::exception& e) {
        pending.reset();
        spdlog::warn("Skipped optimizer input capture: {}", e.what());
    }
}

void After(Pending pending, IExecutableModel& model, const Optimizer& optimizer,
           const std::map<std::string, Tensor>& gradients, const GradientNorm& norm, bool joint) noexcept {
    try {
        const auto start = Clock::now();
        auto& s = *pending;
        s.after_step = optimizer.GetStepCount();
        s.joint = joint;
        float scale = 1;
        if (s.clip > 0) {
            s.norm = norm.device ? Scalar(*norm.device) : norm.host;
            // Per-tensor clipping mutates the map. Joint Adam instead applies
            // this scale internally, using the norm returned by that same launch.
            if (joint) {
                const float ratio = static_cast<float>(s.clip) / (static_cast<float>(s.norm) + 1e-6f);
                scale = ratio >= 1 ? 1 : ratio;
            }
        }
        std::map<std::string, Tensor> values;
        int previous = -1;
        for (auto& p : s.parameters) {
            if (p.module != previous) {
                auto* module = model.LayerModule(static_cast<size_t>(p.module));
                if (!module) return;
                values = module->GetParameters();
                previous = p.module;
            }
            const auto key = studio_optimizer::ParseParameter(p.name);
            if (!key) return;
            const auto value = values.find(key->name);
            if (value == values.end() || value->second.Shape() != p.shape) return;
            p.after = Prefix(value->second);
            if (!p.frozen) {
                if (s.l1 <= 0 && s.l2 <= 0 && s.clip <= 0) p.applied = p.gradient;
                else if (const auto g = gradients.find(p.name); g != gradients.end()) {
                    p.applied = Prefix(g->second);
                    if (scale != 1)
                        for (float& x : p.applied) x *= scale;
                }
            }
            for (const auto* v : {&p.before, &p.after, &p.gradient, &p.first, &p.second, &p.applied})
                s.bytes += v->size() * sizeof(float);
            for (const auto& b : p.batches) s.bytes += b.gradient.size() * sizeof(float);
        }
        for (const auto& [name, a] : s.branches)
            for (const auto& head : a.heads) s.bytes += head.gradient.size() * sizeof(float);
        s.capture_ms += Elapsed(start);
        const auto save_start = Clock::now();
        if (!Save(s)) spdlog::warn("No complete optimizer update for {} epoch {}", s.run, s.epoch);
        else spdlog::info("Optimizer update {} epoch {} step {}: {} parameters, {} value bytes, "
                          "{:.3f} ms capture, {:.3f} ms save",
                          s.run, s.epoch, s.after_step, s.parameters.size(), s.bytes, s.capture_ms,
                          Elapsed(save_start));
    } catch (const std::exception& e) {
        spdlog::warn("Skipped optimizer output capture: {}", e.what());
    }
}
}  // namespace cyxwiz::update_history
