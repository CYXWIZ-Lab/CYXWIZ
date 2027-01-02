#include "language_ppo_step.h"
#include "algorithms/arrayfire_matmul.h"
#include "algorithms/arrayfire_host_materialization.h"
#include <cyxwiz/sequential.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cyxwiz::lmppo {
namespace {
void Require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
void Poll(const rollout::Hooks &h) {
    if (h.cancelled && h.cancelled()) throw std::runtime_error("PPO stopped. Candidate discarded.");
}
template <class T> af::array Upload(const std::vector<T> &x) {
    return af::array(dim_t(x.size()), x.data());
}
af::array Features(const Tensor &hidden, size_t b, size_t t, size_t prompt) {
    const auto &shape = hidden.Shape();
    Require(shape.size() == 3 && shape[0] == b && shape[1] == t && shape[2] > 0 &&
                hidden.GetDataType() == DataType::Float32,
            "PPO expects FP32 decoder states [batch, time, width].");
    auto h = hidden.GetSemanticArray();
    return af::moddims(af::array(h(af::span, af::seq(double(prompt - 1), double(t - 1)), af::span)),
                       b * (t - prompt + 1), shape[2]);
}
af::array Predict(const af::array &features, const Tensor &critic) {
    Require(critic.Shape() == std::vector<size_t>{size_t(features.dims(1))}, "PPO critic width changed.");
    return DeviceMatMul(features, critic.GetRowMajorFlatArray());
}
} // namespace
std::vector<float> Download(const af::array &a, bool checkpoint) {
    Require(a.type() == f32 && a.elements() > 0, "Unexpected PPO result shape.");
    std::vector<float> out(size_t(a.elements()));
    MaterializeArrayFireToHost(a, out.data(),
                               checkpoint ? ArrayFireHostSyncCategory::CheckpointOutput
                                          : ArrayFireHostSyncCategory::MetricScalarReadback,
                               checkpoint ? "PPO::Checkpoint" : "PPO::Report", "arrayfire_column_major");
    for (float x : out)
        Require(std::isfinite(x), "Non-finite PPO result. Update discarded.");
    return out;
}
// Rows are independent answers. Each doubling consumes only the next span
// within its own row. No host read or device dispatch per token.
af::array Gae(const af::array &rewards, const af::array &values, const af::array &tail, size_t rows,
              size_t steps, const Plan &p) {
    Require(rows && steps && steps <= 1048576 && rows <= 1048576 / steps &&
                size_t(rewards.elements()) == rows * steps && values.elements() == rewards.elements() &&
                size_t(tail.elements()) == rows,
            "PPO needs one bootstrap per answer.");
    af::array v = af::moddims(values, rows, steps);
    af::array next = af::shift(v, 0, -1);
    next(af::span, af::end) = af::flat(tail);
    af::array a = af::moddims(rewards, rows, steps) + p.gamma * next - v;
    float factor = p.gamma * p.lambda;
    for (size_t d = 1; d < steps && factor != 0.f; d *= 2) {
        auto shifted = af::shift(a, 0, -int(d));
        shifted(af::span, af::seq(double(steps - d), double(steps - 1))) = 0.f;
        a = a + factor * shifted;
        a.eval();
        factor *= factor;
    }
    return af::flat(a);
}
Terms Objective(const af::array &log_delta, const af::array &value, const af::array &old_value,
                const af::array &returns, const af::array &advantage, const Plan &p) {
    Terms t;
    t.ratio = af::exp(log_delta);
    t.hit =
        ((advantage > 0.f) && (t.ratio > 1.f + p.clip)) || ((advantage < 0.f) && (t.ratio < 1.f - p.clip));
    auto raw = t.ratio * advantage;
    t.policy = -af::select(t.hit, advantage + p.clip * af::abs(advantage), raw);
    t.dlogp = af::select(t.hit, 0.f, -raw);
    t.drift = af::expm1(log_delta) - log_delta;
    auto error = value - returns, dev = value - old_value;
    auto bounded = old_value + af::min(af::max(dev, -p.value_clip), p.value_clip) - returns;
    t.bound = (af::abs(dev) > p.value_clip) && (af::abs(bounded) > af::abs(error));
    if (p.value_clip == 0.f) t.bound = af::constant(0, value.dims(), b8);
    t.value = .5f * af::select(t.bound, bounded * bounded, error * error);
    t.dvalue = af::select(t.bound, 0.f, p.value_weight * error);
    return t;
}
Frozen Freeze(SequentialModel &model, Tensor &critic, const rollout::Batch &batch, const grpo::Layout &layout,
              const Plan &p, const rollout::Hooks &hooks) {
    const auto n = layout.actions;
    const size_t group = batch.snapshot.per_group;
    Frozen out;
    out.reward = af::constant(0, n, f32);
    out.old_value = af::constant(0, n, f32);
    out.advantage = af::constant(0, n, f32);
    const bool fresh = critic.Shape().empty();
    for (auto &c : layout.chunks) {
        Poll(hooks);
        const size_t b = c.rows.size(), l = c.length, t = c.prompt + l - 1;
        std::vector<float> scores, continuing;
        std::vector<int64_t> extended;
        for (size_t i = 0; i < b; ++i) {
            auto row = c.rows[i];
            auto &a = batch.groups[row / group].answers[row % group];
            bool cut = p.bootstrap_limit && a.stop == rollout::Stop::Limit;
            scores.push_back(cut ? 0.f : a.reward);
            continuing.push_back(cut ? 1.f : 0.f);
            if (!fresh && p.bootstrap_limit) {
                extended.insert(extended.end(), c.input.begin() + i * t, c.input.begin() + (i + 1) * t);
                extended.push_back(a.actions.back().id);
            }
        }
        af::array old = af::constant(0, b * l, f32), tail = af::constant(0, b, f32);
        if (!fresh) {
            const size_t time = t + size_t(p.bootstrap_limit);
            Tensor input({b, time}, extended.empty() ? c.input.data() : extended.data(), DataType::Int64);
            auto hidden = model.ForwardModules(input, 0, model.Size() - 1);
            auto predictions = Predict(Features(hidden, b, time, c.prompt), critic);
            old = predictions(af::seq(0, double(b * l - 1)));
            if (p.bootstrap_limit)
                tail = Upload(continuing) * af::array(predictions(af::seq(double(b * l), af::end)));
        }
        auto ids = Upload(c.positions);
        auto reward = p.beta * (Upload(c.reference) - Upload(c.old));
        auto last = af::seq(double(b * (l - 1)), double(b * l - 1));
        reward(last) = af::array(reward(last)) + Upload(scores);
        out.reward(ids) = reward;
        out.old_value(ids) = old;
        out.advantage(ids) = Gae(reward, old, tail, b, l, p);
    }
    out.returns = out.advantage + out.old_value;
    out.returns.eval();
    if (p.normalize) {
        auto centered = out.advantage - af::tile(af::mean(out.advantage, 0), unsigned(n));
        auto sd = af::tile(af::sqrt(af::mean(centered * centered, 0)), unsigned(n));
        out.advantage = af::select(sd > 1e-8f, centered / af::max(sd, 1e-8f), out.advantage);
    }
    auto display = std::make_shared<Targets>();
    display->offsets = layout.offsets;
    display->old_value = Download(out.old_value);
    display->reward = Download(out.reward);
    display->returns = Download(out.returns);
    display->advantage = Download(out.advantage);
    out.display = display;
    return out;
}
Report Replay(SequentialModel &model, Tensor &critic, const rollout::Batch &batch, const grpo::Layout &layout,
              const Frozen &f, const Plan &p, const rollout::Hooks &hooks, grpo::Gradients *gradients) {
    Report result;
    result.targets = f.display;
    auto &m = result.metrics;
    m.actions = layout.actions;
    const float scale = 1.f / float(m.actions);
    const auto end = model.Size() - 1;
    auto logp = af::constant(0, m.actions, f32), values = af::constant(0, m.actions, f32);
    auto sums = af::constant(0, 6, f32), low = af::constant(1e30, 1, f32), high = af::constant(0, 1, f32);
    if (gradients) gradients->clear();
    for (auto &c : layout.chunks) {
        Poll(hooks);
        const size_t b = c.rows.size(), t = c.prompt + c.length - 1;
        auto ids = Upload(c.positions);
        auto gather = [&](const af::array &x) { return af::lookup(x, ids, 0); };
        Tensor input({b, t}, c.input.data(), DataType::Int64);
        auto hidden = model.ForwardModules(input, 0, end);
        auto x = Features(hidden, b, t, c.prompt);
        const size_t width = x.dims(1);
        if (critic.Shape().empty()) critic = Tensor::FromSemanticArray(af::constant(0, width, f32), {width});
        auto value = Predict(x, critic);
        auto dist = grpo::SelectActions(c, model.ForwardModules(hidden, end, end + 1), batch.snapshot);
        auto a = Objective(dist.lp - Upload(c.old), value, gather(f.old_value), gather(f.returns),
                           gather(f.advantage), p);
        logp(ids) = dist.lp;
        values(ids) = value;
        const auto outside = af::abs(a.ratio - 1.f) > p.clip;
        auto losses = af::join(0, af::sum(a.policy, 0), af::sum(a.value, 0), af::sum(a.drift, 0));
        auto counts =
            af::join(0, af::sum(a.hit.as(f32), 0), af::sum(outside.as(f32), 0), af::sum(a.bound.as(f32), 0));
        sums = sums + af::join(0, losses, counts);
        low = af::min(low, af::min(a.ratio, 0));
        high = af::max(high, af::max(a.ratio, 0));
        sums.eval();
        low.eval();
        high.eval();
        m.peak_logits = std::max(m.peak_logits, b * t * batch.snapshot.vocabulary);
        ++m.chunks;
        if (!gradients) continue;
        auto dv = scale * a.dvalue;
        auto dw = DeviceMatMulTN(x, dv);
        auto dh = DeviceMatMulNT(dv, critic.GetRowMajorFlatArray());
        auto back = model.BackwardModules(dist.Backward(c, scale * a.dlogp), end, end + 1);
        af::array joined = back.GetSemanticArray();
        auto suffix = af::seq(double(c.prompt - 1), double(t - 1));
        joined(af::span, suffix, af::span) =
            af::array(joined(af::span, suffix, af::span)) + af::moddims(dh, b, c.length, width);
        model.BackwardModules(Tensor::FromSemanticArray(joined, {b, t, width}), 0, end);
        auto grad = model.GetGradients();
        Require(grad.emplace(critic_key, Tensor::FromSemanticArray(af::flat(dw), {width})).second,
                "PPO critic key collision.");
        grpo::Accumulate(*gradients, std::move(grad), layout.chunks.size() == 1);
    }
    auto metrics = Download(af::join(0, sums, low, high));
    m.policy = metrics[0] * scale;
    m.value = metrics[1] * scale;
    m.drift = metrics[2] * scale;
    m.loss = m.policy + p.value_weight * m.value;
    Require(std::isfinite(m.loss), "Invalid joint PPO loss.");
    m.clipped = size_t(metrics[3]);
    m.outside = size_t(metrics[4]);
    m.value_clipped = size_t(metrics[5]);
    m.low = metrics[6];
    m.high = metrics[7];
    result.logp = Download(logp);
    result.value = Download(values);
    return result;
}
} // namespace cyxwiz::lmppo
