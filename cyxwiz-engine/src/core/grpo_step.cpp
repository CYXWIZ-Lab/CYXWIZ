#include "grpo_step.h"
#include "executable_model.h"
#include "preference_step.h"
#include "algorithms/arrayfire_host_materialization.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cyxwiz::grpo {
namespace {
void Require(bool ok, const char *error) {
    if (!ok) throw std::runtime_error(error);
}
template <class T> af::array Upload(const std::vector<T> &values) {
    return af::array(static_cast<dim_t>(values.size()), values.data());
}
void Read(const af::array &a, float *ptr, size_t count) {
    Require(a.type() == f32 && size_t(a.elements()) == count, "Unexpected GRPO reduction shape.");
    MaterializeArrayFireToHost(a, ptr, ArrayFireHostSyncCategory::MetricScalarReadback, "GRPO::Report",
                               "arrayfire_column_major");
}
} // namespace
std::string Problem(const Plan &p, const rollout::Batch &b) {
    if (p.batches < 1 || p.batches > 1000 || p.passes < 1 || p.passes > 12 || p.microbatch < 1 ||
        p.microbatch > 64)
        return "Use 1–1000 batches, 1–12 passes and 1–64 answers per microbatch.";
    if (!(p.clip > 0 && p.clip < 1 && p.beta >= 0 && p.beta <= 10 && p.rate > 0 && p.rate <= 1))
        return "Use clip in (0, 1), KL weight in [0, 10] and learning rate in (0, 1].";
    if (b.groups.empty() || b.snapshot.per_group < 2) return "Collect at least two answers per prompt.";
    if (b.metrics.constant_groups == b.groups.size())
        return "All rewards are tied within each group. Collect new answers or change the scorer.";
    return {};
}
Layout Pack(const rollout::Batch &b, int microbatch) {
    const auto &s = b.snapshot;
    const size_t n = s.per_group, v = s.vocabulary;
    Require(microbatch >= 1 && microbatch <= 64 && n >= 1 && n <= 64 && v > 1 && v <= 1048576 && s.eos >= 0 &&
                size_t(s.eos) < v && b.groups.size() <= 65536 / n,
            "Invalid policy batch dimensions.");
    for (auto id : s.blocked)
        Require(id >= 0 && size_t(id) < v, "Invalid excluded token.");
    Layout out;
    std::map<std::pair<size_t, size_t>, size_t> buckets;
    for (auto &group : b.groups) {
        const size_t p = group.prompt_ids.size();
        Require(group.answers.size() == n && p > 0, "Incomplete prompt group.");
        for (auto &a : group.answers) {
            const size_t l = a.actions.size();
            Require(l && p + l <= 67108864u / v && out.actions + l <= 1048576 && std::isfinite(a.reward),
                    "Invalid action range or reward.");
            const auto key = std::make_pair(p, l);
            // Equal shapes need no padding or attention mask. Bound each dense logits
            // tensor to 256 MiB, even when a large requested split would exceed it.
            const auto limit = std::min<size_t>(microbatch, 67108864u / v / (p + l));
            auto it = buckets.find(key);
            if (it == buckets.end() || out.chunks[it->second].rows.size() >= limit) {
                it = buckets.insert_or_assign(key, out.chunks.size()).first;
                out.chunks.emplace_back();
            }
            auto &c = out.chunks[it->second];
            c.prompt = p;
            c.length = l;
            c.rows.push_back(unsigned(out.answers++));
            out.offsets.push_back(out.actions);
            out.actions += l;
        }
    }
    for (auto &c : out.chunks) {
        for (auto row : c.rows) {
            const auto &g = b.groups[row / n];
            const auto &a = g.answers[row % n];
            c.input.insert(c.input.end(), g.prompt_ids.begin(), g.prompt_ids.end());
            for (size_t i = 1; i < c.length; ++i)
                c.input.push_back(a.actions[i - 1].id);
        }
        for (size_t t = 0; t < c.length; t++)
            for (auto row : c.rows) {
                const auto &action = b.groups[row / n].answers[row % n].actions[t];
                Require(action.id < v, "Action outside vocabulary.");
                c.positions.push_back(unsigned(out.offsets[row] + t));
                c.indices.push_back(unsigned(c.indices.size() * v + action.id));
                c.old.push_back(action.old_logp);
                c.reference.push_back(action.reference_logp);
            }
    }
    return out;
}
Layout Prepare(const rollout::Batch &b, const Plan &plan) {
    const auto problem = Problem(plan, b);
    if (!problem.empty()) throw std::runtime_error(problem);
    auto out = Pack(b, plan.microbatch);
    auto n = b.snapshot.per_group;
    std::vector<float> rewards;
    rewards.reserve(out.answers);
    for (const auto &group : b.groups)
        for (const auto &a : group.answers)
            rewards.push_back(a.reward);
    // AF dimension zero contains every sibling, independent of the packing below.
    const unsigned width = unsigned(n);
    af::array r = af::moddims(Upload(rewards), n, b.groups.size());
    r = r - af::tile(af::array(r(0, af::span)), width);
    af::array delta = r - af::tile(af::mean(r, 0), width);
    auto sd = af::sqrt(af::mean(delta * delta, 0));
    af::array denominator = af::tile(sd, width);
    out.advantages = af::flat(af::select(denominator > 1e-8f, delta / af::max(denominator, 1e-8f), 0.f));
    out.advantages.eval();
    return out;
}
Distribution SelectActions(const Chunk &c, const Tensor &logits, const rollout::Snapshot &snapshot_) {
    const size_t b = c.rows.size(), v = snapshot_.vocabulary, l = c.length, t = c.prompt + l - 1, m = b * l;
    Require(logits.Shape() == std::vector<size_t>{b, t, v} && logits.GetDataType() == DataType::Float32,
            "Expected FP32 logits [batch,time,vocabulary].");
    const auto suffix = af::seq(double(c.prompt - 1), double(t - 1));
    af::array raw = logits.GetSemanticArray();
    af::array x = af::transpose(af::moddims(af::array(raw(af::span, suffix, af::span)), m, v));
    for (auto id : snapshot_.blocked)
        x(int(id), af::span) = -1e30f;
    x(int(snapshot_.eos), af::seq(0, double(b - 1))) = -1e30f;
    af::array centered = x - af::tile(af::max(x, 0), unsigned(v));
    af::array ex = af::exp(centered);
    auto z = af::sum(ex, 0);
    auto indices = Upload(c.indices);
    af::array lp = af::lookup(af::flat(centered), indices, 0) - af::flat(af::log(z));
    return {lp, ex, z, indices};
}
Tensor Distribution::Backward(const Chunk &c, const af::array &d) const {
    const size_t b = c.rows.size(), l = c.length, t = c.prompt + l - 1, m = b * l, v = ex.dims(0);
    const auto suffix = af::seq(double(c.prompt - 1), double(t - 1));
    af::array flat = af::flat(ex * af::tile(-af::transpose(d) / z, unsigned(v)));
    flat(indices) = af::lookup(flat, indices, 0) + d;
    af::array grads = af::moddims(af::transpose(af::moddims(flat, v, m)), b, l, v);
    if (c.prompt > 1) {
        af::array full = af::constant(0, b, t, v, f32);
        full(af::span, suffix, af::span) = grads;
        grads = full;
    }
    return Tensor::FromSemanticArray(grads, {b, t, v});
}

void Accumulate(Gradients &totalMap, Gradients next, bool only) {
    auto *gradients = &totalMap;
    if (only)
        *gradients = std::move(next);
    else if (gradients->empty())
        *gradients = DeepCopyTensors(next);
    else {
        Require(gradients->size() == next.size(), "Gradient layout changed.");
        for (auto &[key, g] : next) {
            auto &total = gradients->at(key);
            Require(total.Shape() == g.Shape(), "Gradient shape changed.");
            total = total + g;
            total.GetRowMajorFlatArray().eval();
        }
    }
}

Pass::Pass(const Layout &l, const rollout::Snapshot &s, const Plan &p)
    : layout_(l), snapshot_(s), plan_(p), sums_(af::constant(0, 3, f32)), low_(af::constant(1e30, 1, f32)),
      high_(af::constant(0, 1, f32)), logp_(af::constant(0, l.actions, f32)) {
}
Tensor Pass::Evaluate(const Chunk &c, const Tensor &logits, bool gradient) {
    const size_t b = c.rows.size(), l = c.length, m = b * l, t = c.prompt + l - 1, v = snapshot_.vocabulary;
    auto distribution = SelectActions(c, logits, snapshot_);
    const auto &lp = distribution.lp;
    logp_(Upload(c.positions)) = lp;
    auto ratio = af::exp(lp - Upload(c.old));
    auto adv = af::tile(af::lookup(layout_.advantages, Upload(c.rows), 0), unsigned(l));
    auto hit = ((adv > 0.f) && (ratio > 1.f + plan_.clip)) || ((adv < 0.f) && (ratio < 1.f - plan_.clip));
    auto active = af::select(hit, 0.f, ratio * adv);
    auto objective = af::select(hit, adv + plan_.clip * af::abs(adv), active);
    // k3 sampled KL. Keep the reference fixed and differentiate through current log p.
    auto u = Upload(c.reference) - lp;
    auto diff = af::expm1(u);
    auto kl = diff - u;
    const float w = 1.f / float(plan_.per_token ? layout_.actions : layout_.answers * l);
    sums_ = sums_ + af::join(0, w * af::sum(plan_.beta * kl - objective, 0), w * af::sum(kl, 0),
                             af::sum(hit.as(f32), 0));
    low_ = af::min(low_, af::min(ratio, 0));
    high_ = af::max(high_, af::max(ratio, 0));
    sums_.eval();
    low_.eval();
    high_.eval();
    ++metrics_.chunks;
    metrics_.actions += m;
    metrics_.peak_logits = std::max(metrics_.peak_logits, b * t * v);
    if (!gradient) return {};
    // dL/dlogp, then the log-softmax Jacobian without a dense one-hot target.
    af::array d = -w * (active + plan_.beta * diff);
    return distribution.Backward(c, d);
}
Report Pass::Finish() {
    Require(metrics_.actions == layout_.actions, "Incomplete GRPO pass.");
    float stats[5];
    Read(af::join(0, sums_, low_, high_), stats, 5);
    for (auto x : stats)
        Require(std::isfinite(x), "Non-finite GRPO objective. Reduce learning rate.");
    metrics_.loss = stats[0];
    metrics_.kl = stats[1];
    metrics_.clipped = size_t(stats[2]);
    metrics_.low = stats[3];
    metrics_.high = stats[4];
    Report report;
    report.metrics = metrics_;
    report.offsets = layout_.offsets;
    report.logp.resize(layout_.actions);
    report.advantages.resize(layout_.answers);
    Read(logp_, report.logp.data(), layout_.actions);
    Read(layout_.advantages, report.advantages.data(), layout_.answers);
    Require(std::any_of(report.advantages.begin(), report.advantages.end(),
                        [](float x) { return std::abs(x) > 0.f; }),
            "No measurable variation within prompt groups.");
    return report;
}
void RequireFinite(const Gradients &values) {
    Require(!values.empty(), "No trainable parameters or gradients.");
    af::array invalid = af::constant(0, 1, f32);
    for (const auto &[key, value] : values) {
        auto a = value.GetRowMajorFlatArray();
        invalid = af::max(invalid, af::anyTrue(af::isNaN(a) || af::isInf(a), 0).as(f32));
        invalid.eval();
    }
    float result = 0;
    Read(invalid, &result, 1);
    Require(result == 0, "Non-finite policy gradient or parameter. Update discarded.");
}
Report Replay(IExecutableModel &model, const Layout &layout, const rollout::Snapshot &s, const Plan &p,
              const rollout::Hooks &h, Gradients *gradients) {
    Pass pass(layout, s, p);
    if (gradients) gradients->clear();
    for (auto &c : layout.chunks) {
        if (h.cancelled && h.cancelled()) throw std::runtime_error("GRPO stopped. Candidate discarded.");
        auto x = Tensor({c.rows.size(), c.prompt + c.length - 1}, c.input.data(), DataType::Int64);
        auto grad = pass.Evaluate(c, model.Forward(x), gradients != nullptr);
        if (!gradients) continue;
        model.Backward(grad);
        auto next = model.GetGradients();
        Accumulate(*gradients, std::move(next), layout.chunks.size() == 1);
    }
    return pass.Finish();
}
} // namespace cyxwiz::grpo
