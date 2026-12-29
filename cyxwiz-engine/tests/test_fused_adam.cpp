// One Adam step for several optimizers together (TOFIX206 3.2 C) against the
// existing path: the gradients of all groups clipped by one global norm
// (ClipGradientsByGlobalNorm), then each optimizer's Step. The parameters
// and the exported optimizer states after three steps agree, with and
// without the clip, for PPO's groups (a policy and a value network of six
// tensors each, a log standard deviation). Also: what StepTogether refuses
// (AdamW, different learning rates, parameters at different steps). And a
// non-finite gradient norm, on every clip path, does what torch's
// clip_grad_norm_ does by default: a NaN norm makes the gradients (and so the
// parameters) NaN, an infinite norm makes the finite gradients 0. The norm
// the joint step gives back is the clip's, and a model graph's run keeps its
// checkpoint and its learning rate schedule on the joint step.
//
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND names; without a provider
// for it (the CPU, oneAPI), StepTogether says so and the comparison is not
// run. With CYXWIZ_EXPECT_PATH set (computation_truth/expected_compute_path.h),
// a step that must run on a provider there and did not is a failure instead.

#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/gradient_clipping.h>
#include <cyxwiz/tensor.h>
#include "computation_truth/expected_compute_path.h"
#include "oracle/oracle_test.h"

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

cyxwiz::Tensor Random(const std::vector<size_t>& shape, unsigned seed, float scale) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& f : v) f = dist(rng);
    return cyxwiz::Tensor(shape, v.data(), cyxwiz::DataType::Float32);
}

using Params = std::map<std::string, cyxwiz::Tensor>;

Params Network(unsigned seed, size_t in, size_t hidden, size_t out) {
    return {{"layer0.weight", Random({hidden, in}, seed, 0.5f)},     {"layer0.bias", Random({hidden}, seed + 1, 0.1f)},
            {"layer2.weight", Random({hidden, hidden}, seed + 2, 0.2f)}, {"layer2.bias", Random({hidden}, seed + 3, 0.1f)},
            {"layer4.weight", Random({out, hidden}, seed + 4, 0.2f)},  {"layer4.bias", Random({out}, seed + 5, 0.1f)}};
}

Params Gradients(const Params& params, unsigned seed, float scale) {
    Params g;
    for (const auto& [name, p] : params) g[name] = Random(p.Shape(), seed++, scale);
    return g;
}

Params Copy(const Params& p) {
    Params out;
    for (const auto& [name, t] : p) out[name] = t.Clone();
    return out;
}

double Difference(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.NumElements() != b.NumElements()) return 1e30;
    const float* x = a.ReadData<float>();
    const float* y = b.ReadData<float>();
    double d = 0.0, scale = 1e-6;
    for (size_t i = 0; i < a.NumElements(); ++i) {
        d = std::max(d, static_cast<double>(std::fabs(x[i] - y[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(y[i])));
    }
    return d / scale;
}

double StateDifference(const cyxwiz::AdamOptimizer& a, const cyxwiz::AdamOptimizer& b) {
    cyxwiz::OptimizerState sa, sb;
    std::string error;
    if (!a.ExportState(sa, error) || !b.ExportState(sb, error) || sa.step_count != sb.step_count ||
        sa.tensors.size() != sb.tensors.size())
        return 1e30;
    double d = 0.0;
    for (const auto& [key, t] : sa.tensors) {
        const auto it = sb.tensors.find(key);
        if (it == sb.tensors.end()) return 1e30;
        if (t.GetDataType() == cyxwiz::DataType::Float32) d = std::max(d, Difference(t, it->second));
    }
    return d;
}

// The optimizer groups of a step: networks of six tensors each (input,
// hidden, output widths) and groups of one tensor (a log standard deviation)
struct Layout {
    const char* name;
    std::vector<std::array<size_t, 3>> networks;
    std::vector<size_t> single;  // each one group of one tensor of this many values
};

// PPO's groups (two 17-256-256-6 networks and a log standard deviation, 13
// tensors), CartPole's (4-64-64-2 and 4-64-64-1, 12 tensors) and the most a
// step takes (32 tensors): three steps, both ways
void Compare(const Layout& layout, float max_norm, float gradient_scale) {
    const std::string what =
        std::string(layout.name) + ", " + (max_norm > 0.0f ? "clipped at " + std::to_string(max_norm) : "no clip");
    std::vector<Params> params, ref_params;
    unsigned seed = 1;
    for (const auto& [in, hidden, out] : layout.networks) {
        params.push_back(Network(seed, in, hidden, out));
        seed += 10;
    }
    for (const size_t n : layout.single) params.push_back({{"log_std", Random({n}, seed++, 0.3f)}});
    for (const Params& p : params) ref_params.push_back(Copy(p));
    std::vector<std::unique_ptr<cyxwiz::AdamOptimizer>> fused, reference;
    for (size_t i = 0; i < params.size(); ++i) {
        fused.push_back(std::make_unique<cyxwiz::AdamOptimizer>(3e-4, 0.9, 0.999, 1e-5));
        reference.push_back(std::make_unique<cyxwiz::AdamOptimizer>(3e-4, 0.9, 0.999, 1e-5));
    }
    for (int step = 0; step < 3; ++step) {
        std::vector<Params> grads;
        for (size_t i = 0; i < params.size(); ++i)
            grads.push_back(Gradients(params[i], 100 + 10 * static_cast<unsigned>(step) + 3 * static_cast<unsigned>(i),
                                      gradient_scale));
        std::vector<cyxwiz::AdamOptimizer::Group> groups;
        for (size_t i = 0; i < params.size(); ++i) groups.push_back({fused[i].get(), &params[i], &grads[i]});
        std::string why;
        cyxwiz::Tensor norm;
        const bool together =
            cyxwiz::AdamOptimizer::StepTogether(groups, max_norm, why, max_norm > 0.0f ? &norm : nullptr);
        Check(together, what + ": StepTogether runs (" + why + ")");
        if (!together) return;
        // The existing path: one global norm over every gradient, then each Step
        Params all;
        for (size_t i = 0; i < grads.size(); ++i)
            for (const auto& [k, g] : grads[i]) all[std::to_string(i) + ":" + k] = g.Clone();
        if (max_norm > 0.0f) {
            // The norm the joint step gives back (left on the device) is the clip's
            const float expected = cyxwiz::ClipGradientsByGlobalNorm(all, max_norm);
            const float got = norm.NumElements() == 1 ? norm.ReadData<float>()[0] : -1.0f;
            Check(std::fabs(got - expected) <= 1e-5f * std::max(1.0f, std::fabs(expected)),
                  what + ": the joint step's norm " + std::to_string(got) + " is the clip's " +
                      std::to_string(expected));
        }
        for (size_t i = 0; i < grads.size(); ++i) {
            Params clipped;
            for (const auto& [k, g] : grads[i]) clipped[k] = all.at(std::to_string(i) + ":" + k);
            reference[i]->Step(ref_params[i], clipped);
        }
    }
    double d = 0.0, sd = 0.0;
    for (size_t i = 0; i < params.size(); ++i) {
        for (const auto& [k, t] : params[i]) d = std::max(d, Difference(t, ref_params[i].at(k)));
        sd = std::max(sd, StateDifference(*fused[i], *reference[i]));
    }
    Check(d < 1e-5, what + ": parameters differ by " + std::to_string(d));
    Check(sd < 1e-5, what + ": optimizer states differ by " + std::to_string(sd));
    std::printf("%s: parameters within %.2g, states within %.2g after 3 steps\n", what.c_str(), d, sd);
}

// A model graph's run on the joint step: the optimizer state a checkpoint
// saves mid-run and a learning rate a scheduler sets between steps take effect
// on it as on the per-tensor path. Two runs of eight clipped steps of one
// network (one optimizer, as a graph's training has): the joint step and the
// existing path (clip, then Step). After step four each exports its state, and
// a new optimizer imports it and goes on (a resumed run); the joint run's
// state goes to the per-tensor path and back too (a run whose provider stops
// taking the step). From step six the learning rate is a tenth. Both agree,
// and the lower rate shows: a run that keeps the first rate ends elsewhere.
void CheckCheckpointAndSchedule() {
    const Params start = Network(71, 64, 128, 10);
    const auto run = [&](bool joint, bool schedule, bool swap_paths) {
        Params p = Copy(start);
        auto o = std::make_unique<cyxwiz::AdamOptimizer>(1e-3);
        for (int step = 0; step < 8; ++step) {
            if (step == 4) {
                cyxwiz::OptimizerState saved;
                std::string error;
                Check(o->ExportState(saved, error), "the state exports: " + error);
                o = std::make_unique<cyxwiz::AdamOptimizer>(1e-3);
                Check(o->ImportState(saved, error), "a resumed optimizer imports it: " + error);
            }
            if (schedule && step == 6) o->SetLearningRate(1e-4);
            Params g = Gradients(p, 300 + 7 * static_cast<unsigned>(step), 0.5f);
            // A run whose provider stops taking the step: steps 4 and 5 per tensor
            const bool together = joint && !(swap_paths && (step == 4 || step == 5));
            if (together) {
                std::string why;
                Check(cyxwiz::AdamOptimizer::StepTogether({{o.get(), &p, &g}}, 1.0f, why),
                      "the joint step runs: " + why);
            } else {
                cyxwiz::ClipGradientsByGlobalNorm(g, 1.0f);
                o->Step(p, g);
            }
        }
        return p;
    };
    const Params reference = run(false, true, false);
    double d = 0.0, swapped = 0.0, unscheduled = 0.0;
    const Params joint = run(true, true, false), joint_swapped = run(true, true, true);
    const Params joint_unscheduled = run(true, false, false);
    for (const auto& [k, t] : reference) {
        d = std::max(d, Difference(joint.at(k), t));
        swapped = std::max(swapped, Difference(joint_swapped.at(k), t));
        unscheduled = std::max(unscheduled, Difference(joint_unscheduled.at(k), t));
    }
    Check(d < 1e-5, "resumed and rescheduled, the joint run is the per-tensor run's (differs by " +
                        std::to_string(d) + ")");
    Check(swapped < 1e-5, "its state moves between the two paths (differs by " + std::to_string(swapped) + ")");
    Check(unscheduled > 1e-3, "the scheduler's lower rate takes effect on the joint step (without it: " +
                                  std::to_string(unscheduled) + ")");
    std::printf("checkpoint and schedule: joint within %.2g, across paths within %.2g, unscheduled %.2g away\n", d,
                swapped, unscheduled);
}

// Whether a provider takes the joint step on this device (PPO's 13 tensors)
bool ProviderServes() {
    cyxwiz::NeuralOpRequest r;
    r.op = cyxwiz::NeuralOp::AdamStep;
    r.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.adam_tensors = 13;
    r.adam_bias_correction1 = 1.0f - r.adam_beta1;
    r.adam_bias_correction2 = 1.0f - r.adam_beta2;
    return cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(r) != nullptr;
}

void CheckPartialReuse() {
    // Give every reduction group work, then shrink one tensor. Inactive
    // groups must clear their slots before the next global reduction.
    for (size_t width : {16384, 1, 257, 513, 16384, 3}) {
        Params p{{"a", cyxwiz::Tensor::Zeros({width})}, {"b", cyxwiz::Tensor::Zeros({4096})}};
        const Params g{{"a", cyxwiz::Tensor::Ones({width})}, {"b", cyxwiz::Tensor::Ones({4096})}};
        cyxwiz::AdamOptimizer adam(1e-3);
        cyxwiz::Tensor norm;
        std::string why;
        if (!cyxwiz::AdamOptimizer::StepTogether({{&adam, &p, &g}}, 0.5f, why, &norm)) {
            Check(false, "Adam partial reuse refused: " + why);
            continue;
        }
        const double expected = std::sqrt(static_cast<double>(width + 4096));
        Check(std::abs(norm.ReadData<float>()[0] / expected - 1.0) < 2e-5,
              "Adam norm includes stale partials after resize to " + std::to_string(width));
    }
}

void CheckExtremeClipping() {
    // A 3-4-5 triangle split over separate tensors and reduction groups.
    // Check the moments too: Adam's first update hides an incorrect scale.
    for (const auto& [factor, limit] : std::vector<std::pair<float, float>>{
             {1e20f, 1.f}, {1e-30f, 1.f}, {8e37f, 1.f}, {8e37f, 1e-10f}, {0.f, 1.f}}) {
        std::vector<float> x(513, 0.f);
        x.front() = 3.f * factor;
        const float y = -4.f * factor;
        Params p{{"a", cyxwiz::Tensor::Zeros({x.size()})}, {"b", cyxwiz::Tensor::Zeros({1})}};
        const Params g{{"a", cyxwiz::Tensor({x.size()}, x.data())}, {"b", cyxwiz::Tensor({1}, &y)}};
        cyxwiz::AdamOptimizer adam(0.01, 0.5, 0.5);
        cyxwiz::Tensor norm;
        std::string why;
        if (!cyxwiz::AdamOptimizer::StepTogether({{&adam, &p, &g}}, limit, why, &norm)) {
            Check(false, "clipped Adam refused: " + why);
            continue;
        }
        const auto close = [](float got, double want) {
            return want == 0 ? got == 0 : std::abs(got / want - 1.0) < 2e-5;
        };
        const double expected = 5.0 * factor;
        const float report = norm.ReadData<float>()[0];
        Check(expected > std::numeric_limits<float>::max() ? report == std::numeric_limits<float>::infinity()
                                                           : close(report, expected),
              "fused Adam reports the pre-clip norm at extreme scales");
        const double unit = factor * std::min(1.0, limit / (expected + 1e-6));
        cyxwiz::OptimizerState state;
        if (!adam.ExportState(state, why)) {
            Check(false, "clipped Adam state export: " + why);
            continue;
        }
        for (const auto& [key, value] : std::map<std::string, double>{{"a", 3 * unit}, {"b", -4 * unit}}) {
            const float m = state.tensors.at("first_moment/" + key).ReadData<float>()[0];
            const float v = state.tensors.at("second_moment/" + key).ReadData<float>()[0];
            Check(close(m, 0.5 * value), "clipping preserves the first moment of " + key);
            Check(close(v, static_cast<float>(0.5 * value * value)), "clipping preserves the second moment of " + key);
            Check(close(p.at(key).ReadData<float>()[0], -0.01 * value / (std::abs(value) + 1e-8)),
                  "clipping preserves the update of " + key);
        }
    }
}

// Optional warmed, synchronized throughput check. Report the median of
// five runs so a slow first compilation does not become an update time.
void BenchmarkClipping(size_t width, float limit, bool joint) {
    Params p = Network(43, 17, width, 6);
    Params source;
    for (const auto& [name, value] : Gradients(p, 355, 0.1f)) {
        source.emplace(name, cyxwiz::Tensor::FromSemanticArray(value.GetSemanticArray(), value.Shape()));
    }
    cyxwiz::AdamOptimizer adam(1e-3);
    Params g;
    const std::vector<cyxwiz::AdamOptimizer::Group> group{{&adam, &p, &g}};
    std::array<double, 5> micros{};
    constexpr int steps = 100;
    for (int trial = -1; trial < static_cast<int>(micros.size()); ++trial) {
        std::string why;
        af::sync();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < (trial < 0 ? 10 : steps); ++i) {
            // Both paths take the same device handles. Reset them each
            // step because standalone clipping replaces gradient tensors.
            g = source;
            cyxwiz::Tensor norm;
            if (!joint) {
                if (limit > 0.f) norm = cyxwiz::ClipGradientsByGlobalNormOnDevice(g, limit);
                adam.Step(p, g);
            } else if (!cyxwiz::AdamOptimizer::StepTogether(group, limit, why, limit > 0.f ? &norm : nullptr)) {
                Check(false, "fused benchmark: " + why);
                return;
            }
        }
        af::sync();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (trial >= 0) micros[trial] = std::chrono::duration<double, std::micro>(elapsed).count() / steps;
    }
    std::sort(micros.begin(), micros.end());
    std::printf("%s Adam 6 tensors, clip %.1f, us/step median %.2f range %.2f to %.2f width %zu\n",
                joint ? "fused" : "ArrayFire", limit, micros[2], micros.front(), micros.back(), width);
}

void CheckRefusals(bool provider) {
    Params a = Network(31, 4, 8, 2), b = Network(41, 4, 8, 2);
    const Params ga = Gradients(a, 51, 0.1f), gb = Gradients(b, 61, 0.1f);
    std::string why;
    cyxwiz::AdamWOptimizer w(1e-3);
    cyxwiz::AdamOptimizer x(1e-3), y(2e-3);
    {
        Params only{{"w", cyxwiz::Tensor::Ones({1})}};
        Params more = Copy(only);
        more.emplace("frozen", cyxwiz::Tensor::Ones({1}));
        Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &more, &only}}, 1.f, why, &more.at("frozen")) &&
                  why.find("alias") != std::string::npos, "a norm cannot overwrite an untrained parameter");
        Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &only, &more}}, 1.f, why) &&
                  why.find("matching") != std::string::npos, "unpaired gradients cannot disappear from a clip");
    }
    for (float limit : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &a, &ga}}, limit, why) &&
                  why.find("finite") != std::string::npos,
              "nonfinite clipping limit is refused before dispatch");
    }
    Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &a, &ga}, {&x, &b, &gb}}, 1.0f, why) &&
              why.find("duplicate") != std::string::npos, "two parameters cannot overwrite one Adam state");
    Params aliased = Copy(a);
    Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &aliased, &ga}}, 1.0f, why, &aliased.begin()->second) &&
              why.find("alias") != std::string::npos, "a returned norm cannot replace a parameter");
    Check(!cyxwiz::AdamOptimizer::StepTogether({{&w, &a, &ga}}, 0.5f, why) && why.find("plain Adam") != std::string::npos,
          "AdamW is refused: " + why);
    Check(!cyxwiz::AdamOptimizer::StepTogether({{&x, &a, &ga}, {&y, &b, &gb}}, 0.5f, why) &&
              why.find("hyperparameters") != std::string::npos,
          "different learning rates are refused: " + why);
    {
        // A gradient with the parameter's count in another layout: the kernel
        // pairs elements by position, so it would step every weight with
        // another weight's gradient. Refused before any provider is asked
        // (on every device), and nothing is changed; Step refuses it too.
        std::map<std::string, cyxwiz::Tensor> weights, transposed;
        std::vector<float> values(6);
        for (size_t i = 0; i < values.size(); ++i) values[i] = 0.1f * static_cast<float>(i + 1);
        weights["w"] = cyxwiz::Tensor({2, 3}, values.data(), cyxwiz::DataType::Float32);
        transposed["w"] = cyxwiz::Tensor({3, 2}, values.data(), cyxwiz::DataType::Float32);
        const auto host = [](const cyxwiz::Tensor& t) {
            const float* d = t.ReadData<float>();
            return std::vector<float>(d, d + t.NumElements());
        };
        const std::vector<float> before = host(weights.at("w"));
        cyxwiz::AdamOptimizer shaped(1e-3);
        Check(!cyxwiz::AdamOptimizer::StepTogether({{&shaped, &weights, &transposed}}, 0.5f, why) &&
                  why == "parameter 'w' and its gradient differ in shape",
              "a gradient of the same count and another shape is refused: " + why);
        Check(host(weights.at("w")) == before, "and the parameter is left as it was");
        bool step_refuses = false;
        try {
            shaped.Step(weights, transposed);
        } catch (const std::invalid_argument&) {
            step_refuses = true;
        }
        Check(step_refuses, "as the per-tensor Step refuses it");
        std::map<std::string, cyxwiz::Tensor> flat;
        flat["w"] = cyxwiz::Tensor({6}, values.data(), cyxwiz::DataType::Float32);
        Check(!cyxwiz::AdamOptimizer::StepTogether({{&shaped, &weights, &flat}}, 0.0f, why) &&
                  why.find("differ in shape") != std::string::npos,
              "a flattened gradient is refused too: " + why);
    }
    if (!provider) return;
    cyxwiz::AdamOptimizer one(1e-3), two(1e-3);
    one.Step(a, ga);  // a at step 1, b at step 0
    Check(!cyxwiz::AdamOptimizer::StepTogether({{&one, &a, &ga}, {&two, &b, &gb}}, 0.5f, why) &&
              why.find("different steps") != std::string::npos,
          "parameters at different steps are refused: " + why);
}

// [values of a] [values of b] as host floats
std::vector<float> Host(const cyxwiz::Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

void CheckNonFiniteAsTorch(bool provider) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const auto grads = [](float a0, float a1, float b0) {
        const float a[2] = {a0, a1};
        const float b[1] = {b0};
        return Params{{"a", cyxwiz::Tensor({2}, a, cyxwiz::DataType::Float32)},
                      {"b", cyxwiz::Tensor({1}, b, cyxwiz::DataType::Float32)}};
    };
    for (const bool device : {false, true}) {
        const std::string path = device ? "device clip" : "host clip";
        Params g = grads(1.0f, nan, 2.0f);
        try {
            if (device) cyxwiz::ClipGradientsByGlobalNormOnDevice(g, 1.0f);
            else cyxwiz::ClipGradientsByGlobalNorm(g, 1.0f);
            const auto a = Host(g.at("a")), b = Host(g.at("b"));
            Check(std::isnan(a[0]) && std::isnan(a[1]) && std::isnan(b[0]), path + ": a NaN norm makes every gradient NaN");
        } catch (const std::exception& e) {
            Check(false, path + ": a NaN norm is not refused (" + e.what() + ")");
        }
        g = grads(3.0f, inf, 4.0f);
        try {
            if (device) cyxwiz::ClipGradientsByGlobalNormOnDevice(g, 1.0f);
            else cyxwiz::ClipGradientsByGlobalNorm(g, 1.0f);
            const auto a = Host(g.at("a")), b = Host(g.at("b"));
            Check(a[0] == 0.0f && b[0] == 0.0f && std::isnan(a[1]),
                  path + ": an infinite norm makes the finite gradients 0 (inf x 0 is NaN)");
        } catch (const std::exception& e) {
            Check(false, path + ": an infinite norm is not refused (" + e.what() + ")");
        }
    }
    if (!provider) return;
    // The fused Adam (its clip in the same kernel): NaN gradients give NaN
    // parameters; an infinite norm leaves the finite parameters as they were
    // (first step, a zero gradient moves nothing)
    const float p_init[2] = {0.5f, -0.25f};
    for (const auto& nonfinite : {grads(1.0f, nan, 2.0f), grads(3.0f, inf, 4.0f), grads(1.0f, inf, nan)})
    for (const bool return_norm : {false, true}) {
        Params p{{"a", cyxwiz::Tensor({2}, p_init, cyxwiz::DataType::Float32)},
                 {"b", cyxwiz::Tensor({1}, p_init, cyxwiz::DataType::Float32)}};
        const Params& g = nonfinite;
        const bool nan_case = std::isnan(Host(g.at("a"))[1]) || std::isnan(Host(g.at("b"))[0]);
        cyxwiz::AdamOptimizer o(1e-3);
        std::string why;
        cyxwiz::Tensor norm;
        if (!cyxwiz::AdamOptimizer::StepTogether({{&o, &p, &g}}, 1.0f, why, return_norm ? &norm : nullptr)) {
            Check(false, "StepTogether runs: " + why);
            continue;
        }
        const auto a = Host(p.at("a")), b = Host(p.at("b"));
        if (return_norm) {
            const float total = Host(norm).at(0);
            Check(nan_case ? std::isnan(total) : total == inf, "fused Adam reported the nonfinite norm");
            std::printf("fused clip norm %g, weights [%g, %g], [%g]\n", total, a[0], a[1], b[0]);
        }
        if (nan_case) {
            Check(std::isnan(a[0]) && std::isnan(a[1]) && std::isnan(b[0]), "fused Adam: a NaN norm makes the parameters NaN");
            cyxwiz::OptimizerState state;
            Check(o.ExportState(state, why) && std::isnan(Host(state.tensors.at("first_moment/b")).at(0)) &&
                      std::isnan(Host(state.tensors.at("second_moment/b")).at(0)),
                  "fused Adam: a NaN norm reaches both moments of a separate tensor");
        } else
            Check(a[0] == p_init[0] && b[0] == p_init[0] && std::isnan(a[1]),
                  "fused Adam: an infinite norm leaves the finite parameters as they were");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_fused_adam")) return EXIT_FAILURE;
    const cyxwiz::test::ExpectedComputePath expected = cyxwiz::test::ReadExpectedComputePath();
    const cyxwiz::DeviceType platform = cyxwiz::CaptureCurrentNeuralDeviceTarget().platform;
    // Every provider call below, for CYXWIZ_EXPECT_PATH
    const cyxwiz::NeuralDispatchTally tally;
    const bool served = ProviderServes();
    Params probe{{"w", Random({3}, 1, 1.0f)}};
    const Params probe_grad{{"w", Random({3}, 2, 1.0f)}};
    cyxwiz::AdamOptimizer o(1e-3);
    std::string why;
    const bool provider = cyxwiz::AdamOptimizer::StepTogether({{&o, &probe, &probe_grad}}, 0.0f, why);
    // A provider that takes the step and does not run it is a failure, not a skip
    Check(provider == served, "StepTogether runs where a provider takes the step: " + why);
    CheckRefusals(provider);
    CheckNonFiniteAsTorch(provider);
    if (provider) {
        const Layout ppo{"PPO, 13 tensors", {{17, 256, 6}, {17, 256, 1}}, {6}};
        const Layout cartpole{"CartPole, 12 tensors", {{4, 64, 2}, {4, 64, 1}}, {}};
        const Layout most{"32 tensors", {{8, 16, 4}, {8, 16, 1}, {5, 32, 3}, {3, 8, 2}, {16, 16, 16}}, {6, 1}};
        Compare(ppo, 0.0f, 0.1f);
        Compare(ppo, 0.5f, 0.1f);    // the norm is far above 0.5: every step clips
        Compare(ppo, 500.0f, 0.1f);  // a clip that does not bite
        Compare(cartpole, 0.5f, 0.1f);
        Compare(most, 0.0f, 0.1f);
        Compare(most, 0.5f, 0.1f);
        CheckCheckpointAndSchedule();
        CheckExtremeClipping();
        CheckPartialReuse();
        if (argc == 2 && std::string(argv[1]) == "--benchmark") {
            for (size_t width : {64, 256, 768}) {
                BenchmarkClipping(width, 0.5f, true);
                BenchmarkClipping(width, 0.5f, false);
            }
            BenchmarkClipping(256, 0.f, false);
            BenchmarkClipping(256, 0.f, true);
        }
    } else {
        std::printf("StepTogether comparison not run: %s\n", why.c_str());
    }
    const std::string required = cyxwiz::test::RequiredProvider(expected, cyxwiz::GpuOperationFamily::JointAdam, platform);
    if (!required.empty()) {
        // A required path that did not run is a failure, not a skip
        if (!cyxwiz::test::ReportComputePathViolations(
                expected, cyxwiz::test::DispatchViolations(tally, required, {{"Adam", cyxwiz::NeuralOp::AdamStep}}),
                "test_fused_adam"))
            ++failures;
        else
            std::printf("compute path: Adam ran on %s, as required\n", required.c_str());
    }
    if (failures == 0) std::printf("test_fused_adam: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
