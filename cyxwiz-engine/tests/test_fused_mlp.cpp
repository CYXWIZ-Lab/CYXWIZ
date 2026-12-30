// The whole small-MLP kernels (TOFIX206 3.2) against the model's own layers:
// FusedMlp's forward, and its gradients after a backward, equal
// SequentialModel's Forward / Backward / GetGradients for every fused
// activation and a spread of widths and row counts. Also: what FusedMlp
// refuses (a layer it does not fuse, too wide, two activations in a row),
// and the time of one forward + backward both ways. A chain inside a larger
// model (FusedMlp::PlanModules, a supervised model's Dense layers) gives the
// model's forward, its layers' gradients and dX in one backward.
//
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND names, wherever a provider
// takes the networks (the NVIDIA provider on CUDA, the OpenCL provider on an
// OpenCL GPU). Without one (the CPU, oneAPI) it checks the refusals and says
// the fused comparison was not run. With CYXWIZ_EXPECT_PATH set
// (computation_truth/expected_compute_path.h), a forward or backward that
// must run on a provider there and did not is a failure instead.

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include "../../tests/unit/opencl_mlp_ceiling_override.h"
#include "computation_truth/expected_compute_path.h"
#include "oracle/oracle_test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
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

cyxwiz::Tensor Random(const std::vector<size_t>& shape, unsigned seed, float scale = 1.0f) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& f : v) f = dist(rng);
    return cyxwiz::Tensor(shape, v.data(), cyxwiz::DataType::Float32);
}

// The largest difference relative to the reference's largest magnitude
double Difference(const cyxwiz::Tensor& got, const cyxwiz::Tensor& want) {
    if (got.Shape() != want.Shape()) return 1e30;
    const float* a = got.ReadData<float>();
    const float* b = want.ReadData<float>();
    double diff = 0.0, scale = 1e-6;
    for (size_t i = 0; i < want.NumElements(); ++i) {
        diff = std::max(diff, static_cast<double>(std::fabs(a[i] - b[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(b[i])));
    }
    return diff / scale;
}

using AddActivation = std::function<void(cyxwiz::SequentialModel&)>;

struct Activation {
    const char* name;
    AddActivation add;
};

const std::vector<Activation>& Activations() {
    static const std::vector<Activation> all = {
        {"Tanh", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::TanhModule>(); }},
        {"ReLU", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::ReLUModule>(); }},
        {"LeakyReLU", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::LeakyReLUModule>(0.2f); }},
        {"Sigmoid", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::SigmoidModule>(); }},
        {"ELU", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::ELUModule>(0.7f); }},
        {"SELU", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::SELUModule>(); }},
        {"GELU", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::GELUModule>(); }},
        {"Swish", [](cyxwiz::SequentialModel& m) { m.Add<cyxwiz::SwishModule>(); }},
    };
    return all;
}

// inputs -> hidden... -> outputs, `act` after every hidden layer
cyxwiz::SequentialModel Chain(size_t inputs, const std::vector<size_t>& hidden, size_t outputs, const AddActivation& act) {
    cyxwiz::SequentialModel m;
    size_t in = inputs;
    for (size_t h : hidden) {
        m.Add<cyxwiz::LinearModule>(in, h, true);
        act(m);
        in = h;
    }
    m.Add<cyxwiz::LinearModule>(in, outputs, true);
    return m;
}

// Forward and gradients of the fused chain equal the model's
void Compare(cyxwiz::SequentialModel& model, const std::string& what, size_t rows, size_t inputs, size_t outputs) {
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    Check(fused != nullptr, what + ": fused (" + why + ")");
    if (!fused) return;
    model.SetTraining(true);
    const auto x = Random({rows, inputs}, 11);
    const auto dy = Random({rows, outputs}, 12);
    const cyxwiz::Tensor want = model.Forward(x);
    const cyxwiz::Tensor want_dx = model.Backward(dy);
    const auto want_grads = model.GetGradients();
    const cyxwiz::Tensor got = fused->Forward(x, true);
    const auto got_grads = fused->Backward(dy);
    const double fd = Difference(got, want);
    Check(fd < 1e-5, what + ": forward differs by " + std::to_string(fd));
    Check(got_grads.size() == want_grads.size(), what + ": the same gradients");
    double gd = 0.0;
    for (const auto& [name, g] : want_grads) {
        const auto it = got_grads.find(name);
        if (it == got_grads.end()) {
            Check(false, what + ": no gradient " + name);
            continue;
        }
        gd = std::max(gd, Difference(it->second, g));
    }
    Check(gd < 1e-4, what + ": gradients differ by " + std::to_string(gd));
    // The input's gradient (SAC's critics), after the same kept forward
    const double xd = Difference(fused->InputGradient(dy), want_dx);
    Check(xd < 1e-4, what + ": the input's gradient differs by " + std::to_string(xd));
    // Without keep: the same forward
    Check(Difference(fused->Forward(x, false), want) < 1e-5, what + ": forward without keep");
}

void CheckParity() {
    struct Shape { size_t inputs; std::vector<size_t> hidden; size_t outputs; size_t rows; };
    const Shape shapes[] = {
        {9, {400, 300}, 3, 1},    // single observation through a wide actor
        {7, {32, 65}, 3, 2},      // multiple short rows with unequal layers
        {4, {64, 64}, 2, 8},      // CartPole's networks, one rollout step
        {4, {64, 64}, 1, 64},     // the value network, one minibatch
        {17, {256, 256}, 6, 64},  // HalfCheetah's, one minibatch
        {348, {256}, 17, 5},      // a wide observation (Humanoid-like), rows not a multiple of 4
        {17, {400, 300}, 6, 256}, // TD3's actor (RL Zoo's 400-300), one minibatch
        {23, {512, 512}, 1, 9},   // the widest layers, rows not a multiple of 4
        {7, {1, 33, 129}, 3, 513},
        {3, {}, 2, 1},            // a single Dense layer, one row
    };
    for (const auto& act : Activations())
        for (const auto& s : shapes) {
            auto model = Chain(s.inputs, s.hidden, s.outputs, act.add);
            std::string what = std::string(act.name) + " " + std::to_string(s.inputs);
            for (size_t h : s.hidden) what += "-" + std::to_string(h);
            what += "-" + std::to_string(s.outputs) + " x" + std::to_string(s.rows);
            try {
                Compare(model, what, s.rows, s.inputs, s.outputs);
            } catch (const std::exception& e) {
                Check(false, what + ": " + e.what());
            }
            std::fflush(stdout);
        }
    // A plain Dense output after an activation on the last hidden layer only
    cyxwiz::SequentialModel last_act;
    last_act.Add<cyxwiz::LinearModule>(5, 9, true);
    last_act.Add<cyxwiz::LinearModule>(9, 3, true);
    last_act.Add<cyxwiz::TanhModule>();
    Compare(last_act, "Dense-Dense-Tanh", 6, 5, 3);
}

// Inputs that are column runs of a wider table (a minibatch's columns, TOFIX206
// 3.2 B2) are read in place from their offset: the same results as owned copies
void CheckViews() {
    const size_t rows = 64, inputs = 4, outputs = 2;
    auto model = Chain(inputs, {64, 64}, outputs, Activations()[0].add);
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    if (!fused) return;
    const auto table = Random({rows, 3 + inputs + 2}, 21);
    const auto x_view = table.Slice(1, 3, 3 + static_cast<int>(inputs));  // offset 3 * rows
    const auto dy_table = Random({rows, 1 + outputs}, 22);
    const auto dy_view = dy_table.Slice(1, 1, 1 + static_cast<int>(outputs));
    const auto owned = [](const cyxwiz::Tensor& t) {
        const float* data = t.ReadData<float>();
        return cyxwiz::Tensor(t.Shape(), std::vector<float>(data, data + t.NumElements()).data());
    };
    const auto x = owned(x_view), dy = owned(dy_view);
    const cyxwiz::Tensor want = fused->Forward(x, true);
    const auto want_grads = fused->Backward(dy);
    const cyxwiz::Tensor got = fused->Forward(x_view, true);
    const auto got_grads = fused->Backward(dy_view);
    Check(Difference(got, want) == 0.0, "a column view's forward equals its copy's");
    double gd = 0.0;
    for (const auto& [name, g] : want_grads) {
        const auto it = got_grads.find(name);
        gd = it == got_grads.end() ? 1.0 : std::max(gd, Difference(it->second, g));
    }
    Check(gd == 0.0, "a column view's gradients equal its copy's (differ by " + std::to_string(gd) + ")");

    // One column at an offset (a [rows, 1] input), and a run of rows (not
    // contiguous: it goes over as a copy): the same results as owned copies
    auto narrow = Chain(1, {8}, 1, Activations()[0].add);
    auto narrow_fused = cyxwiz::FusedMlp::For(narrow, why);
    if (narrow_fused) {
        const auto one = table.Slice(1, 5, 6);
        Check(Difference(narrow_fused->Forward(one, false), narrow_fused->Forward(owned(one), false)) == 0.0,
              "a single column at an offset reads as its copy");
    }
    const auto tall = Random({rows + 9, inputs}, 23);
    const auto some_rows = tall.Slice(0, 4, 4 + static_cast<int>(rows));
    Check(Difference(fused->Forward(some_rows, false), fused->Forward(owned(some_rows), false)) == 0.0,
          "a run of rows reads as its copy");
}

// Two networks in one launch each way (PPO's policy and value networks, TOFIX206
// 3.2 B2) give exactly each one's own Forward and Backward, also when the two
// differ in depth, widths and activation (slope, alpha)
void CheckPairs() {
    struct Pair {
        const char* what;
        size_t inputs, rows;
        std::vector<size_t> hidden_a, hidden_b;
        size_t out_a, out_b;
        size_t act_a, act_b;  // into Activations()
    };
    const Pair pairs[] = {
        {"single row pair", 5, 1, {32, 64}, {64, 32}, 3, 1, 0, 0},
        {"first tiled pair", 5, 9, {32, 64}, {64, 32}, 3, 1, 0, 0},
        {"CartPole policy + value x8", 4, 8, {64, 64}, {64, 64}, 2, 1, 0, 0},
        {"CartPole policy + value x64", 4, 64, {64, 64}, {64, 64}, 2, 1, 0, 0},
        {"HalfCheetah policy + value x64", 17, 64, {256, 256}, {256, 256}, 6, 1, 1, 1},
        {"LeakyReLU 7-33-3 + ELU 7-1-129-1 x13", 7, 13, {33}, {1, 129}, 3, 1, 2, 4},
        {"HalfCheetah SAC critics x256", 23, 256, {256, 256}, {256, 256}, 1, 1, 1, 1},
        {"HalfCheetah TD3 critics x256", 23, 256, {400, 300}, {400, 300}, 1, 1, 1, 1},
    };
    for (const auto& p : pairs) {
        auto a = Chain(p.inputs, p.hidden_a, p.out_a, Activations()[p.act_a].add);
        auto b = Chain(p.inputs, p.hidden_b, p.out_b, Activations()[p.act_b].add);
        std::string why;
        auto fa = cyxwiz::FusedMlp::For(a, why);
        auto fb = cyxwiz::FusedMlp::For(b, why);
        if (!fa || !fb) {
            Check(false, std::string(p.what) + ": fused (" + why + ")");
            continue;
        }
        const auto x = Random({p.rows, p.inputs}, 41);
        const auto dya = Random({p.rows, p.out_a}, 42);
        const auto dyb = Random({p.rows, p.out_b}, 43);
        const auto ya = fa->Forward(x, true);
        const auto ga = fa->Backward(dya);
        const auto xa = fa->InputGradient(dya);
        const auto yb = fb->Forward(x, true);
        const auto gb = fb->Backward(dyb);
        const auto xb = fb->InputGradient(dyb);
        try {
            const auto [pa, pb] = cyxwiz::FusedMlp::ForwardPair(*fa, *fb, x, true);
            const auto [qa, qb] = cyxwiz::FusedMlp::BackwardPair(*fa, dya, *fb, dyb);
            Check(Difference(pa, ya) == 0.0 && Difference(pb, yb) == 0.0, std::string(p.what) + ": the pair's forward");
            double gd = 0.0;
            for (const auto& [want, got] : {std::pair{&ga, &qa}, std::pair{&gb, &qb}})
                for (const auto& [name, g] : *want) {
                    const auto it = got->find(name);
                    gd = it == got->end() ? 1.0 : std::max(gd, Difference(it->second, g));
                }
            Check(gd == 0.0, std::string(p.what) + ": the pair's gradients (differ by " + std::to_string(gd) + ")");
            const auto [ia, ib] = cyxwiz::FusedMlp::InputGradientPair(*fa, dya, *fb, dyb);
            Check(Difference(ia, xa) == 0.0 && Difference(ib, xb) == 0.0,
                  std::string(p.what) + ": the pair's input gradients");
            // Without keep: the same forward, and no backward from it
            const auto [ka, kb] = cyxwiz::FusedMlp::ForwardPair(*fa, *fb, x, false);
            Check(Difference(ka, ya) == 0.0 && Difference(kb, yb) == 0.0, std::string(p.what) + ": forward without keep");
            bool refused = false;
            try {
                cyxwiz::FusedMlp::BackwardPair(*fa, dya, *fb, dyb);
            } catch (const std::exception&) {
                refused = true;
            }
            Check(refused, std::string(p.what) + ": a backward needs a kept pair");
        } catch (const std::exception& e) {
            Check(false, std::string(p.what) + ": " + e.what());
        }
    }
}

void CheckRefusals() {
    std::string why;
    auto wide = Chain(4, {600}, 2, Activations()[0].add);
    Check(!cyxwiz::FusedMlp::For(wide, why) && !why.empty(), "a 600-unit layer is refused: " + why);
    cyxwiz::SequentialModel twice;
    twice.Add<cyxwiz::LinearModule>(4, 8, true);
    twice.Add<cyxwiz::TanhModule>();
    twice.Add<cyxwiz::ReLUModule>();
    twice.Add<cyxwiz::LinearModule>(8, 2, true);
    Check(!cyxwiz::FusedMlp::For(twice, why) && why.find("activation without a Dense") != std::string::npos,
          "two activations in a row are refused: " + why);
    cyxwiz::SequentialModel dropout;
    dropout.Add<cyxwiz::LinearModule>(4, 8, true);
    dropout.Add<cyxwiz::DropoutModule>(0.1f);
    dropout.Add<cyxwiz::LinearModule>(8, 2, true);
    Check(!cyxwiz::FusedMlp::For(dropout, why) && why.find("not a Dense layer") != std::string::npos,
          "a Dropout layer is refused: " + why);
    cyxwiz::SequentialModel mish;
    mish.Add<cyxwiz::LinearModule>(4, 8, true);
    mish.Add<cyxwiz::MishModule>();
    mish.Add<cyxwiz::LinearModule>(8, 2, true);
    Check(!cyxwiz::FusedMlp::For(mish, why), "Mish is not fused: " + why);
}

// A chain inside a larger model (a supervised model's Dense layers between
// other layers): modules [first, end) as one network. The model's own
// ForwardModules / BackwardModules run the rest; the fused backward writes the
// gradients into the chain's layers and returns dX in the same launch. The
// result equals the model's Forward, Backward and GetGradients.
cyxwiz::SequentialModel Surrounded() {
    cyxwiz::SequentialModel m;
    m.Add<cyxwiz::LinearModule>(12, 24, true);
    m.Add<cyxwiz::MishModule>();                  // not fused: the chain starts after it
    m.Add<cyxwiz::LinearModule>(24, 32, true);    // module 2: the chain
    m.Add<cyxwiz::GELUModule>();
    m.Add<cyxwiz::LinearModule>(32, 16, true);
    m.Add<cyxwiz::LeakyReLUModule>(0.1f);
    m.Add<cyxwiz::LinearModule>(16, 5, true);     // module 6: its end
    m.Add<cyxwiz::SigmoidModule>();               // fusable, left outside the range
    return m;
}

void CheckModuleRanges(bool provider) {
    // The whole model in modules ranges is the model's own pass, exactly
    {
        auto a = Surrounded(), b = Surrounded();
        b.SetParameters(a.GetParameters());
        a.SetTraining(true);
        b.SetTraining(true);
        const auto x = Random({7, 12}, 61), dy = Random({7, 5}, 62);
        const auto ya = a.Forward(x);
        const auto yb = b.ForwardModules(b.ForwardModules(x, 0, 3), 3, b.Size());
        Check(Difference(yb, ya) == 0.0, "ForwardModules in two ranges is Forward");
        const auto da = a.Backward(dy);
        const auto db = b.BackwardModules(b.BackwardModules(dy, 3, b.Size()), 0, 3);
        Check(Difference(db, da) == 0.0, "BackwardModules in two ranges is Backward");
        double gd = 0.0;
        const auto gb = b.GetGradients();
        for (const auto& [name, g] : a.GetGradients())
            gd = gb.count(name) ? std::max(gd, Difference(gb.at(name), g)) : 1.0;
        Check(gd == 0.0, "and leaves the same gradients");
    }
    auto model = Surrounded();
    cyxwiz::NeuralOpRequest chain;
    std::string why;
    Check(cyxwiz::FusedMlp::DescribeChain(model, 2, 7, chain, why) && chain.mlp_layers == 3 &&
              chain.mlp_widths[0] == 24 && chain.mlp_widths[3] == 5 &&
              chain.mlp_activations[0] == cyxwiz::NeuralActivation::Gelu &&
              chain.mlp_activations[1] == cyxwiz::NeuralActivation::LeakyRelu &&
              chain.mlp_activations[2] == cyxwiz::NeuralActivation::None && chain.mlp_negative_slope == 0.1f,
          "modules 2-6 are the chain 24-32-16-5 (GELU, Leaky ReLU 0.1): " + why);
    Check(!cyxwiz::FusedMlp::DescribeChain(model, 1, 7, chain, why) && why.find("not a Dense layer") != std::string::npos,
          "a range that starts on Mish is not a chain: " + why);
    Check(!cyxwiz::FusedMlp::DescribeChain(model, 3, 7, chain, why) &&
              why.find("activation without a Dense") != std::string::npos,
          "a range that starts on an activation is not a chain: " + why);
    Check(!cyxwiz::FusedMlp::DescribeChain(model, 6, 9, chain, why), "a range past the model is refused: " + why);

    cyxwiz::FusedMlpCall forward;
    forward.networks = {0};
    forward.rows = 19;
    forward.keep = true;
    cyxwiz::FusedMlpCall backward = forward;
    backward.op = cyxwiz::NeuralOp::MlpBackward;
    backward.input_gradient = true;
    cyxwiz::FusedMlp::Planned planned = cyxwiz::FusedMlp::PlanModules(model, 2, 7, {forward, backward});
    Check(planned.networks.empty() != provider,
          "a provider takes the chain inside the model where it takes networks: " + planned.plan.refusal.text);
    if (planned.networks.empty()) return;

    // The model's own pass, on a copy with the same parameters
    auto reference = Surrounded();
    reference.SetParameters(model.GetParameters());
    model.SetTraining(true);
    reference.SetTraining(true);
    const auto x = Random({19, 12}, 63), dy = Random({19, 5}, 64);
    const auto want = reference.Forward(x);
    const auto want_dx = reference.Backward(dy);
    const auto want_grads = reference.GetGradients();

    cyxwiz::FusedMlp& fused = *planned.networks.front();
    const auto h = model.ForwardModules(x, 0, 2);
    const auto got = model.ForwardModules(fused.Forward(h, true), 7, model.Size());
    Check(Difference(got, want) < 1e-5, "a chain inside the model: forward differs by " +
                                            std::to_string(Difference(got, want)));
    Check(Difference(fused.KeptInput(), h) == 0.0, "the fused forward keeps the input it read");
    const auto g = model.BackwardModules(dy, 7, model.Size());
    const auto chain_dx = fused.BackwardIntoLayers(g, true);
    const auto got_dx = model.BackwardModules(chain_dx, 0, 2);
    const double xd = Difference(got_dx, want_dx);
    Check(xd < 1e-4, "a chain inside the model: dX differs by " + std::to_string(xd));
    const auto got_grads = model.GetGradients();
    double gd = 0.0;
    for (const auto& [name, grad] : want_grads)
        gd = got_grads.count(name) ? std::max(gd, Difference(got_grads.at(name), grad)) : 1.0;
    Check(gd < 1e-4 && got_grads.size() == want_grads.size(),
          "a chain inside the model: every layer's gradients (the chain's set by the fused backward) differ by " +
              std::to_string(gd));
    std::printf("chain inside a model 12-24 | 24-32-16-5 | x19: forward %.2g, dX %.2g, gradients %.2g\n",
                Difference(got, want), xd, gd);

    // A chain at the model's input: the backward's gradients without dX
    auto front = Chain(6, {20, 9}, 3, Activations()[1].add);
    auto front_reference = Chain(6, {20, 9}, 3, Activations()[1].add);
    front_reference.SetParameters(front.GetParameters());
    front.SetTraining(true);
    front_reference.SetTraining(true);
    backward.input_gradient = false;
    forward.rows = 11;
    backward.rows = 11;
    planned = cyxwiz::FusedMlp::PlanModules(front, 0, front.Size(), {forward, backward});
    Check(!planned.networks.empty(), "a whole model planned as a range: " + planned.plan.refusal.text);
    if (planned.networks.empty()) return;
    const auto fx = Random({11, 6}, 65), fdy = Random({11, 3}, 66);
    front_reference.Forward(fx);
    front_reference.Backward(fdy);
    planned.networks.front()->Forward(fx, true);
    const auto none = planned.networks.front()->BackwardIntoLayers(fdy, false);
    Check(none.Shape().empty(), "no dX when it is not asked for");
    gd = 0.0;
    const auto fg = front.GetGradients();
    for (const auto& [name, grad] : front_reference.GetGradients())
        gd = fg.count(name) ? std::max(gd, Difference(fg.at(name), grad)) : 1.0;
    Check(gd < 1e-4, "the gradients without dX differ by " + std::to_string(gd));
}

// The gradient setter keeps the layer's shapes
void CheckGradientSetter() {
    cyxwiz::LinearModule linear(3, 2, true);
    bool refused = false;
    try {
        linear.SetGradients(Random({3, 2}, 71), Random({2}, 72));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "SetGradients refuses a weight gradient of the wrong shape");
    const auto w = Random({2, 3}, 73), b = Random({2}, 74);
    linear.SetGradients(w, b);
    const auto grads = linear.GetGradients();
    Check(grads.count("weight") && Difference(grads.at("weight"), w) == 0.0 && grads.count("bias") &&
              Difference(grads.at("bias"), b) == 0.0,
          "GetGradients reports what SetGradients set");
}

// One forward + backward, both ways (the time includes reading one value back)
void Time(const char* what, size_t inputs, const std::vector<size_t>& hidden, size_t outputs, size_t rows) {
    auto model = Chain(inputs, hidden, outputs, Activations()[0].add);
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    if (!fused) return;
    model.SetTraining(true);
    const auto x = Random({rows, inputs}, 21);
    const auto dy = Random({rows, outputs}, 22);
    const auto sync = [](const cyxwiz::Tensor& t) { volatile float v = t.ReadData<float>()[0]; (void)v; };
    const auto run = [&](bool use_fused, int n) {
        cyxwiz::Tensor last;
        for (int i = 0; i < n; ++i) {
            if (use_fused) {
                fused->Forward(x, true);
                last = fused->Backward(dy).begin()->second;
            } else {
                model.Forward(x);
                model.Backward(dy);
                last = model.GetGradients().begin()->second;
            }
        }
        sync(last);
    };
    double ms[2];
    for (int k = 0; k < 2; ++k) {
        run(k == 1, 5);  // warm-up
        const auto start = std::chrono::steady_clock::now();
        run(k == 1, 200);
        ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 200.0;
    }
    std::printf("%-34s layers %.3f ms, fused %.3f ms per forward+backward (%.1fx)\n", what, ms[0], ms[1],
                ms[1] > 0.0 ? ms[0] / ms[1] : 0.0);
}

// A policy and a value network: each fused alone against both in one pair
void TimePair(const char* what, size_t inputs, size_t hidden, size_t outputs, size_t rows) {
    auto a = Chain(inputs, {hidden, hidden}, outputs, Activations()[0].add);
    auto b = Chain(inputs, {hidden, hidden}, 1, Activations()[0].add);
    std::string why;
    auto fa = cyxwiz::FusedMlp::For(a, why);
    auto fb = cyxwiz::FusedMlp::For(b, why);
    if (!fa || !fb) return;
    const auto x = Random({rows, inputs}, 51);
    const auto dya = Random({rows, outputs}, 52);
    const auto dyb = Random({rows, 1}, 53);
    const auto run = [&](bool pair, int n) {
        cyxwiz::Tensor last;
        for (int i = 0; i < n; ++i) {
            if (pair) {
                cyxwiz::FusedMlp::ForwardPair(*fa, *fb, x, true);
                last = cyxwiz::FusedMlp::BackwardPair(*fa, dya, *fb, dyb).second.begin()->second;
            } else {
                fa->Forward(x, true);
                fa->Backward(dya);
                fb->Forward(x, true);
                last = fb->Backward(dyb).begin()->second;
            }
        }
        volatile float v = last.ReadData<float>()[0];
        (void)v;
    };
    double ms[2];
    for (int k = 0; k < 2; ++k) {
        run(k == 1, 5);
        const auto start = std::chrono::steady_clock::now();
        run(k == 1, 200);
        ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 200.0;
    }
    std::printf("%-34s apart %.3f ms, pair %.3f ms per forward+backward of both (%.1fx)\n", what, ms[0], ms[1],
                ms[1] > 0.0 ? ms[0] / ms[1] : 0.0);
}

// `count <fused|layers> <n> [inputs hidden outputs rows]`: n forward + backward
// passes of one path and nothing else, for a CUDA call counter
// (cyxwiz-cuda-call-counter) to count per pass: run with n and with 0.
int CountMode(int argc, char** argv) {
    const bool use_fused = std::string(argv[2]) == "fused";
    const int n = std::atoi(argv[3]);
    const size_t inputs = argc > 7 ? std::strtoul(argv[4], nullptr, 10) : 4;
    const size_t hidden = argc > 7 ? std::strtoul(argv[5], nullptr, 10) : 64;
    const size_t outputs = argc > 7 ? std::strtoul(argv[6], nullptr, 10) : 2;
    const size_t rows = argc > 7 ? std::strtoul(argv[7], nullptr, 10) : 64;
    auto model = Chain(inputs, {hidden, hidden}, outputs, Activations()[0].add);
    model.SetTraining(true);
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    if (use_fused && !fused) {
        std::printf("not fused: %s\n", why.c_str());
        return EXIT_FAILURE;
    }
    const auto x = Random({rows, inputs}, 31);
    const auto dy = Random({rows, outputs}, 32);
    // Both inputs on the device before counting (a trainer's are)
    volatile float warm = x.ReadData<float>()[0] + dy.ReadData<float>()[0];
    (void)warm;
    x.GetSemanticArray();
    dy.GetSemanticArray();
    cyxwiz::Tensor last;
    for (int i = 0; i < n; ++i) {
        if (use_fused) {
            fused->Forward(x, true);
            last = fused->Backward(dy).begin()->second;
        } else {
            model.Forward(x);
            model.Backward(dy);
            last = model.GetGradients().begin()->second;
        }
    }
    if (n > 0) {
        volatile float v = last.ReadData<float>()[0];
        (void)v;
    }
    std::printf("%s: %d passes of %zu-%zu-%zu-%zu x%zu\n", use_fused ? "fused" : "layers", n, inputs, hidden, hidden,
                outputs, rows);
    return EXIT_SUCCESS;
}

// Whether a provider takes `op` on this device for CartPole's policy
// (4-64-64-2, tanh): one rollout step forward, a 64-row minibatch backward
bool ProviderServes(cyxwiz::NeuralOp op) {
    cyxwiz::NeuralOpRequest r;
    r.op = op;
    r.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = op == cyxwiz::NeuralOp::MlpForward ? 1 : 64;
    r.training = op == cyxwiz::NeuralOp::MlpBackward;
    r.mlp_layers = 3;
    const size_t widths[] = {4, 64, 64, 2};
    for (size_t l = 0; l < 4; ++l) r.mlp_widths[l] = widths[l];
    r.mlp_activations[0] = r.mlp_activations[1] = cyxwiz::NeuralActivation::Tanh;
    return cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(r) != nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_fused_mlp")) return EXIT_FAILURE;
    if (argc >= 4 && std::string(argv[1]) == "count") return CountMode(argc, argv);
    const cyxwiz::test::ExpectedComputePath expected = cyxwiz::test::ReadExpectedComputePath();
    const cyxwiz::DeviceType platform = cyxwiz::CaptureCurrentNeuralDeviceTarget().platform;
    // The refusals first: their declined probes (a 600-unit layer) are the
    // point of the check, not calls off the required path
    CheckRefusals();
    CheckGradientSetter();
    // Every provider call below, for CYXWIZ_EXPECT_PATH
    const cyxwiz::NeuralDispatchTally tally;
    // Each op on its own: FusedMlp takes a network only when one provider
    // runs both its forward and its backward
    const bool forward_served = ProviderServes(cyxwiz::NeuralOp::MlpForward);
    const bool backward_served = ProviderServes(cyxwiz::NeuralOp::MlpBackward);
    if (!forward_served) std::printf("mlp_forward: no provider runs it on this device\n");
    if (!backward_served) std::printf("mlp_backward: no provider runs it on this device\n");
    auto probe = Chain(4, {64, 64}, 2, Activations()[0].add);
    std::string why;
    const bool fused = cyxwiz::FusedMlp::For(probe, why) != nullptr;
    // A provider that takes the networks and is not used is a failure, not a skip
    Check(fused == (forward_served && backward_served), "FusedMlp runs where a provider takes the networks: " + why);
    if (fused) {
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
        // Parity past the OpenCL provider's ceiling (5,000,000 rows x weights)
        // too: TD3's actor 17-400-300-6 x256 (32.9M), and the pairs HalfCheetah
        // policy + value x64 (9.1M), SAC's critics x256 (36.7M) and TD3's
        // critics x256 (66.3M), and the timed HalfCheetah pair x64 (9.1M), are
        // above it and would stay on ArrayFire
        const OpenclMlpCeilingOverride no_ceiling(0);
#endif
        CheckParity();
        CheckModuleRanges(true);
        CheckViews();
        CheckPairs();
        Time("CartPole policy 4-64-64-2 x8", 4, {64, 64}, 2, 8);
        Time("CartPole minibatch 4-64-64-2 x64", 4, {64, 64}, 2, 64);
        Time("HalfCheetah 17-256-256-6 x64", 17, {256, 256}, 6, 64);
        TimePair("CartPole pair x8", 4, 64, 2, 8);
        TimePair("CartPole pair x64", 4, 64, 2, 64);
        TimePair("HalfCheetah pair x1", 17, 256, 6, 1);
        TimePair("HalfCheetah pair x64", 17, 256, 6, 64);
    } else {
        CheckModuleRanges(false);  // the ranges themselves, and the refusal
        std::printf("fused comparison not run: %s\n", why.c_str());
    }
    const std::string required = cyxwiz::test::RequiredProvider(expected, cyxwiz::GpuOperationFamily::FusedMlp, platform);
    if (!required.empty()) {
        // A required path that did not run is a failure, not a skip
        if (!cyxwiz::test::ReportComputePathViolations(
                expected,
                cyxwiz::test::DispatchViolations(tally, required,
                                                 {{"fused MLP", cyxwiz::NeuralOp::MlpForward},
                                                  {"fused MLP", cyxwiz::NeuralOp::MlpBackward}}),
                "test_fused_mlp"))
            ++failures;
        else
            std::printf("compute path: the networks ran on %s, as required\n", required.c_str());
    }
    if (failures == 0) std::printf("test_fused_mlp: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
