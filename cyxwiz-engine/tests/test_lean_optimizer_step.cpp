// The training step stores each layer's new weights before it steps the next
// layer, and Adam steps a large tensor one of its three at a time: the values
// are those of a step over the whole model written back at the end, bit for bit
// (every optimizer, clip, penalty, frozen layers), while the memory it adds is
// that of its largest layers and not of the model. Also: a refused step changes
// no weight, and an optimizer that does not report its parameters is stored.
#include "../src/core/executable_model.h"
#include "../src/core/optimizer_step.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

using Tensors = std::map<std::string, Tensor>;
constexpr size_t kMiB = size_t{1} << 20;

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << message << "\n";
}

Tensor Random(const std::vector<size_t>& shape, unsigned seed, float scale) {
    size_t n = 1;
    for (const size_t d : shape) n *= d;
    std::vector<float> values(n);
    std::mt19937 rng(seed);
    for (float& v : values) v = scale * (static_cast<float>(rng() >> 8) / 8388608.0f - 1.0f);
    return Tensor(shape, values.data(), DataType::Float32);
}

bool SameBits(const Tensor& a, const Tensor& b) {
    return a.Shape() == b.Shape() && a.GetDataType() == b.GetDataType() &&
           std::memcmp(a.ReadData(), b.ReadData(), a.NumBytes()) == 0;
}

// The first name whose tensors differ, empty when none does.
std::string FirstDifference(const Tensors& a, const Tensors& b) {
    if (a.size() != b.size()) return "the number of tensors";
    for (const auto& [name, tensor] : a) {
        const auto other = b.find(name);
        if (other == b.end() || !SameBits(tensor, other->second)) return name;
    }
    return {};
}

SequentialExecutableModel Network() {
    auto model = std::make_unique<SequentialModel>();
    model->Add<LinearModule>(7, 11);
    model->Add<ReLUModule>();
    model->Add<LinearModule>(11, 9);
    model->Add<LinearModule>(9, 9);
    model->Add<LinearModule>(9, 3);
    model->FreezeLayer(2);
    unsigned seed = 1;
    Tensors weights = model->GetParameters();
    for (auto& [name, weight] : weights) weight = Random(weight.Shape(), seed++, 0.5f);
    model->SetParameters(weights);
    return SequentialExecutableModel(std::move(model));
}

Tensors Gradients(const Tensors& params, unsigned seed) {
    Tensors gradients;
    for (const auto& [name, param] : params) gradients[name] = Random(param.Shape(), seed++, 0.3f);
    return gradients;
}

// The step over the whole model, stored at its end.
void StepWhole(IExecutableModel& model, Optimizer& optimizer, Tensors gradients, const OptimizerStepSettings& settings) {
    Tensors params = model.GetTrainableParameters();
    for (auto& [name, gradient] : gradients) {
        if (settings.regularization_l1 > 0.0f) gradient = gradient + params.at(name).Sign() * settings.regularization_l1;
        if (settings.regularization_l2 > 0.0f) gradient = gradient + params.at(name) * (2.0f * settings.regularization_l2);
    }
    if (settings.grad_clip_norm > 0.0f) ClipGradientsByGlobalNorm(gradients, settings.grad_clip_norm);
    optimizer.Step(params, gradients);
    model.SetParameters(params);
}

void CheckSameValues() {
    const std::vector<std::pair<std::string, std::function<std::unique_ptr<Optimizer>()>>> optimizers = {
        {"SGD", [] { return std::make_unique<SGDOptimizer>(0.05); }},
        {"SGD, Nesterov", [] { return std::make_unique<SGDOptimizer>(0.05, 0.9, 0.01, true); }},
        {"Adam", [] { return std::make_unique<AdamOptimizer>(0.01); }},
        {"AdamW",
         [] {
             auto optimizer = std::make_unique<AdamWOptimizer>(0.01, 0.9, 0.999, 1e-8, 0.1);
             optimizer->SetNoDecayParameters({"layer0.bias", "layer3.bias"});
             return optimizer;
         }},
        {"NAdam", [] { return std::make_unique<NAdamOptimizer>(0.01); }},
        {"RMSprop", [] { return std::make_unique<RMSpropOptimizer>(0.01, 0.99, 1e-8, 0.9); }},
        {"AdaGrad", [] { return std::make_unique<AdaGradOptimizer>(0.01); }},
        {"Adadelta", [] { return std::make_unique<AdadeltaOptimizer>(); }},
        {"LAMB", [] { return std::make_unique<LAMBOptimizer>(0.01); }},
    };
    for (const auto& [name, make] : optimizers) {
        for (const bool clip_and_penalty : {false, true}) {
            OptimizerStepSettings settings;
            if (clip_and_penalty) {
                settings.grad_clip_norm = 0.5f;
                settings.regularization_l1 = 0.001f;
                settings.regularization_l2 = 0.01f;
            }
            auto lean = Network(), whole = Network();
            const auto lean_optimizer = make(), whole_optimizer = make();
            const std::string what = name + (clip_and_penalty ? ", clip and penalty" : "");
            for (unsigned step = 0; step < 4; ++step) {
                Tensors gradients = Gradients(lean.GetTrainableParameters(), 100 * (step + 1));
                StepWhole(whole, *whole_optimizer, gradients, settings);
                ApplyOptimizerStep(lean, *lean_optimizer, gradients, settings);
            }
            const std::string weight = FirstDifference(lean.GetParameters(), whole.GetParameters());
            Check(weight.empty(), what + ": the weights differ in " + weight);
            Check(SameBits(lean.GetParameters().at("layer2.weight"), Network().GetParameters().at("layer2.weight")),
                  what + ": a frozen layer keeps its weights");
            OptimizerState a, b;
            std::string error;
            Check(lean_optimizer->ExportState(a, error) && whole_optimizer->ExportState(b, error), what + ": " + error);
            const std::string moment = FirstDifference(a.tensors, b.tensors);
            Check(moment.empty() && a.step_count == b.step_count && a.step_count == 4,
                  what + ": the optimizer's state differs in " + moment);
        }
    }
}

// One tensor past the limit against the same numbers as two tensors below it:
// the weights and both moments.
template <typename AdamType>
void CheckLargeTensor(const std::string& name, AdamType together, AdamType apart) {
    const size_t rows = 4300, columns = 4096, half = rows / 2;
    Check(rows * columns * 4 >= Optimizer::kStepInTurnBytes && half * columns * 4 < Optimizer::kStepInTurnBytes,
          "the sizes are on the two sides of the limit");
    const auto rows_of = [&](const Tensor& t, size_t first) {
        return Tensor({half, columns}, t.ReadData<float>() + first * columns, DataType::Float32);
    };
    Tensors one{{"w", Random({rows, columns}, 5, 0.5f)}};
    Tensors two{{"a", rows_of(one.at("w"), 0)}, {"b", rows_of(one.at("w"), half)}};
    for (unsigned step = 0; step < 2; ++step) {
        const Tensor gradient = Random({rows, columns}, 50 + step, 0.3f);
        together.Step(one, {{"w", gradient}});
        apart.Step(two, {{"a", rows_of(gradient, 0)}, {"b", rows_of(gradient, half)}});
    }
    // One kernel or three: the same bits on the CPU, a GPU may round otherwise
    const bool exact = af::getActiveBackend() == AF_BACKEND_CPU;
    const auto same = [&](const Tensor& a, const Tensor& b) {
        if (exact) return SameBits(a, b);
        const float *x = a.ReadData<float>(), *y = b.ReadData<float>();
        for (size_t i = 0; i < a.NumElements(); ++i)
            if (!(std::fabs(x[i] - y[i]) <= 1e-6f)) return false;
        return true;
    };
    Check(same(rows_of(one.at("w"), 0), two.at("a")) && same(rows_of(one.at("w"), half), two.at("b")),
          name + ": a tensor stepped in turn has the values of one kernel's step");
    OptimizerState whole, halves;
    std::string error;
    Check(together.ExportState(whole, error) && apart.ExportState(halves, error), name + ": " + error);
    for (const std::string moment : {"first_moment/", "second_moment/"})
        Check(same(rows_of(whole.tensors.at(moment + "w"), 0), halves.tensors.at(moment + "a")) &&
                  same(rows_of(whole.tensors.at(moment + "w"), half), halves.tensors.at(moment + "b")),
              name + ": its " + moment + " is that of one kernel's step");
}

// How far the step's memory rises above what is held between steps: ArrayFire
// keeps what it allocated, so its total after the step is the step's peak.
double RiseMiB(const std::function<void()>& step) {
    af::sync();
    af::deviceGC();
    size_t before = 0, after = 0, buffers = 0, locked = 0, locked_buffers = 0;
    af::deviceMemInfo(&before, &buffers, &locked, &locked_buffers);
    step();
    af::sync();
    af::deviceMemInfo(&after, &buffers, &locked, &locked_buffers);
    return (static_cast<double>(after) - static_cast<double>(before)) / kMiB;
}

// `layers` Dense layers of width x width without a bias.
void CheckPeak(const std::string& what, size_t layers, size_t width, bool clip, double limit_mib) {
    auto sequential = std::make_unique<SequentialModel>();
    for (size_t i = 0; i < layers; ++i) sequential->Add<LinearModule>(width, width, false);
    SequentialExecutableModel model(std::move(sequential));
    const Tensors gradients = [&] {
        Tensors made;
        for (const auto& [name, param] : model.GetTrainableParameters()) {
            af::array values = af::randu(static_cast<dim_t>(width), static_cast<dim_t>(width)) - 0.5f;
            values.eval();
            made[name] = Tensor::FromSemanticArray(values, param.Shape());
        }
        return made;
    }();
    AdamOptimizer optimizer(0.001);
    AdamRoute route;
    OptimizerStepSettings settings;
    settings.joint_adam = &route;
    if (clip) settings.grad_clip_norm = 0.5f;
    const auto lean = [&] {
        Tensors own = gradients;
        ApplyOptimizerStep(model, optimizer, own, settings);
    };
    lean();  // makes the moments, which stay
    const double rise = RiseMiB(lean);
    const double whole = RiseMiB([&] { StepWhole(model, optimizer, gradients, settings); });
    const double weights = static_cast<double>(layers * width * width * 4) / kMiB;
    std::cout << what << ": " << weights << " MiB of weights; the step rises by " << rise
              << " MiB, stored at its end by " << whole << " MiB\n";
    Check(rise <= limit_mib, what + ": the step rises by " + std::to_string(rise) + " MiB, more than " +
                                 std::to_string(limit_mib));
    Check(whole >= weights * 0.9, what + ": a step stored at its end holds the weights twice, or the measure is wrong");
    Check(!route.together && route.why.find("layer by layer") != std::string::npos,
          what + ": the joint step is left for its size: " + route.why);
}

class Silent final : public Optimizer {  // steps without saying so
public:
    void Step(Tensors& parameters, const Tensors& gradients) override {
        for (auto& [name, param] : parameters)
            if (gradients.count(name)) param = param - gradients.at(name);
    }
    void ZeroGrad() override {}
};

void CheckRefusedAndSilent() {
    auto model = Network();
    const Tensors before = model.GetParameters();
    Tensors gradients = Gradients(model.GetTrainableParameters(), 9);
    gradients["layer4.weight"] = Random({4, 9}, 1, 1.0f);
    AdamOptimizer adam(0.01);
    bool refused = false;
    try {
        ApplyOptimizerStep(model, adam, gradients, {});
    } catch (const std::exception&) {
        refused = true;
    }
    Check(refused && FirstDifference(model.GetParameters(), before).empty() && adam.GetStepCount() == 0,
          "a gradient of the wrong shape is refused before any weight changes");

    Silent silent;
    gradients = Gradients(model.GetTrainableParameters(), 9);
    ApplyOptimizerStep(model, silent, gradients, {});
    Check(SameBits(model.GetParameters().at("layer0.weight"), before.at("layer0.weight") - gradients.at("layer0.weight")) &&
              SameBits(model.GetParameters().at("layer4.bias"), before.at("layer4.bias") - gradients.at("layer4.bias")),
          "the weights of an optimizer that does not report them are stored");
}

}  // namespace

int main() try {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    CheckSameValues();
    CheckRefusedAndSilent();
    for (const float limit : {-1.0f, std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()}) {
        auto model = Network();
        auto before = model.GetTrainableParameters();
        auto gradients = Gradients(before, 7);
        SGDOptimizer opt(0.01);
        OptimizerStepSettings settings;
        settings.grad_clip_norm = limit;
        try {
            ApplyOptimizerStep(model, opt, gradients, settings);
            Check(false, "invalid clip limit accepted");
        } catch (const std::invalid_argument&) {
            Check(opt.GetStepCount() == 0 && FirstDifference(before, model.GetTrainableParameters()).empty(),
                  "refuse invalid clipping before the optimizer step");
        }
    }
    const AdamOptimizer adam(0.01);
    CheckLargeTensor("Adam", adam, adam);
    const AdamWOptimizer adamw(0.01, 0.9, 0.999, 1e-8, 0.1);
    CheckLargeTensor("AdamW", adamw, adamw);
    // One tensor's new value beside its old one, and one more in flight
    CheckPeak("large layers", 5, 4096, false, 2 * 64 + 8);
    CheckPeak("large layers, clipped", 5, 4096, true, 2 * 64 + 8);
    // Small tensors: up to 64 MiB not waited for, three new ones each
    CheckPeak("many small layers", 40, 1448, false, 4 * 64 + 8);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) : std::string("The lean step passed")) << "\n";
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cout << "FAIL: " << e.what() << "\n";
    return 1;
}
