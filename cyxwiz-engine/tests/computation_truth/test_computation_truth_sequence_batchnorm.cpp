// Batch Norm inside a Conv1D section (TOFIX251 251.10d): the backend's
// SequenceBatchNormModule on a time-first [L, C, N] batch, each channel's
// statistics over the rows' real steps only.
//
// Against PyTorch (fixtures/sequence_batchnorm_pytorch.json,
// reference/generate_sequence_batchnorm_fixtures.py, float64):
// - torch.nn.BatchNorm1d on the whole batch, and on the [R, C] real steps of
//   a padded batch (the padding holding 1000) scattered back with 0 at the
//   padding: four training batches and one evaluation batch per case, with
//   the output, dL/dx, dL/dgamma, dL/dbeta and the running statistics after
//   each (torch's unbiased running variance with R); a set eps and momentum,
//   a row of 0 steps, a variance near eps;
// - a section, Conv1D (stride 2) -> Batch Norm -> ReLU -> Max Pool 1D -> the
//   closing mean + std, each row's Conv1D and pools alone and the Batch Norm
//   over every row's real steps together, with the weights' gradients.
//
// Engine against itself: whatever the padding holds (0, NaN, +-Inf, +-1e30)
// the same bits and a gradient of exactly 0 there; lengths that are all L
// give the bits of no lengths; in evaluation each row alone gives its bits in
// the padded batch; one real step in all (R = 1) gives beta, a running
// variance with the factor 1 and an input gradient of 0, where torch raises;
// no real step (R = 0) gives 0 and leaves the running statistics; lengths
// serve one forward; a frozen module that keeps its statistics runs as in
// evaluation; the parameter and gradient keys are BatchNormModule's; a
// mismatched input or lengths batch, and a Backward with no Forward, are
// refused.
//
// Batch first ([N, L, C], SequenceTimeAxis::BatchFirst): every case and the
// section on the turned data give the time-first bits (outputs, gradients,
// running statistics), and the padding changes nothing.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <arrayfire.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::SequenceTimeAxis;
using cyxwiz::SequenceWindow;
using cyxwiz::Tensor;

int g_failures = 0;
double g_torch_worst = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

std::vector<float> Host(const Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths(const std::vector<int32_t>& lengths, size_t steps) {
    return std::make_shared<const cyxwiz::SequenceLengths>(
        Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), steps);
}

Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto wide = j.at("values").get<std::vector<double>>();
    std::vector<float> values(wide.size());
    std::transform(wide.begin(), wide.end(), values.begin(), [](double v) { return static_cast<float>(v); });
    return Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

// [L, C, N] -> [N, L, C] on the host, so the checks do not rest on Tensor::Permute.
Tensor TurnToBatchFirst(const Tensor& time_first) {
    const size_t steps = time_first.Shape()[0], channels = time_first.Shape()[1], batch = time_first.Shape()[2];
    const auto in = Host(time_first);
    std::vector<float> out(in.size());
    for (size_t t = 0; t < steps; ++t)
        for (size_t ch = 0; ch < channels; ++ch)
            for (size_t b = 0; b < batch; ++b)
                out[(b * steps + t) * channels + ch] = in[(t * channels + ch) * batch + b];
    return Tensor({batch, steps, channels}, out.data());
}

// [N, L, C] -> [L, C, N], on the host.
Tensor TurnToTimeFirst(const Tensor& batch_first) {
    const size_t batch = batch_first.Shape().at(0), steps = batch_first.Shape().at(1), channels = batch_first.Shape().at(2);
    const auto in = Host(batch_first);
    std::vector<float> out(in.size());
    for (size_t t = 0; t < steps; ++t)
        for (size_t ch = 0; ch < channels; ++ch)
            for (size_t b = 0; b < batch; ++b)
                out[(t * channels + ch) * batch + b] = in[(b * steps + t) * channels + ch];
    return Tensor({steps, channels, batch}, out.data());
}

struct Tolerance {
    double atol = 2e-5;
    double rtol = 2e-4;
};

// Within atol + rtol |torch| (BatchNorm1d's own oracle's tolerance; a variance
// near eps: 1e-4 + 1e-3 |torch|).
void CheckAgainstTorch(const Tensor& actual, const json& expected, const std::string& what, Tolerance tol = {}) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<double>>();
    bool same = actual.Shape() == shape && actual.NumElements() == values.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        if (std::isnan(diff)) {
            same = false;
            break;
        }
        g_torch_worst = (std::max)(g_torch_worst, diff);
        same = diff <= tol.atol + tol.rtol * std::abs(values[i]);
    }
    Check(same, what + " is PyTorch's");
}

std::unique_ptr<cyxwiz::SequenceBatchNormModule> MakeBatchNorm(const json& c,
                                                               SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst) {
    auto module = std::make_unique<cyxwiz::SequenceBatchNormModule>(
        c.at("channels").get<int>(), c.at("epsilon").get<float>(), c.at("momentum").get<float>(), axis);
    module->SetParameters({{"gamma", ReadTensor(c.at("parameters").at("gamma"))},
                           {"beta", ReadTensor(c.at("parameters").at("beta"))}});
    return module;
}

// One case: its batches through one module, the running statistics carrying.
void CheckCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const Tolerance tol = name.find("near_eps") != std::string::npos ? Tolerance{1e-4, 1e-3} : Tolerance{};
    auto module = MakeBatchNorm(c);
    auto turned = MakeBatchNorm(c, SequenceTimeAxis::BatchFirst);
    size_t at = 0;
    for (const auto& batch : c.at("batches")) {
        const std::string label = name + " batch " + std::to_string(at++);
        const Tensor x = ReadTensor(batch.at("input"));
        module->SetTraining(batch.at("training").get<bool>());
        if (c.contains("lengths"))
            module->SetSequenceLengths(Lengths(c.at("lengths").get<std::vector<int32_t>>(), x.Shape()[0]));
        const Tensor upstream = ReadTensor(batch.at("grad_output"));
        const Tensor y = module->Forward(x);
        const Tensor dx = module->Backward(upstream);
        CheckAgainstTorch(y, batch.at("output"), label + ": the output", tol);
        CheckAgainstTorch(dx, batch.at("grad_input"), label + ": the input gradient", tol);
        const auto gradients = module->GetGradients();
        CheckAgainstTorch(gradients.at("gamma"), batch.at("grad_gamma"), label + ": dL/dgamma", tol);
        CheckAgainstTorch(gradients.at("beta"), batch.at("grad_beta"), label + ": dL/dbeta", tol);
        const auto state = module->GetParameters();
        CheckAgainstTorch(state.at("running_mean"), batch.at("running_mean"), label + ": the running mean", tol);
        CheckAgainstTorch(state.at("running_var"), batch.at("running_var"), label + ": the running variance", tol);

        turned->SetTraining(batch.at("training").get<bool>());
        if (c.contains("lengths"))
            turned->SetSequenceLengths(Lengths(c.at("lengths").get<std::vector<int32_t>>(), x.Shape()[0]));
        bool same = SameBits(Host(TurnToTimeFirst(turned->Forward(TurnToBatchFirst(x)))), Host(y)) &&
                    SameBits(Host(TurnToTimeFirst(turned->Backward(TurnToBatchFirst(upstream)))), Host(dx));
        const auto turned_gradients = turned->GetGradients();
        for (const char* key : {"gamma", "beta"})
            same = same && SameBits(Host(turned_gradients.at(key)), Host(gradients.at(key)));
        const auto turned_state = turned->GetParameters();
        for (const char* key : {"running_mean", "running_var"})
            same = same && SameBits(Host(turned_state.at(key)), Host(state.at(key)));
        Check(same, label + ", batch first: the time-first bits (output, gradients, running statistics)");
    }
}

// The section: Conv1D -> Batch Norm -> ReLU -> Max Pool 1D -> the closing pool.
struct Section {
    SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst;
    std::unique_ptr<cyxwiz::Conv1DModule> conv;
    std::unique_ptr<cyxwiz::SequenceBatchNormModule> bn;
    std::unique_ptr<cyxwiz::ReLUModule> relu;
    std::unique_ptr<cyxwiz::MaxPool1DModule> pool;
    std::unique_ptr<cyxwiz::SequencePoolModule> close;
    SequenceWindow conv_window, pool_window;
};

Section MakeSection(const json& c, int channels_in, SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst) {
    const json& g = c.at("conv");
    const json& p = c.at("pool");
    Section s;
    s.axis = axis;
    s.conv = std::make_unique<cyxwiz::Conv1DModule>(channels_in, g.at("filters").get<int>(), g.at("kernel_size").get<int>(),
                                                    g.at("stride").get<int>(), g.at("padding").get<int>(), 1, true, 1,
                                                    axis);
    s.bn = std::make_unique<cyxwiz::SequenceBatchNormModule>(g.at("filters").get<int>(), 1e-5f, 0.1f, axis);
    s.relu = std::make_unique<cyxwiz::ReLUModule>();
    s.pool = std::make_unique<cyxwiz::MaxPool1DModule>(p.at("kernel_size").get<int>(), p.at("stride").get<int>(),
                                                       p.at("padding").get<int>(), axis);
    s.close = std::make_unique<cyxwiz::SequencePoolModule>(cyxwiz::SequencePoolStatistic::MeanStd, axis);
    s.conv_window = {g.at("kernel_size").get<size_t>(), g.at("stride").get<size_t>(), g.at("padding").get<size_t>(), 1};
    s.pool_window = {p.at("kernel_size").get<size_t>(), p.at("stride").get<size_t>(), p.at("padding").get<size_t>(), 1};
    const json& params = c.at("parameters");
    s.conv->SetParameters({{"weights", ReadTensor(params.at("conv.weights"))}, {"bias", ReadTensor(params.at("conv.bias"))}});
    s.bn->SetParameters({{"gamma", ReadTensor(params.at("bn.gamma"))}, {"beta", ReadTensor(params.at("bn.beta"))}});
    return s;
}

struct Run {
    std::vector<float> y, dx, conv_w, conv_b, gamma, beta, running_mean, running_var;
    Tensor y_tensor, dx_tensor;
};

// x and the input gradient time first, whatever the section's axis.
Run RunSection(Section& s, const Tensor& x, const Tensor& upstream, const std::vector<int32_t>& lengths) {
    const size_t steps = x.Shape()[0];
    const bool batch_first = s.axis == SequenceTimeAxis::BatchFirst;
    s.conv->SetSequenceLengths(Lengths(lengths, steps));
    s.bn->SetLengthWindows({s.conv_window});
    s.bn->SetSequenceLengths(Lengths(lengths, steps));
    s.pool->SetLengthWindows({s.conv_window});
    s.pool->SetSequenceLengths(Lengths(lengths, steps));
    s.close->SetLengthWindows({s.conv_window, s.pool_window});
    s.close->SetSequenceLengths(Lengths(lengths, steps));
    Tensor h = s.close->Forward(s.pool->Forward(s.relu->Forward(s.bn->Forward(s.conv->Forward(batch_first ? TurnToBatchFirst(x) : x)))));
    Run run;
    run.y_tensor = h;
    run.y = Host(h);
    const Tensor dx = s.conv->Backward(s.bn->Backward(s.relu->Backward(s.pool->Backward(s.close->Backward(upstream)))));
    run.dx_tensor = batch_first ? TurnToTimeFirst(dx) : dx;
    run.dx = Host(run.dx_tensor);
    const auto conv_gradients = s.conv->GetGradients();
    const auto bn_gradients = s.bn->GetGradients();
    run.conv_w = Host(conv_gradients.at("weights"));
    run.conv_b = Host(conv_gradients.at("bias"));
    run.gamma = Host(bn_gradients.at("gamma"));
    run.beta = Host(bn_gradients.at("beta"));
    const auto state = s.bn->GetParameters();
    run.running_mean = Host(state.at("running_mean"));
    run.running_var = Host(state.at("running_var"));
    return run;
}

bool SameRun(const Run& a, const Run& b) {
    return SameBits(a.y, b.y) && SameBits(a.dx, b.dx) && SameBits(a.conv_w, b.conv_w) && SameBits(a.conv_b, b.conv_b) &&
           SameBits(a.gamma, b.gamma) && SameBits(a.beta, b.beta) && SameBits(a.running_mean, b.running_mean) &&
           SameBits(a.running_var, b.running_var);
}

std::vector<float> FillPadding(std::vector<float> values, const std::vector<int32_t>& lengths, size_t steps,
                               size_t channels, float value) {
    const size_t batch = lengths.size();
    for (size_t t = 0; t < steps; ++t)
        for (size_t ch = 0; ch < channels; ++ch)
            for (size_t b = 0; b < batch; ++b)
                if (t >= static_cast<size_t>(lengths[b])) values[(t * channels + ch) * batch + b] = value;
    return values;
}

void CheckSectionCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
    const Tensor x = ReadTensor(c.at("input"));
    const Tensor upstream = ReadTensor(c.at("grad_output"));
    const size_t steps = x.Shape()[0], channels = x.Shape()[1], batch = x.Shape()[2];
    Section section = MakeSection(c, static_cast<int>(channels));
    const Run run = RunSection(section, x, upstream, lengths);
    CheckAgainstTorch(run.y_tensor, c.at("output"), name + ": the section's output");
    CheckAgainstTorch(run.dx_tensor, c.at("grad_input"), name + ": the section's input gradient");
    const auto conv_gradients = section.conv->GetGradients();
    const auto bn_gradients = section.bn->GetGradients();
    const json& expected = c.at("parameter_gradients");
    CheckAgainstTorch(conv_gradients.at("weights"), expected.at("conv.weights"), name + ": dL/dconv.weights");
    CheckAgainstTorch(conv_gradients.at("bias"), expected.at("conv.bias"), name + ": dL/dconv.bias");
    CheckAgainstTorch(bn_gradients.at("gamma"), expected.at("bn.gamma"), name + ": dL/dbn.gamma");
    CheckAgainstTorch(bn_gradients.at("beta"), expected.at("bn.beta"), name + ": dL/dbn.beta");
    const auto state = section.bn->GetParameters();
    CheckAgainstTorch(state.at("running_mean"), c.at("running_mean"), name + ": the running mean");
    CheckAgainstTorch(state.at("running_var"), c.at("running_var"), name + ": the running variance");

    Section turned_section = MakeSection(c, static_cast<int>(channels), SequenceTimeAxis::BatchFirst);
    Check(SameRun(run, RunSection(turned_section, x, upstream, lengths)),
          name + ", batch first: the time-first bits (output, gradients, running statistics)");

    // Whatever the padding holds: the same bits (a fresh section each time,
    // so the running statistics start alike), and a gradient of 0 there.
    const auto values = Host(x);
    const auto filled = [&](float value) {
        auto padded = FillPadding(values, lengths, steps, channels, value);
        return Tensor({steps, channels, batch}, padded.data());
    };
    Section zero_section = MakeSection(c, static_cast<int>(channels));
    const Run zero = RunSection(zero_section, filled(0.0f), upstream, lengths);
    for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), 1e30f, -1e30f, 1000.0f}) {
        Section other_section = MakeSection(c, static_cast<int>(channels));
        const Run other = RunSection(other_section, filled(value), upstream, lengths);
        Check(SameRun(zero, other), name + ": padding holding " + std::to_string(value) +
                                        " gives the bits padding 0 gives (output, gradients, running statistics)");
        Section turned = MakeSection(c, static_cast<int>(channels), SequenceTimeAxis::BatchFirst);
        Check(SameRun(zero, RunSection(turned, filled(value), upstream, lengths)),
              name + ", batch first: padding holding " + std::to_string(value) + " gives the bits padding 0 gives");
    }
    bool zero_at_pads = true;
    for (size_t t = 0; t < steps; ++t)
        for (size_t ch = 0; ch < channels; ++ch)
            for (size_t b = 0; b < batch; ++b)
                if (t >= static_cast<size_t>(lengths[b]))
                    zero_at_pads = zero_at_pads && zero.dx[(t * channels + ch) * batch + b] == 0.0f;
    Check(zero_at_pads, name + ": the padded steps get a gradient of exactly 0");
}

struct Pass {
    std::vector<float> y, dx, gamma, beta, running_mean, running_var;
};

Pass RunLayer(cyxwiz::SequenceBatchNormModule& module, const Tensor& x, const Tensor& upstream,
              std::shared_ptr<const cyxwiz::SequenceLengths> lengths) {
    if (lengths) module.SetSequenceLengths(std::move(lengths));
    Pass pass;
    pass.y = Host(module.Forward(x));
    pass.dx = Host(module.Backward(upstream));
    const auto gradients = module.GetGradients();
    pass.gamma = Host(gradients.at("gamma"));
    pass.beta = Host(gradients.at("beta"));
    const auto state = module.GetParameters();
    pass.running_mean = Host(state.at("running_mean"));
    pass.running_var = Host(state.at("running_var"));
    return pass;
}

bool SamePass(const Pass& a, const Pass& b) {
    return SameBits(a.y, b.y) && SameBits(a.dx, b.dx) && SameBits(a.gamma, b.gamma) && SameBits(a.beta, b.beta) &&
           SameBits(a.running_mean, b.running_mean) && SameBits(a.running_var, b.running_var);
}

Tensor Counting(size_t steps, size_t channels, size_t batch, float scale) {
    std::vector<float> values(steps * channels * batch);
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(static_cast<float>(i) * 0.7f + 0.3f) * scale;
    return Tensor({steps, channels, batch}, values.data());
}

void CheckEngineRules(const json& masked_case) {
    // Lengths that are all L give the bits of no lengths (training and eval).
    {
        const Tensor x = ReadTensor(masked_case.at("batches").at(0).at("input"));
        const Tensor upstream = ReadTensor(masked_case.at("batches").at(0).at("grad_output"));
        const size_t steps = x.Shape()[0], batch = x.Shape()[2];
        const std::vector<int32_t> full(batch, static_cast<int32_t>(steps));
        for (const bool training : {true, false}) {
            auto with = MakeBatchNorm(masked_case);
            auto without = MakeBatchNorm(masked_case);
            with->SetTraining(training);
            without->SetTraining(training);
            Check(SamePass(RunLayer(*with, x, upstream, Lengths(full, steps)), RunLayer(*without, x, upstream, nullptr)),
                  std::string("lengths that are all L give the bits of no lengths (") +
                      (training ? "training" : "evaluation") + ")");
        }
    }
    // In evaluation each row alone (no lengths, its own steps) gives its bits
    // in the padded batch.
    {
        const auto lengths = masked_case.at("lengths").get<std::vector<int32_t>>();
        const Tensor x = ReadTensor(masked_case.at("batches").at(0).at("input"));
        const size_t steps = x.Shape()[0], channels = x.Shape()[1], batch = x.Shape()[2];
        auto module = MakeBatchNorm(masked_case);
        module->SetTraining(false);
        module->SetSequenceLengths(Lengths(lengths, steps));
        const auto y = Host(module->Forward(x));
        const auto xs = Host(x);
        bool alone = true;
        for (size_t b = 0; b < batch; ++b) {
            const size_t own = static_cast<size_t>(lengths[b]);
            if (own == 0) continue;
            std::vector<float> row(own * channels);
            for (size_t t = 0; t < own; ++t)
                for (size_t ch = 0; ch < channels; ++ch) row[t * channels + ch] = xs[(t * channels + ch) * batch + b];
            const auto row_y = Host(module->Forward(Tensor({own, channels, 1}, row.data())));
            for (size_t t = 0; t < own; ++t)
                for (size_t ch = 0; ch < channels; ++ch)
                    alone = alone && std::memcmp(&row_y[t * channels + ch], &y[(t * channels + ch) * batch + b],
                                                 sizeof(float)) == 0;
        }
        Check(alone, "in evaluation each row alone gives its bits in the padded batch");
    }
    // One real step in all (R = 1): torch raises; here the variance is 0, the
    // output beta, the input gradient 0, the running variance (1 - m) * 1 + m * 0.
    {
        cyxwiz::SequenceBatchNormModule module(2, 1e-5f, 0.1f);
        const float gamma[2] = {1.5f, 0.75f}, beta[2] = {0.25f, -0.5f};
        module.SetParameters({{"gamma", Tensor({2}, gamma)}, {"beta", Tensor({2}, beta)}});
        const Tensor x = Counting(3, 2, 2, 2.0f);
        const Tensor upstream = Counting(3, 2, 2, 1.0f);
        const Pass pass = RunLayer(module, x, upstream, Lengths({1, 0}, 3));
        const auto xs = Host(x);
        const auto up = Host(upstream);
        bool rule = true;
        for (size_t t = 0; t < 3; ++t)
            for (size_t ch = 0; ch < 2; ++ch)
                for (size_t b = 0; b < 2; ++b) {
                    const size_t i = (t * 2 + ch) * 2 + b;
                    const bool real = t == 0 && b == 0;
                    rule = rule && pass.y[i] == (real ? beta[ch] : 0.0f) && pass.dx[i] == 0.0f;
                }
        for (size_t ch = 0; ch < 2; ++ch) {
            rule = rule && pass.gamma[ch] == 0.0f && pass.beta[ch] == up[(0 * 2 + ch) * 2 + 0];
            rule = rule && std::abs(pass.running_mean[ch] - 0.1f * xs[(0 * 2 + ch) * 2 + 0]) <= 1e-6f;
            rule = rule && std::abs(pass.running_var[ch] - 0.9f) <= 1e-7f;
        }
        Check(rule, "one real step in all: output beta, input gradient 0, dL/dgamma 0, dL/dbeta the step's "
                    "gradient, running variance 0.9 (the factor 1)");
    }
    // No real step (R = 0): output 0, no gradient, the running statistics kept.
    {
        cyxwiz::SequenceBatchNormModule module(2);
        const Tensor x = Counting(3, 2, 2, 2.0f);
        const Pass pass = RunLayer(module, x, Counting(3, 2, 2, 1.0f), Lengths({0, 0}, 3));
        bool rule = std::all_of(pass.y.begin(), pass.y.end(), [](float v) { return v == 0.0f; }) &&
                    std::all_of(pass.dx.begin(), pass.dx.end(), [](float v) { return v == 0.0f; });
        for (size_t ch = 0; ch < 2; ++ch)
            rule = rule && pass.gamma[ch] == 0.0f && pass.beta[ch] == 0.0f && pass.running_mean[ch] == 0.0f &&
                   pass.running_var[ch] == 1.0f;
        Check(rule, "no real step: output 0, no gradient, the running statistics kept");
    }
    // Lengths serve one forward: the next reads every step.
    {
        cyxwiz::SequenceBatchNormModule module(2);
        module.SetTraining(false);
        const Tensor x = Counting(4, 2, 2, 1.0f);
        module.SetSequenceLengths(Lengths({4, 1}, 4));
        module.Forward(x);
        const auto next = Host(module.Forward(x));
        cyxwiz::SequenceBatchNormModule fresh(2);
        fresh.SetTraining(false);
        Check(SameBits(next, Host(fresh.Forward(x))), "lengths serve one forward only");
    }
    // A frozen module that keeps its statistics runs as in evaluation while
    // the model trains: the running statistics stay.
    {
        cyxwiz::SequenceBatchNormModule module(2);
        module.SetTrainable(false);
        module.SetKeepStatisticsWhenFrozen(true);
        module.SetTraining(true);
        const Tensor x = Counting(4, 2, 2, 3.0f);
        module.SetSequenceLengths(Lengths({4, 2}, 4));
        const auto y = Host(module.Forward(x));
        cyxwiz::SequenceBatchNormModule eval(2);
        eval.SetTraining(false);
        eval.SetSequenceLengths(Lengths({4, 2}, 4));
        const auto state = module.GetParameters();
        Check(!module.IsTraining() && SameBits(y, Host(eval.Forward(x))) &&
                  Host(state.at("running_mean")) == std::vector<float>{0.0f, 0.0f} &&
                  Host(state.at("running_var")) == std::vector<float>{1.0f, 1.0f},
              "a frozen module that keeps its statistics runs as in evaluation");
    }
    // The keys are BatchNormModule's, so the saved state and the optimizer see
    // the same names.
    {
        cyxwiz::SequenceBatchNormModule sequence(3);
        cyxwiz::BatchNormModule plain(3);
        std::set<std::string> a, b, ga, gb;
        for (const auto& [key, value] : sequence.GetParameters()) a.insert(key);
        for (const auto& [key, value] : plain.GetParameters()) b.insert(key);
        for (const auto& [key, value] : sequence.GetGradients()) ga.insert(key);
        for (const auto& [key, value] : plain.GetGradients()) gb.insert(key);
        Check(a == b && ga == gb, "the parameter and gradient keys are BatchNormModule's");
        Check(sequence.GetStateNames() == std::vector<std::string>{"running_mean", "running_var"},
              "the running statistics are named as state");
    }
    // Refusals.
    {
        cyxwiz::SequenceBatchNormModule module(3);
        bool refused = false;
        try {
            module.Backward(Counting(4, 3, 2, 1.0f));
        } catch (const std::logic_error&) {
            refused = true;
        }
        Check(refused, "a Backward with no Forward is refused");
        refused = false;
        try {
            module.Forward(Counting(4, 2, 2, 1.0f));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "an input whose channels are not the layer's is refused");
        refused = false;
        try {
            module.SetSequenceLengths(Lengths({4, 4, 4}, 4));
            module.Forward(Counting(4, 3, 2, 1.0f));
        } catch (const std::exception&) {
            refused = true;
        }
        Check(refused, "lengths for another batch are refused");
        refused = false;
        try {
            cyxwiz::SequenceBatchNormModule bad(3, 0.0f);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "an eps of 0 is refused");
    }
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "sequence_batchnorm_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_SEQUENCE_BATCHNORM_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_sequence_batchnorm")) return 1;
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (!in) return 1;
    const json fixture = json::parse(in);
    size_t cases = 0;
    const json* masked = nullptr;
    for (const auto& c : fixture.at("cases")) {
        try {
            CheckCase(c);
        } catch (const std::exception& error) {
            Check(false, c.at("name").get<std::string>() + ": " + error.what());
        }
        if (c.at("name").get<std::string>() == "masked_lengths") masked = &c;
        ++cases;
    }
    Check(cases == 5, "the fixture's cases were read (" + std::to_string(cases) + ")");
    size_t sections = 0;
    for (const auto& c : fixture.at("sections")) {
        try {
            CheckSectionCase(c);
        } catch (const std::exception& error) {
            Check(false, c.at("name").get<std::string>() + ": " + error.what());
        }
        ++sections;
    }
    Check(sections == 1, "the fixture's section case was read");
    Check(masked != nullptr, "the fixture has the masked_lengths case");
    if (masked) {
        try {
            CheckEngineRules(*masked);
        } catch (const std::exception& error) {
            Check(false, std::string("engine checks: ") + error.what());
        }
    }
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_torch_worst);
    std::cout << "worst difference from PyTorch (Batch Norm in a Conv1D section): " << worst << std::endl;
    if (g_failures) {
        std::cout << g_failures << " check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "all checks passed" << std::endl;
    return 0;
}
