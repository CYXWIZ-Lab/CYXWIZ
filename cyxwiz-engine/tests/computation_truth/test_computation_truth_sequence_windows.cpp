// The Conv1D section's windows reading each row's length (TOFIX251 251.10b):
// the backend's Conv1DModule (dilation, groups), MaxPool1DModule,
// AvgPool1DModule and the section's closing SequencePoolModule (time-first)
// on a time-first [L, C, N] batch padded at the end.
//
// Against PyTorch (fixtures/sequence_window_pytorch.json,
// reference/generate_sequence_window_fixtures.py, float64):
// - F.conv1d with dilation 2 and 3, groups 2, depthwise (groups = channels)
//   and a depthwise multiplier 2, strides 1 to 3: the output, dL/dx, dL/dW
//   and dL/db;
// - F.max_pool1d / F.avg_pool1d (ceil_mode off, count_include_pad on), with
//   overlapping windows, a tie case (the first step of the window takes the
//   gradient) and a NaN case (the last NaN of the window takes it, torch's
//   CPU rule);
// - padded batches (the padding holding 1000): each row as torch computes it
//   alone, the outputs after its own floor((l + 2p - d(k - 1) - 1) / s) + 1
//   steps 0, no gradient to the padding, a row too short for the window all 0;
// - a whole section, Conv1D (dilation 2) -> ReLU -> Max Pool 1D -> Conv1D
//   (groups 2, stride 2) -> Avg Pool 1D -> the closing mean + std or max over
//   each row's own steps, against each row alone through torch (a row with no
//   step left pooling to 0), with the weights' gradients.
// - three sections that empty a row in their first Conv1D and then pad it (Max
//   / Avg Pool 1D 2 with padding 1, a Conv1D padded above "same"): the row
//   keeps no step, so it pools to 0, finite, with no gradient (torch's
//   formula alone would give it steps back: -inf, or the bias, at the close);
//
// Engine against itself: whatever the padding holds (0, NaN, +-Inf, +-1e30)
// the section gives the same bits and the padding a gradient of exactly 0;
// each row of the padded batch gives, through the section, what it gives
// alone without lengths; lengths that are all L give the bits of no lengths;
// the rows' lengths after the windows on the device are the host formula's;
// the closing max without lengths is af::max's, bit for bit, and the closing
// mean's difference from af::mean (the close before) is measured; lengths
// serve one forward; bad settings and a mismatched lengths batch are refused.
//
// Batch first ([N, L, C], SequenceTimeAxis::BatchFirst): every case and section
// above again on the turned data gives PyTorch's values and the time-first bits
// (output, input and parameter gradients), with and without lengths and
// whatever the padding holds. Every built-in lengths reader (recurrent and
// attention too) reads its lengths through its windows, for one forward.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <arrayfire.h>
#include <cyxwiz/layers/convolution.h>
#include <cyxwiz/layers/pooling.h>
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
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::SequencePoolStatistic;
using cyxwiz::SequenceTimeAxis;
using cyxwiz::SequenceWindow;
using cyxwiz::Tensor;

int g_failures = 0;
double g_torch_worst = 0.0;
double g_alone_worst = 0.0;
double g_close_mean_worst = 0.0;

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

std::vector<double> FixtureValues(const json& j) {
    auto values = j.at("values").get<std::vector<double>>();
    if (j.contains("nan_at"))
        for (const size_t at : j.at("nan_at").get<std::vector<size_t>>()) values.at(at) = std::nan("");
    return values;
}

Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto wide = FixtureValues(j);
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

// Within 1e-5 + 1e-5 |torch|, and NaN exactly where torch has NaN.
void CheckAgainstTorch(const Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = FixtureValues(expected);
    bool same = actual.Shape() == shape && actual.NumElements() == values.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        if (std::isnan(values[i]) || std::isnan(got[i])) {
            same = std::isnan(values[i]) && std::isnan(got[i]);
            continue;
        }
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        g_torch_worst = (std::max)(g_torch_worst, diff);
        same = diff <= 1e-5 + 1e-5 * std::abs(values[i]);
    }
    Check(same, what + " is PyTorch's");
}

std::unique_ptr<cyxwiz::Module> MakeWindow(const std::string& layer, const json& g, int channels_in,
                                           SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst) {
    const int k = g.at("kernel_size").get<int>(), s = g.at("stride").get<int>(), p = g.at("padding").get<int>();
    if (layer == "Conv1D")
        return std::make_unique<cyxwiz::Conv1DModule>(channels_in, g.at("filters").get<int>(), k, s, p,
                                                      g.at("dilation").get<int>(), g.at("use_bias").get<bool>(),
                                                      g.at("groups").get<int>(), axis);
    if (layer == "MaxPool1D") return std::make_unique<cyxwiz::MaxPool1DModule>(k, s, p, axis);
    return std::make_unique<cyxwiz::AvgPool1DModule>(k, s, p, axis);
}

SequenceWindow WindowOf(const json& g) {
    return {g.at("kernel_size").get<size_t>(), g.at("stride").get<size_t>(), g.at("padding").get<size_t>(),
            g.value("dilation", size_t{1})};
}

void GiveLengths(cyxwiz::Module& module, std::shared_ptr<const cyxwiz::SequenceLengths> lengths,
                 std::vector<SequenceWindow> windows) {
    if (auto* reader = dynamic_cast<cyxwiz::WindowedSequenceLengthReader*>(&module)) {
        reader->SetLengthWindows(std::move(windows));
        reader->SetSequenceLengths(std::move(lengths));
    }
}

bool SameGradients(cyxwiz::Module& a, cyxwiz::Module& b) {
    const auto of_a = a.GetGradients(), of_b = b.GetGradients();
    bool same = of_a.size() == of_b.size();
    for (const auto& [key, value] : of_a) {
        const auto found = of_b.find(key);
        same = same && found != of_b.end() && SameBits(Host(value), Host(found->second));
    }
    return same;
}

// One Conv1D / pool case of the fixture through its module.
void CheckWindowCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const std::string layer = c.at("layer").get<std::string>();
    const Tensor x = ReadTensor(c.at("input"));
    auto module = MakeWindow(layer, c.at("geometry"), static_cast<int>(x.Shape()[1]));
    std::map<std::string, Tensor> parameters;
    if (c.contains("parameters"))
        for (const auto& [key, value] : c.at("parameters").items()) parameters[key] = ReadTensor(value);
    if (!parameters.empty()) module->SetParameters(parameters);
    if (c.contains("lengths"))
        GiveLengths(*module, Lengths(c.at("lengths").get<std::vector<int32_t>>(), x.Shape()[0]), {});
    const Tensor y = module->Forward(x);
    CheckAgainstTorch(y, c.at("output"), name + ": the output");
    const Tensor dx = module->Backward(ReadTensor(c.at("grad_output")));
    CheckAgainstTorch(dx, c.at("grad_input"), name + ": the input gradient");
    if (c.contains("parameter_gradients")) {
        const auto gradients = module->GetGradients();
        for (const auto& [key, expected] : c.at("parameter_gradients").items()) {
            const auto it = gradients.find(key);
            Check(it != gradients.end(), name + ": a gradient for " + key);
            if (it != gradients.end()) CheckAgainstTorch(it->second, expected, name + ": dL/d" + key);
        }
    }

    auto turned = MakeWindow(layer, c.at("geometry"), static_cast<int>(x.Shape()[1]), SequenceTimeAxis::BatchFirst);
    if (!parameters.empty()) turned->SetParameters(parameters);
    if (c.contains("lengths"))
        GiveLengths(*turned, Lengths(c.at("lengths").get<std::vector<int32_t>>(), x.Shape()[0]), {});
    const Tensor turned_y = TurnToTimeFirst(turned->Forward(TurnToBatchFirst(x)));
    const Tensor turned_dx = TurnToTimeFirst(turned->Backward(TurnToBatchFirst(ReadTensor(c.at("grad_output")))));
    CheckAgainstTorch(turned_y, c.at("output"), name + ", batch first: the output");
    CheckAgainstTorch(turned_dx, c.at("grad_input"), name + ", batch first: the input gradient");
    Check(SameBits(Host(turned_y), Host(y)), name + ", batch first: the time-first output's bits");
    Check(SameBits(Host(turned_dx), Host(dx)), name + ", batch first: the time-first input gradient's bits");
    Check(SameGradients(*turned, *module), name + ", batch first: the time-first parameter gradients' bits");
}

// The fixture's section: its modules, the windows before each, and the
// closing pool. Conv1D parameters by "conv1." / "conv2." prefix.
struct Section {
    SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst;
    std::vector<std::unique_ptr<cyxwiz::Module>> modules;
    std::vector<std::vector<SequenceWindow>> windows;
    std::vector<int> conv_at;  // module index -> conv number (-1: none)
};

Section MakeSection(const json& layers, SequencePoolStatistic statistic, int channels_in,
                    SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst) {
    Section section;
    section.axis = axis;
    std::vector<SequenceWindow> before;
    int channels = channels_in, convs = 0;
    for (const auto& layer : layers) {
        const std::string type = layer.at("layer").get<std::string>();
        const json& g = layer.at("geometry");
        section.windows.push_back(before);
        section.conv_at.push_back(type == "Conv1D" ? convs++ : -1);
        if (type == "ReLU") {
            section.modules.push_back(std::make_unique<cyxwiz::ReLUModule>());
            continue;
        }
        section.modules.push_back(MakeWindow(type, g, channels, axis));
        if (type == "Conv1D") channels = g.at("filters").get<int>();
        before.push_back(WindowOf(g));
    }
    section.windows.push_back(before);
    section.conv_at.push_back(-1);
    section.modules.push_back(std::make_unique<cyxwiz::SequencePoolModule>(statistic, axis));
    return section;
}

void SetSectionParameters(Section& section, const json& parameters) {
    for (size_t i = 0; i < section.modules.size(); ++i) {
        if (section.conv_at[i] < 0) continue;
        const std::string prefix = "conv" + std::to_string(section.conv_at[i] + 1) + ".";
        section.modules[i]->SetParameters(
            {{"weights", ReadTensor(parameters.at(prefix + "weights"))}, {"bias", ReadTensor(parameters.at(prefix + "bias"))}});
    }
}

struct Run {
    std::vector<float> y, dx;
    std::vector<std::vector<float>> parameter_gradients;  // conv1 weights, bias, conv2 weights, bias
    Tensor y_tensor, dx_tensor;
};

// x and the input gradient time first, whatever the section's axis.
Run RunSection(Section& section, const Tensor& x, const Tensor& upstream,
               const std::vector<int32_t>* lengths) {
    const bool batch_first = section.axis == SequenceTimeAxis::BatchFirst;
    Tensor h = batch_first ? TurnToBatchFirst(x) : x;
    for (size_t i = 0; i < section.modules.size(); ++i) {
        if (lengths) GiveLengths(*section.modules[i], Lengths(*lengths, x.Shape()[0]), section.windows[i]);
        h = section.modules[i]->Forward(h);
    }
    Run run;
    run.y_tensor = h;
    run.y = Host(h);
    Tensor grad = upstream;
    for (size_t i = section.modules.size(); i-- > 0;) grad = section.modules[i]->Backward(grad);
    run.dx_tensor = batch_first ? TurnToTimeFirst(grad) : grad;
    run.dx = Host(run.dx_tensor);
    for (size_t i = 0; i < section.modules.size(); ++i) {
        if (section.conv_at[i] < 0) continue;
        auto gradients = section.modules[i]->GetGradients();
        run.parameter_gradients.push_back(Host(gradients.at("weights")));
        run.parameter_gradients.push_back(Host(gradients.at("bias")));
    }
    return run;
}

bool SameRun(const Run& a, const Run& b) {
    bool same = SameBits(a.y, b.y) && SameBits(a.dx, b.dx) &&
                a.parameter_gradients.size() == b.parameter_gradients.size();
    for (size_t p = 0; same && p < a.parameter_gradients.size(); ++p)
        same = SameBits(a.parameter_gradients[p], b.parameter_gradients[p]);
    return same;
}

SequencePoolStatistic StatisticOf(const std::string& word) {
    return word == "max" ? SequencePoolStatistic::Max : SequencePoolStatistic::MeanStd;
}

// Each section case: against torch's rows alone, then the Engine against
// itself (the padding's value, each row alone, full lengths).
void CheckSectionCase(const json& layers, const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const auto statistic = StatisticOf(c.at("statistic").get<std::string>());
    const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
    const Tensor x = ReadTensor(c.at("input"));
    const Tensor upstream = ReadTensor(c.at("grad_output"));
    const size_t steps = x.Shape()[0], channels = x.Shape()[1], batch = x.Shape()[2];
    Section section = MakeSection(layers, statistic, static_cast<int>(channels));
    SetSectionParameters(section, c.at("parameters"));
    const Run run = RunSection(section, x, upstream, &lengths);
    CheckAgainstTorch(run.y_tensor, c.at("output"), name + ": the section's output");
    CheckAgainstTorch(run.dx_tensor, c.at("grad_input"), name + ": the section's input gradient");
    for (size_t i = 0; i < section.modules.size(); ++i) {
        if (section.conv_at[i] < 0) continue;
        const std::string prefix = "conv" + std::to_string(section.conv_at[i] + 1) + ".";
        const auto gradients = section.modules[i]->GetGradients();
        CheckAgainstTorch(gradients.at("weights"), c.at("parameter_gradients").at(prefix + "weights"),
                          name + ": dL/d" + prefix + "weights");
        CheckAgainstTorch(gradients.at("bias"), c.at("parameter_gradients").at(prefix + "bias"),
                          name + ": dL/d" + prefix + "bias");
    }

    // Whatever the padding holds: the same bits, and a gradient of 0 there.
    auto values = Host(x);
    const auto filled = [&](float value) {
        auto padded = values;
        for (size_t t = 0; t < steps; ++t)
            for (size_t ch = 0; ch < channels; ++ch)
                for (size_t b = 0; b < batch; ++b)
                    if (t >= static_cast<size_t>(lengths[b])) padded[(t * channels + ch) * batch + b] = value;
        return Tensor({steps, channels, batch}, padded.data());
    };
    const Run zero = RunSection(section, filled(0.0f), upstream, &lengths);
    Section turned = MakeSection(layers, statistic, static_cast<int>(channels), SequenceTimeAxis::BatchFirst);
    SetSectionParameters(turned, c.at("parameters"));
    Check(SameRun(run, RunSection(turned, x, upstream, &lengths)),
          name + ", batch first: the time-first bits (output, input and weight gradients)");
    for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), 1e30f, -1e30f, 1000.0f}) {
        const Run other = RunSection(section, filled(value), upstream, &lengths);
        Check(SameRun(zero, other), name + ": padding holding " + std::to_string(value) +
                                        " gives the bits padding 0 gives (output, input and weight gradients)");
        Check(SameRun(zero, RunSection(turned, filled(value), upstream, &lengths)),
              name + ", batch first: padding holding " + std::to_string(value) + " gives the bits padding 0 gives");
    }
    bool zero_at_pads = true;
    for (size_t t = 0; t < steps; ++t)
        for (size_t ch = 0; ch < channels; ++ch)
            for (size_t b = 0; b < batch; ++b)
                if (t >= static_cast<size_t>(lengths[b]))
                    zero_at_pads = zero_at_pads && zero.dx[(t * channels + ch) * batch + b] == 0.0f;
    Check(zero_at_pads, name + ": the padded steps get a gradient of exactly 0");

    // Each row alone, without lengths, gives what it gives in the padded batch.
    const size_t width = run.y.size() / batch;
    const auto up = Host(upstream);
    std::vector<std::vector<float>> summed(run.parameter_gradients.size());
    for (size_t p = 0; p < summed.size(); ++p) summed[p].assign(run.parameter_gradients[p].size(), 0.0f);
    for (size_t b = 0; b < batch; ++b) {
        const size_t own = static_cast<size_t>(lengths[b]);
        std::vector<SequenceWindow> all = section.windows.back();
        size_t after = own;
        for (const auto& window : all) after = after ? cyxwiz::SequenceLengthAfterWindow(after, window) : 0;
        if (after == 0) {
            // No step left: the row pools to 0 (std: sqrt(epsilon)) with no gradient.
            bool empty = true;
            for (size_t i = 0; i < width; ++i) {
                const float expected = statistic == SequencePoolStatistic::MeanStd && i >= width / 2
                                           ? std::sqrt(1e-5f) : 0.0f;
                empty = empty && std::abs(run.y[b * width + i] - expected) <= 1e-7f;
            }
            for (size_t t = 0; t < steps; ++t)
                for (size_t ch = 0; ch < channels; ++ch) empty = empty && run.dx[(t * channels + ch) * batch + b] == 0.0f;
            Check(empty, name + ": row " + std::to_string(b) + " has no step after the windows: it pools to 0, "
                                                                  "no gradient");
            continue;
        }
        std::vector<float> row(own * channels);
        for (size_t t = 0; t < own; ++t)
            for (size_t ch = 0; ch < channels; ++ch) row[t * channels + ch] = values[(t * channels + ch) * batch + b];
        const std::vector<float> row_up(up.begin() + b * width, up.begin() + (b + 1) * width);
        Section alone_section = MakeSection(layers, statistic, static_cast<int>(channels));
        SetSectionParameters(alone_section, c.at("parameters"));
        const Run alone = RunSection(alone_section, Tensor({own, channels, 1}, row.data()),
                                     Tensor({1, width}, row_up.data()), nullptr);
        bool same = true;
        for (size_t i = 0; i < width; ++i) {
            const double diff = std::abs(static_cast<double>(run.y[b * width + i]) - alone.y[i]);
            g_alone_worst = (std::max)(g_alone_worst, diff);
            same = same && diff <= 1e-5 + 1e-5 * std::abs(alone.y[i]);
        }
        for (size_t t = 0; t < own; ++t)
            for (size_t ch = 0; ch < channels; ++ch) {
                const double diff = std::abs(static_cast<double>(run.dx[(t * channels + ch) * batch + b]) -
                                             alone.dx[t * channels + ch]);
                g_alone_worst = (std::max)(g_alone_worst, diff);
                same = same && diff <= 1e-5 + 1e-5 * std::abs(alone.dx[t * channels + ch]);
            }
        Check(same, name + ": row " + std::to_string(b) + " (" + std::to_string(own) +
                        " steps) gives through the section what it gives alone, and its gradient");
        for (size_t p = 0; p < summed.size(); ++p)
            for (size_t i = 0; i < summed[p].size(); ++i) summed[p][i] += alone.parameter_gradients[p][i];
    }
    bool weights_add_up = true;
    for (size_t p = 0; p < summed.size(); ++p)
        for (size_t i = 0; i < summed[p].size(); ++i) {
            const double diff = std::abs(static_cast<double>(run.parameter_gradients[p][i]) - summed[p][i]);
            g_alone_worst = (std::max)(g_alone_worst, diff);
            weights_add_up = weights_add_up && diff <= 1e-4 + 1e-4 * std::abs(summed[p][i]);
        }
    Check(weights_add_up, name + ": the weight gradients are the rows' alone, added");
}

std::vector<float> Values(size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    std::vector<float> values(count);
    for (float& v : values) v = uniform(engine);
    return values;
}

// Lengths that are all L give the bits of no lengths, for each window kind
// and the section.
void CheckFullLengthsAreNoLengths(const json& layers) {
    const size_t steps = 17, channels = 4, batch = 3;
    const auto x_values = Values(steps * channels * batch, 61);
    const Tensor x({steps, channels, batch}, x_values.data());
    const std::vector<int32_t> full(batch, static_cast<int32_t>(steps));
    const json geometries[] = {
        {{"layer", "Conv1D"}, {"geometry", {{"filters", 6}, {"kernel_size", 3}, {"stride", 2}, {"padding", 1},
                                             {"dilation", 2}, {"groups", 2}, {"use_bias", true}}}},
        {{"layer", "Conv1D"}, {"geometry", {{"filters", 4}, {"kernel_size", 3}, {"stride", 1}, {"padding", 1},
                                             {"dilation", 1}, {"groups", 1}, {"use_bias", true}}}},
        {{"layer", "MaxPool1D"}, {"geometry", {{"kernel_size", 3}, {"stride", 2}, {"padding", 1}}}},
        {{"layer", "AvgPool1D"}, {"geometry", {{"kernel_size", 3}, {"stride", 2}, {"padding", 1}}}},
    };
    for (const auto& entry : geometries) {
        const std::string layer = entry.at("layer").get<std::string>();
        auto with = MakeWindow(layer, entry.at("geometry"), static_cast<int>(channels));
        auto without = MakeWindow(layer, entry.at("geometry"), static_cast<int>(channels));
        if (layer == "Conv1D") without->SetParameters(with->GetParameters());
        GiveLengths(*with, Lengths(full, steps), {});
        const auto y_with = Host(with->Forward(x));
        const auto y_without = Host(without->Forward(x));
        const auto up = Values(y_with.size(), 62);
        const Tensor upstream(with->Forward(x).Shape(), up.data());
        GiveLengths(*with, Lengths(full, steps), {});
        (void)with->Forward(x);
        const auto dx_with = Host(with->Backward(upstream));
        const auto dx_without = Host(without->Backward(upstream));
        bool same = SameBits(y_with, y_without) && SameBits(dx_with, dx_without);
        if (layer == "Conv1D") {
            const auto a = with->GetGradients(), b = without->GetGradients();
            same = same && SameBits(Host(a.at("weights")), Host(b.at("weights"))) &&
                   SameBits(Host(a.at("bias")), Host(b.at("bias")));
        }
        Check(same, layer + " " + entry.at("geometry").dump() + ": lengths that are all L give the bits of no lengths");
    }
    for (const auto statistic : {SequencePoolStatistic::Mean, SequencePoolStatistic::Max, SequencePoolStatistic::MeanStd}) {
        Section a = MakeSection(layers, statistic, static_cast<int>(channels));
        Section b = MakeSection(layers, statistic, static_cast<int>(channels));
        for (size_t i = 0; i < a.modules.size(); ++i)
            if (a.conv_at[i] >= 0) b.modules[i]->SetParameters(a.modules[i]->GetParameters());
        const size_t width = statistic == SequencePoolStatistic::MeanStd ? 8 : 4;
        const auto up = Values(batch * width, 63);
        const Tensor upstream({batch, width}, up.data());
        const Run with = RunSection(a, x, upstream, &full);
        const Run without = RunSection(b, x, upstream, nullptr);
        const std::string closing = std::string("the section closing with ") +
                                    (statistic == SequencePoolStatistic::Max    ? "max"
                                     : statistic == SequencePoolStatistic::Mean ? "mean"
                                                                                : "mean and std");
        Check(SameRun(with, without), closing + ": lengths that are all L give the bits of no lengths");
        Section turned = MakeSection(layers, statistic, static_cast<int>(channels), SequenceTimeAxis::BatchFirst);
        for (size_t i = 0; i < a.modules.size(); ++i)
            if (a.conv_at[i] >= 0) turned.modules[i]->SetParameters(a.modules[i]->GetParameters());
        Check(SameRun(without, RunSection(turned, x, upstream, nullptr)),
              closing + ", batch first, without lengths: the time-first bits");
    }
}

// The rows' lengths after the windows: the device's are the host formula's,
// 0 when a window does not fit; a batch with no step left is refused.
void CheckLengthsAfterWindows() {
    // Only three integers are allocated. The padded length exceeds INT32_MAX
    // before the stride is applied. An empty row must stay empty.
    constexpr int32_t limit = (std::numeric_limits<int32_t>::max)();
    const auto wide = cyxwiz::SequenceLengthsAfterWindows(Lengths({limit, 3, 0}, limit), {{1, 2, 1, 1}});
    const auto* values = wide->Lengths().ReadData<int32_t>();
    Check(wide->MaxLength() == 1073741825 && values[0] == 1073741825 && values[1] == 3 && values[2] == 0,
          "wide padded lengths agree on the device and host");
    bool refused = false;
    try {
        (void)Lengths({1, 1}, limit)->ReverseIndex();
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "a reverse index must fit int32 before allocating its mask");
    const std::vector<std::vector<SequenceWindow>> chains = {
        {{3, 1, 1, 1}},
        {{3, 1, 2, 2}, {2, 2, 0, 1}, {3, 2, 1, 1}, {3, 1, 1, 1}},
        {{5, 3, 0, 2}},
        {{4, 1, 2, 1}, {7, 2, 3, 3}},
        {{1, 4, 0, 1}},
    };
    std::vector<int32_t> lengths;
    for (int32_t l = 0; l <= 40; ++l) lengths.push_back(l);
    bool all_same = true;
    for (const auto& chain : chains) {
        const auto after = cyxwiz::SequenceLengthsAfterWindows(Lengths(lengths, 40), chain);
        const int32_t* device = after->Lengths().ReadData<int32_t>();
        size_t max_expected = 40;
        for (const auto& window : chain) max_expected = cyxwiz::SequenceLengthAfterWindow(max_expected, window);
        all_same = all_same && after->MaxLength() == max_expected;
        for (size_t i = 0; i < lengths.size(); ++i) {
            size_t expected = static_cast<size_t>(lengths[i]);
            for (const auto& window : chain) expected = expected ? cyxwiz::SequenceLengthAfterWindow(expected, window) : 0;
            all_same = all_same && device[i] == static_cast<int32_t>(expected);
        }
    }
    Check(all_same, "the rows' lengths after the windows on the device are the host formula's");
    // The formula itself, against hand values: floor((L + 2p - d(k - 1) - 1) / s) + 1.
    Check(cyxwiz::SequenceLengthAfterWindow(12, {3, 1, 2, 2}) == 12 && cyxwiz::SequenceLengthAfterWindow(11, {3, 2, 1, 1}) == 6 &&
              cyxwiz::SequenceLengthAfterWindow(13, {5, 1, 4, 2}) == 13 && cyxwiz::SequenceLengthAfterWindow(20, {3, 3, 1, 3}) == 6 &&
              cyxwiz::SequenceLengthAfterWindow(4, {5, 1, 0, 2}) == 0 && cyxwiz::SequenceLengthAfterWindow(9, {4, 1, 2, 1}) == 10 &&
              cyxwiz::SequenceLengthAfterWindow(12, {4, 3, 2, 1}) == 5,
          "the length rule gives torch's output lengths");
    // A row with no step keeps none, though a later window's padding alone
    // would fit (2p >= span): by hand, rows of 12, 3 and 8 steps through a
    // Conv1D k5 and a Max Pool 1D 2 with padding 1 have 8 then 5, 0 then 0,
    // 4 then 3 steps (torch's formula alone gives the empty row 1 step).
    const auto emptied = cyxwiz::SequenceLengthsAfterWindows(Lengths({12, 3, 8}, 12), {{5, 1, 0, 1}, {2, 2, 1, 1}});
    const int32_t* kept = emptied->Lengths().ReadData<int32_t>();
    Check(cyxwiz::SequenceLengthAfterWindow(0, {2, 2, 1, 1}) == 0 && cyxwiz::SequenceLengthAfterWindow(0, {3, 1, 2, 1}) == 0 &&
              kept[0] == 5 && kept[1] == 0 && kept[2] == 3 && emptied->MaxLength() == 5,
          "a row with no step left gets none back from a later window's padding (host and device)");
    refused = false;
    try {
        (void)cyxwiz::SequenceLengthsAfterWindows(Lengths({4, 2}, 4), {{5, 1, 0, 2}});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "a batch with no step left after the windows is refused");
}

// The section's close without lengths: max is af::max's, bit for bit; the
// mean (sum / L now, af::mean before) is measured.
void CheckCloseWithoutLengths() {
    for (const size_t steps : {1u, 2u, 3u, 7u, 16u, 33u, 100u, 257u, 1000u}) {
        const size_t channels = 6, batch = 5;
        const auto values = Values(steps * channels * batch, 70 + static_cast<unsigned>(steps));
        const Tensor x({steps, channels, batch}, values.data());
        const af::array a = x.GetSemanticArray();
        cyxwiz::SequencePoolModule max(SequencePoolStatistic::Max, SequenceTimeAxis::TimeFirst);
        cyxwiz::SequencePoolModule mean(SequencePoolStatistic::Mean, SequenceTimeAxis::TimeFirst);
        const auto got_max = Host(max.Forward(x));
        const auto got_mean = Host(mean.Forward(x));
        // af::max / af::mean over the steps, [1, C, N] -> rows [N, C]
        const af::array old_max = af::moddims(af::max(a, 0), static_cast<dim_t>(channels), static_cast<dim_t>(batch)).T();
        const af::array old_mean = af::moddims(af::mean(a, 0), static_cast<dim_t>(channels), static_cast<dim_t>(batch)).T();
        const auto before_max = Host(Tensor::FromSemanticArray(old_max, {batch, channels}));
        const auto before_mean = Host(Tensor::FromSemanticArray(old_mean, {batch, channels}));
        Check(SameBits(got_max, before_max), "the closing max without lengths is af::max's, bit for bit (L = " +
                                                 std::to_string(steps) + ")");
        bool close = got_mean.size() == before_mean.size();
        for (size_t i = 0; close && i < got_mean.size(); ++i) {
            const double diff = std::abs(static_cast<double>(got_mean[i]) - before_mean[i]);
            g_close_mean_worst = (std::max)(g_close_mean_worst, diff);
            close = diff <= 1e-6 + 1e-6 * std::abs(before_mean[i]);
        }
        Check(close, "the closing mean without lengths is af::mean's to float rounding (L = " + std::to_string(steps) + ")");
    }
}

void CheckOneShotAndRefusals() {
    const size_t steps = 9, channels = 4, batch = 3;
    const auto values = Values(steps * channels * batch, 81);
    const Tensor x({steps, channels, batch}, values.data());
    const std::vector<int32_t> lengths = {9, 5, 2};
    cyxwiz::Conv1DModule conv(4, 4, 3, 1, 1, 1, true, 2);
    cyxwiz::Conv1DModule plain(4, 4, 3, 1, 1, 1, true, 2);
    plain.SetParameters(conv.GetParameters());
    conv.SetSequenceLengths(Lengths(lengths, steps));
    const auto masked = Host(conv.Forward(x));
    const auto next = Host(conv.Forward(x));
    const auto every = Host(plain.Forward(x));
    Check(!SameBits(masked, every) && SameBits(next, every), "Conv1D: lengths serve one forward only");

    const auto refuses = [](auto make) {
        try {
            make();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    Check(refuses([] { cyxwiz::Conv1DLayer layer(4, 6, 3, 1, 0, 1, true, 3); }),
          "Conv1D: groups that do not divide the input channels are refused");
    Check(refuses([] { cyxwiz::Conv1DLayer layer(6, 4, 3, 1, 0, 1, true, 3); }),
          "Conv1D: groups that do not divide the filters are refused");
    Check(refuses([] { cyxwiz::MaxPool1DLayer layer(3, 1, 2); }), "Max Pool 1D: padding over half the pool is refused");
    Check(refuses([] { cyxwiz::AvgPool1DLayer layer(2, 0, 0); }), "Avg Pool 1D: stride 0 is refused");
    Check(refuses([&] {
              cyxwiz::MaxPool1DModule pool(2, 2, 0);
              pool.SetSequenceLengths(Lengths({9, 9}, steps));  // two rows for a batch of three
              (void)pool.Forward(x);
          }),
          "lengths for another batch are refused");
    Check(refuses([&] {
              cyxwiz::AvgPool1DModule pool(12, 1, 0);
              (void)pool.Forward(x);
          }),
          "a pool larger than the sequence is refused");
}

// A Forward that fails leaves no earlier Forward for Backward to use.
void CheckBatchFirstRefusals() {
    const auto values = Values(3 * 9 * 4, 91);
    const Tensor x({3, 9, 4}, values.data());
    const Tensor rows({3, 36}, values.data());
    const json conv = {{"filters", 4}, {"kernel_size", 3}, {"stride", 1}, {"padding", 1},
                       {"dilation", 1}, {"groups", 1},     {"use_bias", true}};
    const json pool = {{"kernel_size", 3}, {"stride", 1}, {"padding", 1}};
    for (const std::string layer : {"Conv1D", "MaxPool1D", "AvgPool1D"}) {
        auto module = MakeWindow(layer, layer == "Conv1D" ? conv : pool, 4, SequenceTimeAxis::BatchFirst);
        const Tensor y = module->Forward(x);
        Check(y.Shape() == x.Shape(), layer + ", batch first: [N, L, C] in, [N, L, C] out");
        bool refused = false;
        try {
            (void)module->Forward(rows);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, layer + ", batch first: an input that is not [N, L, C] is refused");
        refused = false;
        try {
            (void)module->Backward(y);
        } catch (const std::logic_error&) {
            refused = true;
        }
        Check(refused, layer + ", batch first: a Backward after a failed Forward is refused");
        Check(module->GetName().find("batch first") != std::string::npos &&
                  MakeWindow(layer, layer == "Conv1D" ? conv : pool, 4)->GetName().find("batch") == std::string::npos,
              layer + ": only the batch-first module names its axis");
    }
}

// The built-in readers share one base: any of them reads the model's lengths
// through the windows before it, and lengths serve one forward, also one that
// throws.
void CheckReadersThroughWindows() {
    const size_t batch = 3, steps = 5, width = 4;  // 11 steps after the window: 5
    const std::vector<SequenceWindow> windows = {{3, 2, 0, 1}};
    const std::vector<int32_t> lengths = {11, 7, 3}, after = {5, 3, 1};
    const auto values = Values(batch * steps * width, 92);
    const Tensor x({batch, steps, width}, values.data());
    std::vector<std::unique_ptr<cyxwiz::Module>> with, plain;
    for (auto* modules : {&with, &plain}) {
        modules->push_back(std::make_unique<cyxwiz::LSTMModule>(width, 3));
        modules->push_back(std::make_unique<cyxwiz::GRUModule>(width, 3));
        modules->push_back(std::make_unique<cyxwiz::RNNModule>(width, 3));
        modules->push_back(std::make_unique<cyxwiz::TransformerEncoderModule>(width, 2, 8, 0.0f));
        modules->push_back(std::make_unique<cyxwiz::MultiHeadAttentionModule>(width, 2));
        modules->push_back(std::make_unique<cyxwiz::LinearAttentionModule>(width, 2));
        modules->push_back(std::make_unique<cyxwiz::SequencePoolModule>(SequencePoolStatistic::Max));
        modules->push_back(std::make_unique<cyxwiz::SequenceBatchNormModule>(static_cast<int>(width), 1e-5f, 0.1f,
                                                                             SequenceTimeAxis::BatchFirst));
    }
    for (size_t m = 0; m < with.size(); ++m) {
        cyxwiz::Module& module = *with[m];
        cyxwiz::Module& expected = *plain[m];
        const std::string name = module.GetName();
        expected.SetParameters(module.GetParameters());
        const auto whole = Host(expected.Forward(x));
        GiveLengths(expected, Lengths(after, steps), {});
        const Tensor own = expected.Forward(x);
        GiveLengths(module, Lengths(lengths, 11), windows);
        const Tensor y = module.Forward(x);
        Check(SameBits(Host(y), Host(own)) && !SameBits(Host(y), whole),
              name + ": reads the lengths through its windows");
        const auto up = Values(y.NumElements(), 93);
        const Tensor upstream(y.Shape(), up.data());
        Check(SameBits(Host(module.Backward(upstream)), Host(expected.Backward(upstream))) &&
                  SameGradients(module, expected),
              name + ": and gives the gradients of those lengths");
        Check(SameBits(Host(module.Forward(x)), whole), name + ": lengths serve one forward only");
        GiveLengths(module, Lengths({2, 2, 1}, 2), windows);  // the window does not fit any row
        bool refused = false;
        try {
            (void)module.Forward(x);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused && SameBits(Host(module.Forward(x)), whole),
              name + ": lengths a window empties are refused, and are spent");
    }
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "sequence_window_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_SEQUENCE_WINDOW_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_sequence_windows")) return 1;
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (!in) return 1;
    const json fixture = json::parse(in);
    size_t cases = 0;
    for (const auto& c : fixture.at("cases")) {
        try {
            CheckWindowCase(c);
        } catch (const std::exception& error) {
            Check(false, c.at("name").get<std::string>() + ": " + error.what());
        }
        ++cases;
    }
    Check(cases >= 22, "the fixture's window cases were read (" + std::to_string(cases) + ")");
    const json& layers = fixture.at("section").at("layers");
    size_t sections = 0;
    for (const auto& c : fixture.at("section").at("cases")) {
        try {
            CheckSectionCase(c.contains("layers") ? c.at("layers") : layers, c);
        } catch (const std::exception& error) {
            Check(false, c.at("name").get<std::string>() + ": " + error.what());
        }
        ++sections;
    }
    Check(sections == 5, "the fixture's section cases were read (" + std::to_string(sections) + ")");
    try {
        CheckFullLengthsAreNoLengths(layers);
        CheckLengthsAfterWindows();
        CheckCloseWithoutLengths();
        CheckOneShotAndRefusals();
        CheckBatchFirstRefusals();
        CheckReadersThroughWindows();
    } catch (const std::exception& error) {
        Check(false, std::string("engine checks: ") + error.what());
    }
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_torch_worst);
    std::cout << "worst difference from PyTorch (Conv1D, Max / Avg Pool 1D, the section): " << worst << std::endl;
    std::snprintf(worst, sizeof(worst), "%.3g", g_alone_worst);
    std::cout << "worst difference of a padded row from the row alone: " << worst << std::endl;
    std::snprintf(worst, sizeof(worst), "%.3g", g_close_mean_worst);
    std::cout << "worst difference of the closing mean without lengths from af::mean: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "the Conv1D section reads each row's own steps" << std::endl;
    return 0;
}
