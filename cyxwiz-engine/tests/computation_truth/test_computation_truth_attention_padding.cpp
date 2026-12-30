// Attention over padded token rows: a batch's lengths reach Multi-Head
// Attention, Transformer Encoder and Linear Attention, and the keys past
// each row's length get no attention (PyTorch's key_padding_mask /
// src_key_padding_mask; padded queries are computed as torch's standard path
// does). The reference is each row run alone, unpadded: at its real tokens
// the padded batch gives that row's output and input gradient, the weight
// gradients are the rows' sums, and a padded token gets no input gradient
// when its own output takes none (its target is ignored). A causal attention
// reads the lengths too (PyTorch's is_causal with key_padding_mask): its real
// tokens give the output they give without lengths, bit for bit (no real
// query sees a later pad), and a padded query attends to its row's real keys
// only, as the same attention without the causal mask does there; the
// gradients are the ones without lengths. PyTorch itself is compared at
// level 2 (test_oracle_train: transformer_text_padded, mha_text_padded).
// On a device whose provider serves fused attention (CUDA, OpenCL), a padded
// Multi-Head Attention runs the fused kernels with the keys' lengths
// and gives what ArrayFire's masked path gives on the same batch. Layer level
// against PyTorch: nn.MultiheadAttention with key_padding_mask, causal too
// (fixtures/attention_padding_pytorch.json), on both routes.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <cyxwiz/layers/attention.h>
#include <cyxwiz/layers/recurrent.h>
#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

int g_failures = 0;
double g_worst = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

constexpr size_t kBatch = 2, kSteps = 6, kWidth = 8;
const std::vector<int32_t> kLengths = {3, 6};

std::vector<float> Values(size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (float& v : values) v = uniform(engine);
    return values;
}

std::vector<float> Host(const cyxwiz::Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

bool Near(float a, float b) {
    const double diff = std::abs(static_cast<double>(a) - b);
    g_worst = (std::max)(g_worst, diff);
    return diff <= 1e-5 + 1e-4 * std::abs(b);
}

using Factory = std::function<std::unique_ptr<cyxwiz::Module>()>;

void GiveLengths(cyxwiz::Module& module) {
    if (auto* reader = dynamic_cast<cyxwiz::SequenceLengthReader*>(&module)) {
        reader->SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
            cyxwiz::Tensor({kBatch}, kLengths.data(), cyxwiz::DataType::Int32), kSteps));
    }
}

// The padded batch against each row run alone.
void CheckAgainstRowsAlone(const std::string& name, const Factory& make) {
    const auto x = Values(kBatch * kSteps * kWidth, 11);
    auto upstream = Values(kBatch * kSteps * kWidth, 12);
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t t = static_cast<size_t>(kLengths[b]); t < kSteps; ++t)
            for (size_t f = 0; f < kWidth; ++f) upstream[(b * kSteps + t) * kWidth + f] = 0.0f;

    auto batched = make();
    batched->SetTraining(true);
    const auto parameters = batched->GetParameters();
    GiveLengths(*batched);
    const auto y = Host(batched->Forward(cyxwiz::Tensor({kBatch, kSteps, kWidth}, x.data())));
    const auto dx = Host(batched->Backward(cyxwiz::Tensor({kBatch, kSteps, kWidth}, upstream.data())));
    const auto gradients = batched->GetGradients();

    std::map<std::string, std::vector<float>> summed;
    for (size_t b = 0; b < kBatch; ++b) {
        const size_t steps = static_cast<size_t>(kLengths[b]);
        const size_t from = b * kSteps * kWidth, count = steps * kWidth;
        const std::vector<float> row(x.begin() + from, x.begin() + from + count);
        const std::vector<float> row_up(upstream.begin() + from, upstream.begin() + from + count);
        auto alone = make();
        alone->SetTraining(true);
        alone->SetParameters(parameters);
        const auto y_row = Host(alone->Forward(cyxwiz::Tensor({1, steps, kWidth}, row.data())));
        const auto dx_row = Host(alone->Backward(cyxwiz::Tensor({1, steps, kWidth}, row_up.data())));
        bool same_y = true, same_dx = true, zero_dx = true;
        for (size_t i = 0; i < count; ++i) {
            same_y = same_y && Near(y[from + i], y_row[i]);
            same_dx = same_dx && Near(dx[from + i], dx_row[i]);
        }
        for (size_t i = count; i < kSteps * kWidth; ++i) zero_dx = zero_dx && dx[from + i] == 0.0f;
        Check(same_y, name + ": row " + std::to_string(b) + " (" + std::to_string(steps) +
                          " tokens) gives at its tokens what it gives alone");
        Check(same_dx, name + ": row " + std::to_string(b) + "'s input gradient at its tokens is the one alone");
        Check(zero_dx, name + ": row " + std::to_string(b) + "'s padded tokens get no input gradient");
        for (const auto& [key, g] : alone->GetGradients()) {
            auto values = Host(g);
            auto& sum = summed[key];
            if (sum.empty()) sum.assign(values.size(), 0.0f);
            for (size_t i = 0; i < values.size(); ++i) sum[i] += values[i];
        }
    }
    for (const auto& [key, g] : gradients) {
        const auto values = Host(g);
        const auto it = summed.find(key);
        bool same = it != summed.end() && it->second.size() == values.size();
        for (size_t i = 0; same && i < values.size(); ++i) same = Near(values[i], it->second[i]);
        Check(same, name + ": the weight gradient " + key + " is the sum of the rows' alone");
    }
}

// A causal attention with lengths (PyTorch's is_causal with
// key_padding_mask), against the same attention without lengths and the same
// attention without the causal mask, both with the same weights: at the real
// tokens the output is the one without lengths, bit for bit; a padded query
// attends to its row's real keys only (j <= i and j < length is j < length
// there), so it gives what the attention without the causal mask gives; with
// no gradient at the padded tokens (their targets are ignored) the input and
// weight gradients are the ones without lengths.
void CheckCausalWithLengths(const std::string& name, const Factory& make_causal, const Factory& make_open) {
    const auto x = Values(kBatch * kSteps * kWidth, 21);
    auto upstream = Values(kBatch * kSteps * kWidth, 22);
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t t = static_cast<size_t>(kLengths[b]); t < kSteps; ++t)
            for (size_t f = 0; f < kWidth; ++f) upstream[(b * kSteps + t) * kWidth + f] = 0.0f;
    auto plain = make_causal();
    auto with = make_causal();
    auto open = make_open();
    with->SetParameters(plain->GetParameters());
    open->SetParameters(plain->GetParameters());
    GiveLengths(*with);
    GiveLengths(*open);
    const cyxwiz::Tensor input({kBatch, kSteps, kWidth}, x.data());
    const cyxwiz::Tensor up({kBatch, kSteps, kWidth}, upstream.data());
    const auto a = Host(plain->Forward(input));
    const auto b = Host(with->Forward(input));
    const auto o = Host(open->Forward(input));
    bool real_same = true, padded_open = true;
    for (size_t row = 0; row < kBatch; ++row)
        for (size_t t = 0; t < kSteps; ++t)
            for (size_t f = 0; f < kWidth; ++f) {
                const size_t i = (row * kSteps + t) * kWidth + f;
                if (t < static_cast<size_t>(kLengths[row])) real_same = real_same && a[i] == b[i];
                else padded_open = padded_open && Near(b[i], o[i]);
            }
    Check(real_same, name + ": at the real tokens the output is the one without lengths, bit for bit");
    Check(padded_open, name + ": a padded query attends to its row's real keys only (as without the causal mask)");
    const auto da = Host(plain->Backward(up));
    const auto db = Host(with->Backward(up));
    bool same_dx = da.size() == db.size();
    for (size_t i = 0; same_dx && i < da.size(); ++i) same_dx = Near(db[i], da[i]);
    Check(same_dx, name + ": the input gradient is the one without lengths");
    const auto plain_gradients = plain->GetGradients();
    for (const auto& [key, g] : with->GetGradients()) {
        const auto it = plain_gradients.find(key);
        const auto values = Host(g);
        bool same = it != plain_gradients.end();
        const auto expected = same ? Host(it->second) : std::vector<float>{};
        same = same && expected.size() == values.size();
        for (size_t i = 0; same && i < values.size(); ++i) same = Near(values[i], expected[i]);
        Check(same, name + ": the weight gradient " + key + " is the one without lengths");
    }
}

// The lengths are for the next Forward only, even one that is refused (a
// wrong input width) or that decodes one step: the Forward after it reads
// none, so a batch of another shape is not refused for stale lengths.
void CheckLengthsAreOneShot() {
    const std::vector<int32_t> two = {1, 2};
    const auto lengths = std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({2}, two.data(), cyxwiz::DataType::Int32), 2);
    const cyxwiz::Tensor other = cyxwiz::Tensor::Random({3, 4, kWidth}, cyxwiz::DataType::Float32);
    const cyxwiz::Tensor too_wide = cyxwiz::Tensor::Random({2, 2, kWidth + 1}, cyxwiz::DataType::Float32);
    const auto refused_then_runs = [&](const std::string& name, cyxwiz::Layer& layer, const std::function<void()>& give) {
        give();
        bool refused = false;
        try {
            layer.Forward(too_wide);
        } catch (const std::exception&) {
            refused = true;
        }
        Check(refused, name + ": an input of the wrong width is refused");
        try {
            layer.Forward(other);
        } catch (const std::exception& e) {
            Check(false, name + ": the Forward after a refused one reads no lengths (" + e.what() + ")");
        }
    };
    cyxwiz::LSTMLayer lstm(static_cast<int>(kWidth), 4);
    refused_then_runs("LSTM", lstm, [&] { lstm.SetSequenceLengths(lengths); });
    cyxwiz::GRULayer gru(static_cast<int>(kWidth), 4);
    refused_then_runs("GRU", gru, [&] { gru.SetSequenceLengths(lengths); });
    cyxwiz::RNNLayer rnn(static_cast<int>(kWidth), 4);
    refused_then_runs("RNN", rnn, [&] { rnn.SetSequenceLengths(lengths); });
    cyxwiz::MultiHeadAttentionLayer attention(static_cast<int>(kWidth), 2);
    refused_then_runs("Multi-Head Attention", attention, [&] { attention.SetSequenceLengths(lengths); });

    // One decoded step, then a whole batch of another shape
    cyxwiz::MultiHeadAttentionLayer decoder(static_cast<int>(kWidth), 2);
    decoder.DeclareStandardMask(true);
    decoder.SetSequenceLengths(lengths);
    const cyxwiz::Tensor step = cyxwiz::Tensor::Random({2, 1, kWidth}, cyxwiz::DataType::Float32);
    decoder.BeginIncremental(0);
    decoder.Forward(step, step, step, nullptr);
    decoder.EndIncremental();
    decoder.ResetKvCache();
    try {
        decoder.Forward(other);
    } catch (const std::exception& e) {
        Check(false, std::string("Multi-Head Attention: the Forward after a decoded step reads no lengths (") +
                         e.what() + ")");
    }
}

int g_fused_forward = 0, g_fused_backward = 0;
double g_fused_worst = -1.0;  // fused vs ArrayFire's masked path; < 0: not exercised
void CountFused(const cyxwiz::NeuralDispatchEvent& event) {
    if (event.outcome != cyxwiz::NeuralDispatchOutcome::Ran) return;
    if (event.op == cyxwiz::NeuralOpName(cyxwiz::NeuralOp::AttentionForward)) ++g_fused_forward;
    if (event.op == cyxwiz::NeuralOpName(cyxwiz::NeuralOp::AttentionBackward)) ++g_fused_backward;
}

// A large common score offset can round away log(2) in the saved FP32
// log-sum-exp. Two valid keys must still share the gradient equally.
void CheckEqualScoreOffsets() {
    using namespace cyxwiz;
    const ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
    const int32_t length = 2;
    const float x[12] = {0, 0, 0, 0, 2, 0, 0, 0, 20};
    const float dy[12] = {1};
    const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (const float offset : {0.0f, 10000.0f, -10000.0f}) {
        MultiHeadAttentionModule module(4, 1, 0.0f, true);
        auto params = module.GetParameters();
        for (auto& entry : params) entry.second = Tensor::Zeros(entry.second.Shape());
        const float q[4] = {offset}, k[4] = {10000.0f};
        params.at("b_q") = Tensor(params.at("b_q").Shape(), q);
        params.at("b_k") = Tensor(params.at("b_k").Shape(), k);
        params.at("W_o") = Tensor({4, 4}, identity);
        params.at("W_v") = Tensor({4, 4}, identity);
        module.SetParameters(params);
        module.SetTraining(true);
        module.SetSequenceLengths(std::make_shared<const SequenceLengths>(
            Tensor({1}, &length, DataType::Int32), 3));
        const auto y = Host(module.Forward(Tensor({1, 3, 4}, x)));
        const auto dx = Host(module.Backward(Tensor({1, 3, 4}, dy)));
        const auto gradients = module.GetGradients();
        const auto label = "equal-score attention with Q bias " + std::to_string(offset);
        Check(Near(y.at(0), 1.0f) && Near(y.at(4), 1.0f) && Near(y.at(8), 1.0f), label + ": mean");
        Check(Near(dx.at(0), 0.5f) && Near(dx.at(4), 0.5f) && dx.at(8) == 0.0f, label + ": input gradient");
        Check(Near(Host(gradients.at("W_k")).at(0), offset * 0.5f), label + ": key gradient");
        Check(Near(Host(gradients.at("W_v")).at(0), 1.0f) && Near(Host(gradients.at("b_v")).at(0), 1.0f),
              label + ": value gradients");
    }
}

// Check rectangular attention (Sq != Sk) and the mask policy independently
// for each block. Explicit zero masks give an equivalent ArrayFire reference.
void CheckCrossAttentionRoutes() {
    using namespace cyxwiz;
    const auto target = CaptureCurrentNeuralDeviceTarget();
    const bool served = (target.platform == DeviceType::CUDA || target.platform == DeviceType::OPENCL) &&
                        !NeuralProviderRegistry::Instance().ListServing(target).empty();
    const ScopedNeuralDispatchObserver observer(&CountFused);
    const ScopedNeuralProviderFailurePolicy strict(NeuralProviderFailurePolicy::Fail);
    const auto check_route = [&](int expected, const std::string& name) {
        if (served || expected == 0) {
            Check(g_fused_forward == expected && g_fused_backward == expected,
                  name + ": expected " + std::to_string(expected) + " fused forward/backward pairs, got " +
                      std::to_string(g_fused_forward) + "/" + std::to_string(g_fused_backward));
        }
        g_fused_forward = g_fused_backward = 0;
    };
    g_fused_forward = g_fused_backward = 0;
    double worst = 0.0;
    const auto compare = [&](const Tensor& a, const Tensor& b, const std::string& name) {
        bool equal = a.Shape() == b.Shape() && a.NumElements() > 0;
        const auto av = Host(a), bv = Host(b);
        for (size_t i = 0; equal && i < av.size(); ++i) {
            const double diff = std::abs(static_cast<double>(av[i]) - bv[i]);
            worst = (std::max)(worst, diff);
            equal = diff <= 2e-4 + 2e-4 * std::abs(bv[i]);
        }
        Check(equal, name + ": agrees with ArrayFire");
    };
    constexpr size_t q = 3, k = 5;
    const auto sample = [](size_t steps, unsigned seed) {
        const auto data = Values(kBatch * steps * kWidth, seed);
        return Tensor({kBatch, steps, kWidth}, data.data());
    };
    const std::vector<Tensor> inputs{sample(q, 41), sample(k, 42), sample(k, 43)};
    const Tensor dy = sample(q, 44);
    const Tensor zero_q = Tensor::Zeros({q, q}), zero_k = Tensor::Zeros({q, k});
    CrossAttentionModule cross(kWidth, 2);
    MultiHeadAttentionLayer reference(kWidth, 2);
    cross.SetTraining(true);
    reference.SetTraining(true);
    reference.SetParameters(cross.GetParameters());
    const Tensor output = cross.ForwardInputs(inputs);
    const auto grads = cross.BackwardInputs(dy);
    check_route(1, "Cross Attention node");
    compare(output, reference.Forward(inputs[0], inputs[1], inputs[2], &zero_k), "Cross Attention output");
    compare(grads.at(0), reference.Backward(dy), "Cross Attention dQ");
    compare(grads.at(1), reference.GetLastKeyGradient(), "Cross Attention dK");
    compare(grads.at(2), reference.GetLastValueGradient(), "Cross Attention dV");
    check_route(0, "Cross Attention additive mask");

    TransformerDecoderLayer decoder(kWidth, 2, 16, 0.0f, true);
    decoder.SetTraining(true);
    const auto run = [&](const Tensor* tgt, const Tensor* memory, int expected) {
        const Tensor y = decoder.Forward(inputs[0], inputs[1], tgt, memory);
        const Tensor dx = decoder.Backward(dy);
        check_route(expected, "Transformer Decoder");
        return std::vector<Tensor>{y, dx, decoder.GetLastMemoryGradient()};
    };
    const auto baseline = run(&zero_q, &zero_k, 0);
    // Decoder-only mode sets a causal mask. The next full decoder invocation
    // must restore noncausal self-attention when no target mask is supplied.
    decoder.Forward(inputs[0]);
    decoder.Backward(dy);
    check_route(1, "Decoder-only causal attention");
    const auto open = run(nullptr, nullptr, 2);
    const Tensor causal = TransformerDecoderLayer::GenerateCausalMask(q);
    const auto masked_target = run(&causal, nullptr, 1);
    const auto causal_reference = run(&causal, &zero_k, 0);
    std::vector<float> bias(q * k, 0.0f);
    for (size_t i = 0; i < q; ++i) bias[(i + 1) * k - 1] = -std::numeric_limits<float>::infinity();
    const Tensor padded({q, k}, bias.data());
    const auto masked_memory = run(nullptr, &padded, 1);
    const auto padded_reference = run(&zero_q, &padded, 0);
    for (size_t i = 0; i < baseline.size(); ++i) {
        compare(open[i], baseline[i], "Unmasked decoder");
        compare(masked_target[i], causal_reference[i], "Decoder with causal target mask");
        compare(masked_memory[i], padded_reference[i], "Decoder with padded memory");
    }
    const auto dm = Host(masked_memory[2]);
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t d = 0; d < kWidth; ++d)
            Check(dm.at((b * k + k - 1) * kWidth + d) == 0.0f, "padded memory receives zero gradient");
    std::cout << "cross attention (provider served=" << served << ") worst difference from ArrayFire: "
              << worst << std::endl;
}

struct Pass {
    std::vector<float> y, dx;
    std::map<std::string, std::vector<float>> gradients;
};

Pass RunPadded(cyxwiz::Module& module, size_t batch, size_t steps, size_t width, const std::vector<int32_t>& lengths) {
    const auto x = Values(batch * steps * width, 31);
    const auto upstream = Values(batch * steps * width, 32);
    module.SetTraining(true);
    if (auto* reader = dynamic_cast<cyxwiz::SequenceLengthReader*>(&module)) {
        reader->SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
            cyxwiz::Tensor({batch}, lengths.data(), cyxwiz::DataType::Int32), steps));
    }
    Pass pass;
    pass.y = Host(module.Forward(cyxwiz::Tensor({batch, steps, width}, x.data())));
    pass.dx = Host(module.Backward(cyxwiz::Tensor({batch, steps, width}, upstream.data())));
    for (const auto& [key, g] : module.GetGradients()) pass.gradients[key] = Host(g);
    return pass;
}

// The fused route (2.5h): on a device a provider serves, a padded
// Multi-Head Attention's forward and backward run the fused kernels (a Strict
// run: a provider failure throws), and give ArrayFire's masked path's
// outputs and gradients on the same batch; a causal one too (the kernels
// stop each row's keys at its length and at the query).
void CheckFusedRoute(const std::string& name, size_t batch, size_t steps, size_t width, size_t heads,
                     const std::vector<int32_t>& lengths, bool causal = false) {
    const auto target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(target).empty()) {
        std::cout << name << ": no provider serves " << cyxwiz::NeuralDevicePlatformName(target.platform)
                  << ", the fused route is not exercised here" << std::endl;
        return;
    }
    cyxwiz::MultiHeadAttentionOptions options;
    options.causal = causal;
    cyxwiz::MultiHeadAttentionModule fused_module(width, heads, 0.0f, true, options);
    cyxwiz::MultiHeadAttentionModule masked_module(width, heads, 0.0f, true, options);
    masked_module.SetParameters(fused_module.GetParameters());
    g_fused_forward = g_fused_backward = 0;
    Pass fused;
    try {
        const cyxwiz::ScopedNeuralDispatchObserver observer(&CountFused);
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        fused = RunPadded(fused_module, batch, steps, width, lengths);
    } catch (const std::exception& e) {
        Check(false, name + ": the fused route failed: " + e.what());
        return;
    }
    Check(g_fused_forward == 1 && g_fused_backward == 1,
          name + ": a padded batch runs the fused forward and backward with the keys' lengths (ran " +
              std::to_string(g_fused_forward) + " and " + std::to_string(g_fused_backward) + ")");
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    const Pass masked = RunPadded(masked_module, batch, steps, width, lengths);
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    const double rows_alone_worst = g_worst;
    g_worst = 0.0;
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        bool equal = a.size() == b.size();
        for (size_t i = 0; equal && i < a.size(); ++i) equal = Near(a[i], b[i]);
        return equal;
    };
    Check(same(fused.y, masked.y), name + ": the fused output is ArrayFire's masked output");
    Check(same(fused.dx, masked.dx), name + ": the fused input gradient is ArrayFire's");
    for (const auto& [key, g] : masked.gradients) {
        const auto it = fused.gradients.find(key);
        Check(it != fused.gradients.end() && same(it->second, g), name + ": the fused gradient " + key + " is ArrayFire's");
    }
    g_fused_worst = (std::max)(g_fused_worst, g_worst);
    g_worst = rows_alone_worst;
}

// Layer level against PyTorch: nn.MultiheadAttention(x, x, x,
// key_padding_mask), and with the causal mask (attn_mask, is_causal) for a
// causal one, with the standard path (fixtures/
// attention_padding_pytorch.json, generate_attention_padding_fixtures.py):
// the output at every position (the padded queries' too), dL/dx and every
// weight and bias gradient, on the route the device takes (the fused kernels
// on CUDA and OpenCL, ArrayFire's masked path elsewhere) and on ArrayFire.
cyxwiz::Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto values = j.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

double g_torch_worst = 0.0;

void CheckAgainstTorch(const cyxwiz::Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    bool same = actual.Shape() == shape && actual.NumElements() == values.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        g_torch_worst = (std::max)(g_torch_worst, diff);
        // float32 against torch's float64 reference, as the recurrent oracle: the
        // weight gradients sum over every query and key (b_k's is 0 in exact
        // arithmetic: a softmax ignores a constant per query).
        same = diff <= 2e-4 + 2e-4 * std::abs(values[i]);
    }
    Check(same, what + " is PyTorch's");
}

void CheckMultiHeadAttentionAgainstPyTorch(const std::filesystem::path& path) {
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (!in) return;
    const json fixture = json::parse(in);
    for (const bool providers : {true, false}) {
        cyxwiz::SetNeuralProvidersDisabledForTesting(!providers);
        for (const auto& c : fixture.at("cases")) {
            const std::string name =
                c.at("name").get<std::string>() + (providers ? "" : " [ArrayFire]");
            const size_t embed = c.at("embed_dim").get<size_t>(), heads = c.at("num_heads").get<size_t>();
            cyxwiz::MultiHeadAttentionOptions options;
            options.causal = c.value("causal", false);
            cyxwiz::MultiHeadAttentionModule module(embed, heads, 0.0f, true, options);
            std::map<std::string, cyxwiz::Tensor> parameters;
            for (const auto& [key, value] : c.at("parameters").items()) parameters[key] = ReadTensor(value);
            module.SetParameters(parameters);
            module.SetTraining(true);
            const cyxwiz::Tensor x = ReadTensor(c.at("input"));
            const auto lengths = c.at("lengths").get<std::vector<int32_t>>();
            module.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
                cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), x.Shape()[1]));
            CheckAgainstTorch(module.Forward(x), c.at("output"), name + ": the output");
            CheckAgainstTorch(module.Backward(ReadTensor(c.at("grad_output"))), c.at("grad_input"),
                              name + ": the input gradient");
            const auto gradients = module.GetGradients();
            for (const auto& [key, value] : c.at("parameter_gradients").items()) {
                const auto it = gradients.find(key);
                Check(it != gradients.end(), name + ": a gradient " + key);
                if (it != gradients.end()) CheckAgainstTorch(it->second, value, name + ": the gradient " + key);
            }
        }
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "attention_padding_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_ATTENTION_PADDING_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_attention_padding")) return 1;
    for (const bool providers : {true, false}) {
        cyxwiz::SetNeuralProvidersDisabledForTesting(!providers);
        const std::string route = providers ? "" : " [ArrayFire]";
        CheckAgainstRowsAlone("Multi-Head Attention" + route, [] {
            return std::make_unique<cyxwiz::MultiHeadAttentionModule>(kWidth, 2, 0.0f, true);
        });
        CheckAgainstRowsAlone("Transformer Encoder" + route, [] {
            return std::make_unique<cyxwiz::TransformerEncoderModule>(kWidth, 2, 16, 0.0f, false);
        });
        CheckAgainstRowsAlone("Transformer Encoder pre-norm" + route, [] {
            return std::make_unique<cyxwiz::TransformerEncoderModule>(kWidth, 2, 16, 0.0f, true);
        });
        CheckAgainstRowsAlone("Linear Attention" + route, [] {
            return std::make_unique<cyxwiz::LinearAttentionModule>(
                kWidth, 2, cyxwiz::LinearAttentionModule::FeatureMap::EluPlusOne, 1e-6f, false, true);
        });
        CheckCausalWithLengths(
            "causal Multi-Head Attention" + route,
            [] {
                cyxwiz::MultiHeadAttentionOptions options;
                options.causal = true;
                return std::make_unique<cyxwiz::MultiHeadAttentionModule>(kWidth, 2, 0.0f, true, options);
            },
            [] { return std::make_unique<cyxwiz::MultiHeadAttentionModule>(kWidth, 2, 0.0f, true); });
        CheckCausalWithLengths(
            "causal Linear Attention" + route,
            [] {
                return std::make_unique<cyxwiz::LinearAttentionModule>(
                    kWidth, 2, cyxwiz::LinearAttentionModule::FeatureMap::Relu, 1e-6f, true, true);
            },
            [] {
                return std::make_unique<cyxwiz::LinearAttentionModule>(
                    kWidth, 2, cyxwiz::LinearAttentionModule::FeatureMap::Relu, 1e-6f, false, true);
            });
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    CheckLengthsAreOneShot();
    CheckCrossAttentionRoutes();
    CheckEqualScoreOffsets();
    CheckFusedRoute("fused Multi-Head Attention (head width 4)", kBatch, kSteps, kWidth, 2, kLengths);
    CheckFusedRoute("fused Multi-Head Attention (70 steps, head width 32)", 3, 70, 64, 2, {70, 33, 1});
    CheckFusedRoute("fused Multi-Head Attention (head width 64)", 2, 40, 128, 2, {17, 40});
    CheckFusedRoute("fused Multi-Head Attention (head width 128)", 2, 33, 128, 1, {19, 33});
    CheckFusedRoute("fused causal Multi-Head Attention (70 steps, head width 32)", 3, 70, 64, 2, {70, 33, 1}, true);
    CheckMultiHeadAttentionAgainstPyTorch(FixturePath(argv[0]));
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from the rows alone: " << worst << std::endl;
    std::snprintf(worst, sizeof(worst), "%.3g", g_torch_worst);
    std::cout << "worst difference from PyTorch's nn.MultiheadAttention(key_padding_mask): " << worst << std::endl;
    if (g_fused_worst >= 0.0) {
        std::snprintf(worst, sizeof(worst), "%.3g", g_fused_worst);
        std::cout << "worst difference of the fused kernels from ArrayFire's masked path: " << worst << std::endl;
    }
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "attention over padded rows matches the rows alone" << std::endl;
    return 0;
}
