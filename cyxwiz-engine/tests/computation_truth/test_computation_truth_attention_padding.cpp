// Attention over padded token rows (Engine 2.0 core, TOFIX242 2.5g, design
// Q25, Q26): a batch's lengths reach Multi-Head Attention (non-causal),
// Transformer Encoder and Linear Attention (non-causal), and the keys past
// each row's length get no attention (PyTorch's key_padding_mask /
// src_key_padding_mask; padded queries are computed as torch's standard path
// does). The reference is each row run alone, unpadded: at its real tokens
// the padded batch gives that row's output and input gradient, the weight
// gradients are the rows' sums, and a padded token gets no input gradient
// when its own output takes none (its target is ignored). A causal attention
// needs no key mask (no real query sees a later pad): it gives the same
// output, bit for bit, with lengths or without. PyTorch itself is compared at
// level 2 (test_oracle_train: transformer_text_padded, mha_text_padded).
#include "../oracle/oracle_test.h"

#include <cyxwiz/neural_provider.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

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

// A causal attention ignores the lengths: the same output, bit for bit.
void CheckCausalUnchanged(const std::string& name, const Factory& make) {
    const auto x = Values(kBatch * kSteps * kWidth, 21);
    auto plain = make();
    auto with = make();
    with->SetParameters(plain->GetParameters());
    GiveLengths(*with);
    const auto a = Host(plain->Forward(cyxwiz::Tensor({kBatch, kSteps, kWidth}, x.data())));
    const auto b = Host(with->Forward(cyxwiz::Tensor({kBatch, kSteps, kWidth}, x.data())));
    Check(a == b, name + ": a causal attention gives the same output with lengths, bit for bit");
}

}  // namespace

int main() {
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
        CheckCausalUnchanged("causal Multi-Head Attention" + route, [] {
            cyxwiz::MultiHeadAttentionOptions options;
            options.causal = true;
            return std::make_unique<cyxwiz::MultiHeadAttentionModule>(kWidth, 2, 0.0f, true, options);
        });
        CheckCausalUnchanged("causal Linear Attention" + route, [] {
            return std::make_unique<cyxwiz::LinearAttentionModule>(
                kWidth, 2, cyxwiz::LinearAttentionModule::FeatureMap::Relu, 1e-6f, true, true);
        });
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from the rows alone: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "attention over padded rows matches the rows alone" << std::endl;
    return 0;
}
