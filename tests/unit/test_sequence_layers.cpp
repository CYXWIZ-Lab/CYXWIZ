#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cyxwiz/layer.h>
#include <cyxwiz/loss.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include <arrayfire.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

using namespace cyxwiz;
using Catch::Matchers::WithinAbs;

// Helper to check tensors are approximately equal
bool TensorsApproxEqual(const Tensor& a, const Tensor& b, float epsilon = 1e-4f) {
    if (a.Shape() != b.Shape()) return false;

    const float* a_data = a.Data<float>();
    const float* b_data = b.Data<float>();
    size_t n = a.NumElements();

    for (size_t i = 0; i < n; i++) {
        if (std::abs(a_data[i] - b_data[i]) > epsilon) {
            return false;
        }
    }
    return true;
}

// Helper to compare shapes (std::vector<size_t>)
bool ShapesEqual(const std::vector<size_t>& a, const std::vector<size_t>& b) {
    return a == b;
}

float SigmoidRef(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

Tensor FilledTensor(const std::vector<size_t>& shape, float value) {
    size_t count = 1;
    for (size_t dim : shape) count *= dim;
    std::vector<float> values(count, value);
    return Tensor(shape, values.data(), DataType::Float32);
}

std::map<std::string, Tensor> LstmOneUnitParams(float input_weight) {
    return {
        {"layer0_W_ih", FilledTensor({4, 1}, input_weight)},
        {"layer0_W_hh", FilledTensor({4, 1}, 0.0f)},
        {"layer0_b_ih", FilledTensor({4}, 0.0f)},
        {"layer0_b_hh", FilledTensor({4}, 0.0f)}
    };
}

std::map<std::string, Tensor> GruOneUnitParams(float input_weight) {
    return {
        {"layer0_W_ih", FilledTensor({3, 1}, input_weight)},
        {"layer0_W_hh", FilledTensor({3, 1}, 0.0f)},
        {"layer0_b_ih", FilledTensor({3}, 0.0f)},
        {"layer0_b_hh", FilledTensor({3}, 0.0f)}
    };
}

float LstmOneStepRef(float x, float input_weight) {
    const float pre = input_weight * x;
    const float i = SigmoidRef(pre);
    const float g = std::tanh(pre);
    const float o = SigmoidRef(pre);
    const float c = i * g;
    return o * std::tanh(c);
}

float GruOneStepRef(float x, float input_weight) {
    const float pre = input_weight * x;
    const float z = SigmoidRef(pre);
    const float n = std::tanh(pre);
    return (1.0f - z) * n;
}

// ============================================================================
// EMBEDDING LAYER TESTS
// ============================================================================

TEST_CASE("EmbeddingLayer - Basic forward pass", "[embedding][forward]") {
    // Create embedding layer: 5 embeddings, each of dimension 3
    const int num_embeddings = 5;
    const int embedding_dim = 3;

    EmbeddingLayer embed(num_embeddings, embedding_dim);

    // Set known weights for testing
    // embedding[0] = [0.1, 0.2, 0.3]
    // embedding[1] = [1.1, 1.2, 1.3]
    // embedding[2] = [2.1, 2.2, 2.3]
    // embedding[3] = [3.1, 3.2, 3.3]
    // embedding[4] = [4.1, 4.2, 4.3]
    std::vector<float> weights = {
        0.1f, 0.2f, 0.3f,  // index 0
        1.1f, 1.2f, 1.3f,  // index 1
        2.1f, 2.2f, 2.3f,  // index 2
        3.1f, 3.2f, 3.3f,  // index 3
        4.1f, 4.2f, 4.3f   // index 4
    };
    Tensor weight_tensor({static_cast<size_t>(num_embeddings), static_cast<size_t>(embedding_dim)},
                         weights.data(), DataType::Float32);
    embed.LoadPretrainedWeights(weight_tensor, false);

    // Input: batch of indices [1, 3, 0, 4]
    std::vector<int32_t> indices = {1, 3, 0, 4};
    Tensor input({4}, indices.data(), DataType::Int32);

    // Forward pass
    Tensor output = embed.Forward(input);

    // Expected output shape: [4, 3]
    REQUIRE(ShapesEqual(output.Shape(), {4, 3}));

    // Expected values:
    // output[0] = embedding[1] = [1.1, 1.2, 1.3]
    // output[1] = embedding[3] = [3.1, 3.2, 3.3]
    // output[2] = embedding[0] = [0.1, 0.2, 0.3]
    // output[3] = embedding[4] = [4.1, 4.2, 4.3]
    std::vector<float> expected = {
        1.1f, 1.2f, 1.3f,
        3.1f, 3.2f, 3.3f,
        0.1f, 0.2f, 0.3f,
        4.1f, 4.2f, 4.3f
    };

    const float* out_data = output.Data<float>();
    for (size_t i = 0; i < expected.size(); i++) {
        REQUIRE_THAT(out_data[i], WithinAbs(expected[i], 1e-5));
    }
}

TEST_CASE("EmbeddingLayer - 2D input (sequence)", "[embedding][forward]") {
    // Embedding: 10 tokens, dimension 4
    const int num_embeddings = 10;
    const int embedding_dim = 4;

    EmbeddingLayer embed(num_embeddings, embedding_dim);

    // Set weights: embedding[i] = [i*0.1, i*0.2, i*0.3, i*0.4]
    std::vector<float> weights(num_embeddings * embedding_dim);
    for (int i = 0; i < num_embeddings; i++) {
        weights[i * embedding_dim + 0] = i * 0.1f;
        weights[i * embedding_dim + 1] = i * 0.2f;
        weights[i * embedding_dim + 2] = i * 0.3f;
        weights[i * embedding_dim + 3] = i * 0.4f;
    }
    Tensor weight_tensor({static_cast<size_t>(num_embeddings), static_cast<size_t>(embedding_dim)},
                         weights.data(), DataType::Float32);
    embed.LoadPretrainedWeights(weight_tensor, false);

    // Input: [batch=2, seq_len=3] indices
    // batch 0: [1, 5, 2]
    // batch 1: [7, 0, 3]
    std::vector<int32_t> indices = {1, 5, 2, 7, 0, 3};
    Tensor input({2, 3}, indices.data(), DataType::Int32);

    Tensor output = embed.Forward(input);

    // Expected shape: [2, 3, 4]
    REQUIRE(ShapesEqual(output.Shape(), {2, 3, 4}));

    // Verify specific values
    const float* out_data = output.Data<float>();

    // batch 0, position 0, index 1: [0.1, 0.2, 0.3, 0.4]
    REQUIRE_THAT(out_data[0], WithinAbs(0.1f, 1e-5));
    REQUIRE_THAT(out_data[1], WithinAbs(0.2f, 1e-5));
    REQUIRE_THAT(out_data[2], WithinAbs(0.3f, 1e-5));
    REQUIRE_THAT(out_data[3], WithinAbs(0.4f, 1e-5));

    // batch 0, position 1, index 5: [0.5, 1.0, 1.5, 2.0]
    REQUIRE_THAT(out_data[4], WithinAbs(0.5f, 1e-5));
    REQUIRE_THAT(out_data[5], WithinAbs(1.0f, 1e-5));
    REQUIRE_THAT(out_data[6], WithinAbs(1.5f, 1e-5));
    REQUIRE_THAT(out_data[7], WithinAbs(2.0f, 1e-5));

    // batch 1, position 2, index 3: [0.3, 0.6, 0.9, 1.2]
    // offset = (1*3 + 2) * 4 = 20
    REQUIRE_THAT(out_data[20], WithinAbs(0.3f, 1e-5));
    REQUIRE_THAT(out_data[21], WithinAbs(0.6f, 1e-5));
    REQUIRE_THAT(out_data[22], WithinAbs(0.9f, 1e-5));
    REQUIRE_THAT(out_data[23], WithinAbs(1.2f, 1e-5));
}

TEST_CASE("EmbeddingLayer - Padding index", "[embedding][forward]") {
    const int num_embeddings = 5;
    const int embedding_dim = 2;
    const int padding_idx = 0;  // Index 0 is padding

    EmbeddingLayer embed(num_embeddings, embedding_dim, padding_idx);

    // Set weights
    std::vector<float> weights = {
        0.0f, 0.0f,  // padding (should stay zero)
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        7.0f, 8.0f
    };
    Tensor weight_tensor({static_cast<size_t>(num_embeddings), static_cast<size_t>(embedding_dim)},
                         weights.data(), DataType::Float32);
    embed.LoadPretrainedWeights(weight_tensor, false);

    // Input with padding tokens
    std::vector<int32_t> indices = {1, 0, 2, 0};  // 0 is padding
    Tensor input({4}, indices.data(), DataType::Int32);

    Tensor output = embed.Forward(input);

    const float* out_data = output.Data<float>();

    // Index 1: [1.0, 2.0]
    REQUIRE_THAT(out_data[0], WithinAbs(1.0f, 1e-5));
    REQUIRE_THAT(out_data[1], WithinAbs(2.0f, 1e-5));

    // Index 0 (padding): should be [0.0, 0.0]
    REQUIRE_THAT(out_data[2], WithinAbs(0.0f, 1e-5));
    REQUIRE_THAT(out_data[3], WithinAbs(0.0f, 1e-5));

    // Index 2: [3.0, 4.0]
    REQUIRE_THAT(out_data[4], WithinAbs(3.0f, 1e-5));
    REQUIRE_THAT(out_data[5], WithinAbs(4.0f, 1e-5));

    // Index 0 (padding): should be [0.0, 0.0]
    REQUIRE_THAT(out_data[6], WithinAbs(0.0f, 1e-5));
    REQUIRE_THAT(out_data[7], WithinAbs(0.0f, 1e-5));
}

TEST_CASE("EmbeddingLayer - Backward pass gradient accumulation", "[embedding][backward]") {
    const int num_embeddings = 4;
    const int embedding_dim = 2;

    EmbeddingLayer embed(num_embeddings, embedding_dim);

    // Initialize weights to zero for easy gradient verification
    Tensor zero_weights = Tensor::Zeros({static_cast<size_t>(num_embeddings),
                                         static_cast<size_t>(embedding_dim)});
    embed.LoadPretrainedWeights(zero_weights, false);

    // Input: indices [0, 1, 0]
    // Note: index 0 appears twice, gradients should accumulate
    std::vector<int32_t> indices = {0, 1, 0};
    Tensor input({3}, indices.data(), DataType::Int32);

    // Forward pass
    embed.Forward(input);

    // Gradient from downstream: [3, 2] tensor
    // grad[0] = [1.0, 2.0] -> goes to embedding[0]
    // grad[1] = [3.0, 4.0] -> goes to embedding[1]
    // grad[2] = [5.0, 6.0] -> goes to embedding[0] (accumulates)
    std::vector<float> grad_values = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f
    };
    Tensor grad_output({3, 2}, grad_values.data(), DataType::Float32);

    // Backward pass
    embed.Backward(grad_output);

    // Get weight gradients from parameters
    auto params = embed.GetParameters();
    REQUIRE(params.size() >= 1);  // At least weight

    // The gradient tensor should be stored in parameters
    // Check that we have gradients accumulated correctly
    bool found_grad = false;
    for (const auto& [name, tensor] : params) {
        if (name.find("grad") != std::string::npos || name == "weight") {
            // Found gradient or weight parameter
            found_grad = true;
        }
    }
    REQUIRE(found_grad);
}

// TOFIX140 F5: ids are converted, validated and scattered on the device.
TEST_CASE("EmbeddingModule - device ids, scatter-add and refusals", "[embedding][backward]") {
    EmbeddingModule embed(4, 2, /*padding_idx=*/3);
    std::vector<float> table = {0.0f, 1.0f, 10.0f, 11.0f, 20.0f, 21.0f, 30.0f, 31.0f};
    embed.SetParameters({{"weight", Tensor({4, 2}, table.data(), DataType::Float32)}});

    // Ids [[0, 1], [0, 3]]: 0 twice (gradients add), 3 is padding (no gradient, zero row).
    const std::vector<float> float_ids = {0.0f, 1.0f, 0.0f, 3.0f};
    const std::vector<int32_t> int32_ids = {0, 1, 0, 3};
    const std::vector<int64_t> int64_ids = {0, 1, 0, 3};
    const Tensor from_float = embed.Forward(Tensor({2, 2}, float_ids.data(), DataType::Float32));
    const Tensor from_int64 = embed.Forward(Tensor({2, 2}, int64_ids.data(), DataType::Int64));
    const Tensor output = embed.Forward(Tensor({2, 2}, int32_ids.data(), DataType::Int32));
    REQUIRE(output.Shape() == std::vector<size_t>{2, 2, 2});
    const std::vector<float> expected = {0.0f, 1.0f, 10.0f, 11.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < expected.size(); ++i) {
        REQUIRE(output.ReadData<float>()[i] == expected[i]);
        REQUIRE(from_float.ReadData<float>()[i] == expected[i]);
        REQUIRE(from_int64.ReadData<float>()[i] == expected[i]);
    }

    const std::vector<float> grad = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    embed.Backward(Tensor({2, 2, 2}, grad.data(), DataType::Float32));
    const Tensor weight_grad = embed.GetGradients().at("weight");
    const std::vector<float> expected_grad = {6.0f, 8.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < expected_grad.size(); ++i) {
        REQUIRE(weight_grad.ReadData<float>()[i] == expected_grad[i]);
    }

    const std::vector<float> fractional = {0.0f, 1.5f};
    REQUIRE_THROWS_AS(embed.Forward(Tensor({1, 2}, fractional.data(), DataType::Float32)), std::runtime_error);
    const std::vector<int64_t> outside = {0, 4};
    REQUIRE_THROWS_AS(embed.Forward(Tensor({1, 2}, outside.data(), DataType::Int64)), std::runtime_error);
    const std::vector<int32_t> negative = {-1, 0};
    REQUIRE_THROWS_AS(embed.Forward(Tensor({1, 2}, negative.data(), DataType::Int32)), std::runtime_error);
}

TEST_CASE("Embedding IDs keep row order with or without a host mirror", "[embedding][layout]") {
    EmbeddingModule embed(4, 2, 3);
    const float table[] = {1, 2, 3, 4, 5, 6, 7, 8};
    embed.LoadPretrainedWeights(Tensor({4, 2}, table, DataType::Float32), false);
    const int32_t values[] = {0, 2, 1, 2, 3, 0};
    const int32_t bad[] = {0, 2, 1, 4, -1, 0};
    const float gradient[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<float> expected{1, 2, 5, 6, 3, 4, 5, 6, 0, 0, 1, 2};
    const std::vector<float> expected_grad{12, 14, 5, 6, 10, 12, 0, 0};
    for (bool host : {true, false}) {
        const auto make_input = [host](const int32_t* ids) {
            Tensor original({2, 3}, ids, DataType::Int32);
            auto semantic = original.GetSemanticArray();
            if (host) return original;
            return Tensor::FromSemanticArray(semantic, {2, 3});
        };
        const Tensor ids = make_input(values);
        REQUIRE(ids.HasCurrentHostData() == host);
        const auto out = embed.Forward(ids);
        REQUIRE(out.Shape() == std::vector<size_t>{2, 3, 2});
        REQUIRE(std::equal(expected.begin(), expected.end(), out.ReadData<float>()));
        embed.Backward(Tensor({2, 3, 2}, gradient, DataType::Float32));
        const auto dw = embed.GetGradients().at("weight");
        REQUIRE(std::equal(expected_grad.begin(), expected_grad.end(), dw.ReadData<float>()));
        REQUIRE(ids.HasCurrentHostData() == host);
        REQUIRE_THROWS_WITH(embed.Forward(make_input(bad)),
                            "EmbeddingModule: token id 4.000000 at position 3 is not an integer in the vocabulary range [0, 4)");
        REQUIRE_THROWS_AS(embed.Backward(out), std::runtime_error);
    }
}

TEST_CASE("Incremental position windows cannot wrap or reuse a stale training pass", "[embedding][position]") {
    PositionalEncodingModule fixed(4, 5);
    REQUIRE_THROWS_AS(LearnedPositionalEmbeddingModule(65536, 65536), std::invalid_argument);
    LearnedPositionalEmbeddingModule learned(4, 5);
    const auto x = FilledTensor({1, 2, 4}, 1.0f);
    for (Module* module : std::vector<Module*>{&fixed, &learned}) {
        REQUIRE(module->ForwardIncremental(x, 3).Shape() == x.Shape());
        REQUIRE_THROWS_AS(module->ForwardIncremental(x, 4), std::runtime_error);
        module->Forward(x);
        REQUIRE_THROWS_AS(module->ForwardIncremental(x, (std::numeric_limits<size_t>::max)()), std::runtime_error);
    }
    REQUIRE_THROWS_AS(learned.Backward(x), std::runtime_error);
    learned.ForwardIncremental(x, 1);
    REQUIRE_THROWS_AS(learned.Backward(x), std::runtime_error);
    learned.Forward(x);
    REQUIRE_THROWS_AS(learned.Backward(FilledTensor({2, 2, 4}, 1.0f)), std::runtime_error);
    REQUIRE(learned.Backward(x).Shape() == x.Shape());
    learned.SetParameters(learned.GetParameters());
    REQUIRE_THROWS_AS(learned.Backward(x), std::runtime_error);
}

TEST_CASE("EmbeddingLayer - reject unindexable tables before allocation", "[embedding]") {
    REQUIRE_THROWS_AS(EmbeddingLayer(65536, 65536), std::invalid_argument);
    REQUIRE_THROWS_AS(EmbeddingModule(65536, 65536), std::invalid_argument);
}

// Opt in with [embedding_wide]. The table and gradient alone need 128 MiB.
TEST_CASE("EmbeddingModule - Float32 vocabulary bounds round down above 2^24", "[.][embedding_wide]") {
    EmbeddingModule embed(16777220, 1);
    const float valid = 16777218.0f;
    const int32_t last = 16777219;
    const float outside = 16777220.0f;  // nearest Float32 to the last valid integer
    const int64_t wrapping = 4294967296LL;
    REQUIRE(embed.Forward(Tensor({1, 1}, &valid, DataType::Float32)).NumElements() == 1);
    REQUIRE(embed.Forward(Tensor({1, 1}, &last, DataType::Int32)).NumElements() == 1);
    REQUIRE_THROWS_WITH(embed.Forward(Tensor({1, 1}, &outside, DataType::Float32)),
                        "EmbeddingModule: token id 16777220.000000 at position 0 is not an integer in the vocabulary range [0, 16777220)");
    REQUIRE_THROWS_WITH(embed.Forward(Tensor({1, 1}, &wrapping, DataType::Int64)),
                        "EmbeddingModule: token id 4294967296.000000 at position 0 is not an integer in the vocabulary range [0, 16777220)");
}

TEST_CASE("EmbeddingModule - invalid forward and weight replacement invalidate saved IDs", "[embedding][backward]") {
    EmbeddingModule embed(4, 2, 3);
    const std::vector<int32_t> valid = {0, 1, 3};
    const std::vector<float> bad = {1, 1.5f, -1};
    const Tensor input({1, 3}, valid.data(), DataType::Int32);
    const Tensor grad = FilledTensor({1, 3, 2}, 1.0f);
    embed.Forward(input);
    REQUIRE_THROWS_WITH(embed.Forward(Tensor({1, 3}, bad.data(), DataType::Float32)),
                        "EmbeddingModule: token id 1.500000 at position 1 is not an integer in the vocabulary range [0, 4)");
    REQUIRE_THROWS_WITH(embed.Backward(grad), "EmbeddingLayer::Backward called before a valid Forward");

    embed.Forward(input);
    embed.Backward(grad);
    embed.Backward(grad);
    embed.SetParameters(embed.GetParameters());
    REQUIRE_THROWS_WITH(embed.Backward(grad), "EmbeddingLayer::Backward called before a valid Forward");

    auto& layer = embed.GetLayer();
    layer.Forward(input);
    layer.AddPendingWeightGradient(FilledTensor({4, 2}, 2.0f));
    layer.SetFrozen(true);
    layer.SetFrozen(false);
    REQUIRE_THROWS_WITH(layer.Backward(grad), "EmbeddingLayer::Backward called before a valid Forward");
    layer.Forward(input);
    layer.SetFrozen(false);
    layer.Backward(grad);
    REQUIRE(layer.GetGradients().at("weight").ReadData<float>()[0] == 1.0f);
    layer.Forward(input);
    REQUIRE_THROWS_AS(layer.Forward(grad), std::invalid_argument);
    REQUIRE_THROWS_WITH(layer.Backward(grad), "EmbeddingLayer::Backward called before a valid Forward");
}

TEST_CASE("EmbeddingLayer - masked scatter preserves row zero and ignores nonfinite padding", "[embedding][backward]") {
    EmbeddingLayer embed(4, 2, 3);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const auto check = [&](const std::vector<int32_t>& ids, const std::vector<float>& grad,
                           const std::vector<float>& expected) {
        embed.Forward(Tensor({1, ids.size()}, ids.data(), DataType::Int32));
        embed.Backward(Tensor({1, ids.size(), 2}, grad.data(), DataType::Float32));
        const Tensor dw = embed.GetGradients().at("weight");
        REQUIRE(dw.Shape() == std::vector<size_t>{4, 2});
        REQUIRE(std::equal(expected.begin(), expected.end(), dw.ReadData<float>()));
    };
    check({0, 3, 1, -1, 0, 4}, {1, 2, nan, inf, 5, 6, inf, nan, 3, 4, nan, inf}, {4, 6, 5, 6, 0, 0, 0, 0});
    check({3, 3}, {nan, inf, inf, nan}, std::vector<float>(8, 0));
    check({3}, {nan, inf}, std::vector<float>(8, 0));
    check({2}, {7, 8}, {0, 0, 0, 0, 7, 8, 0, 0});

    // A long, mostly padded row takes the compact path.
    std::vector<int32_t> ids(4097, 3);
    std::vector<float> grad(2 * ids.size(), nan);
    ids.back() = 0;
    grad[grad.size() - 2] = 4;
    grad.back() = 6;
    check(ids, grad, {4, 6, 0, 0, 0, 0, 0, 0});
}

TEST_CASE("SequenceFeatureFusionModule - device concat and gradient split", "[embedding][backward]") {
    SequenceFeatureFusionModule fusion(3, 2, 2, 1);
    const std::vector<float> word_table = {0.0f, 1.0f, 10.0f, 11.0f, 20.0f, 21.0f};
    const std::vector<float> pos_table = {100.0f, 200.0f};
    fusion.SetParameters({{"word.weight", Tensor({3, 2}, word_table.data(), DataType::Float32)},
                          {"pos.weight", Tensor({2, 1}, pos_table.data(), DataType::Float32)}});
    // [batch 1, seq 2, (word, pos)]: tokens (2, 1) and (0, 0).
    const std::vector<float> ids = {2.0f, 1.0f, 0.0f, 0.0f};
    const Tensor output = fusion.Forward(Tensor({1, 2, 2}, ids.data(), DataType::Float32));
    REQUIRE(output.Shape() == std::vector<size_t>{1, 2, 3});
    const std::vector<float> expected = {20.0f, 21.0f, 200.0f, 0.0f, 1.0f, 100.0f};
    for (size_t i = 0; i < expected.size(); ++i) REQUIRE(output.ReadData<float>()[i] == expected[i]);

    const std::vector<float> grad = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    fusion.Backward(Tensor({1, 2, 3}, grad.data(), DataType::Float32));
    const auto gradients = fusion.GetGradients();
    const std::vector<float> word_grad = {4.0f, 5.0f, 0.0f, 0.0f, 1.0f, 2.0f};
    const std::vector<float> pos_grad = {6.0f, 3.0f};
    for (size_t i = 0; i < word_grad.size(); ++i) REQUIRE(gradients.at("word.weight").ReadData<float>()[i] == word_grad[i]);
    for (size_t i = 0; i < pos_grad.size(); ++i) REQUIRE(gradients.at("pos.weight").ReadData<float>()[i] == pos_grad[i]);
}

TEST_CASE("EmbeddingLayer - Frozen weights", "[embedding][backward]") {
    const int num_embeddings = 3;
    const int embedding_dim = 2;

    EmbeddingLayer embed(num_embeddings, embedding_dim);

    std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Tensor weight_tensor({static_cast<size_t>(num_embeddings),
                          static_cast<size_t>(embedding_dim)},
                         weights.data(), DataType::Float32);
    embed.LoadPretrainedWeights(weight_tensor, true);  // freeze=true

    // Verify frozen state
    REQUIRE(embed.IsFrozen() == true);
}

// ============================================================================
// LSTM LAYER TESTS
// ============================================================================

TEST_CASE("LSTMLayer - Output shape", "[lstm][shape]") {
    // Create LSTM: input_size=10, hidden_size=20, num_layers=1
    LSTMLayer lstm(10, 20, 1, true, false, 0.0f);

    // Input: [batch=4, seq_len=5, input_size=10]
    Tensor input = Tensor::Random({4, 5, 10});

    Tensor output = lstm.Forward(input);

    // Output shape: [batch=4, seq_len=5, hidden_size=20]
    REQUIRE(ShapesEqual(output.Shape(), {4, 5, 20}));
}

TEST_CASE("LSTMLayer rejects invalid input shape", "[lstm][validation]") {
    LSTMLayer lstm(10, 20, 1, true, false, 0.0f);

    REQUIRE_THROWS_AS(lstm.Forward(Tensor::Zeros({2, 10})), std::invalid_argument);
    REQUIRE_THROWS_AS(lstm.Forward(Tensor::Zeros({2, 3, 9})), std::invalid_argument);
}

TEST_CASE("LSTMLayer - Bidirectional output shape", "[lstm][shape][bidirectional]") {
    // Bidirectional LSTM
    LSTMLayer lstm(10, 20, 1, true, true, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    Tensor output = lstm.Forward(input);

    // Bidirectional output: [batch=4, seq_len=5, 2*hidden_size=40]
    REQUIRE(ShapesEqual(output.Shape(), {4, 5, 40}));
}

TEST_CASE("LSTMLayer - Multi-layer output shape", "[lstm][shape][multilayer]") {
    // 3-layer LSTM
    LSTMLayer lstm(10, 20, 3, true, false, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    Tensor output = lstm.Forward(input);

    // Multi-layer still outputs: [batch=4, seq_len=5, hidden_size=20]
    REQUIRE(ShapesEqual(output.Shape(), {4, 5, 20}));
}

TEST_CASE("LSTMLayer - Hidden state shape", "[lstm][state]") {
    LSTMLayer lstm(10, 20, 2, true, false, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    lstm.Forward(input);

    Tensor h_n = lstm.GetHiddenState();
    Tensor c_n = lstm.GetCellState();

    // h_n, c_n shape: [num_layers, batch, hidden_size]
    REQUIRE(ShapesEqual(h_n.Shape(), {2, 4, 20}));
    REQUIRE(ShapesEqual(c_n.Shape(), {2, 4, 20}));
}

TEST_CASE("LSTMLayer - Simple forward computation", "[lstm][forward][computation]") {
    // Minimal LSTM: input_size=2, hidden_size=2, single layer
    const int input_size = 2;
    const int hidden_size = 2;

    LSTMLayer lstm(input_size, hidden_size, 1, true, false, 0.0f);

    // For verification, we'll use a single timestep, single batch
    // Input: [batch=1, seq_len=1, input_size=2]
    std::vector<float> input_data = {0.5f, -0.5f};
    Tensor input({1, 1, 2}, input_data.data(), DataType::Float32);

    Tensor output = lstm.Forward(input);

    // Output shape: [1, 1, 2]
    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 2}));

    // The output should be bounded by tanh (between -1 and 1)
    // since output = o_t * tanh(c_t) and o_t is sigmoid (0-1)
    const float* out_data = output.Data<float>();
    REQUIRE(out_data[0] >= -1.0f);
    REQUIRE(out_data[0] <= 1.0f);
    REQUIRE(out_data[1] >= -1.0f);
    REQUIRE(out_data[1] <= 1.0f);
}

TEST_CASE("LSTMLayer - Matches one-step gate equation", "[lstm][forward][reference]") {
    LSTMLayer lstm(1, 1, 1, true, false, 0.0f);
    lstm.SetParameters(LstmOneUnitParams(1.0f));

    std::vector<float> input_data = {0.5f};
    Tensor input({1, 1, 1}, input_data.data(), DataType::Float32);

    Tensor output = lstm.Forward(input);
    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 1}));
    REQUIRE_THAT(output.Data<float>()[0], WithinAbs(LstmOneStepRef(0.5f, 1.0f), 1e-5f));
}

TEST_CASE("BiLSTMLayer - Concatenates forward and reverse reference outputs", "[lstm][bidirectional][reference]") {
    LSTMLayer lstm(1, 1, 1, true, true, 0.0f);
    auto params = LstmOneUnitParams(1.0f);
    params["layer0_W_ih_reverse"] = FilledTensor({4, 1}, 0.5f);
    params["layer0_W_hh_reverse"] = FilledTensor({4, 1}, 0.0f);
    params["layer0_b_ih_reverse"] = FilledTensor({4}, 0.0f);
    params["layer0_b_hh_reverse"] = FilledTensor({4}, 0.0f);
    lstm.SetParameters(params);

    std::vector<float> input_data = {0.5f};
    Tensor input({1, 1, 1}, input_data.data(), DataType::Float32);

    Tensor output = lstm.Forward(input);
    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 2}));
    REQUIRE_THAT(output.Data<float>()[0], WithinAbs(LstmOneStepRef(0.5f, 1.0f), 1e-5f));
    REQUIRE_THAT(output.Data<float>()[1], WithinAbs(LstmOneStepRef(0.5f, 0.5f), 1e-5f));
}


TEST_CASE("LSTMModule split bidirectional path matches the bidirectional reference forward and checks numerically",
          "[lstm][bidirectional][module]") {
    // Forward parity: the split path with weights mapped onto an LSTMLayer
    // constructed bidirectional must give the same [batch, seq, 2H] output.
    LSTMModule module(3, 4, 1, /*bidirectional=*/true, /*return_sequences=*/true);
    const auto module_params = module.GetParameters();
    REQUIRE(module_params.count("layer0.forward.W_ih") == 1);
    REQUIRE(module_params.count("layer0.reverse.W_hh") == 1);

    LSTMLayer reference(3, 4, 1, true, true, 0.0f);
    std::map<std::string, Tensor> mapped;
    for (const char* key : {"W_ih", "W_hh", "b_ih", "b_hh"}) {
        mapped[std::string("layer0_") + key] =
            module_params.at(std::string("layer0.forward.") + key);
        mapped[std::string("layer0_") + key + "_reverse"] =
            module_params.at(std::string("layer0.reverse.") + key);
    }
    reference.SetParameters(mapped);

    Tensor input = Tensor::Random({2, 5, 3});
    const Tensor expected = reference.Forward(input);
    const Tensor actual = module.Forward(input);
    REQUIRE(ShapesEqual(actual.Shape(), {2, 5, 8}));
    REQUIRE(TensorsApproxEqual(actual, expected, 1e-5f));

    // Last-step reduction keeps [batch, 2H].
    LSTMModule last_step(3, 4, 1, true, false);
    REQUIRE(ShapesEqual(last_step.Forward(input).Shape(), {2, 8}));
    REQUIRE(last_step.GetName() == "BiLSTM(3 -> 8, last)");

    // Numerical check of the split-path backward: dL/dx for L = sum(y * U)
    // against central differences on the input.
    Tensor upstream = Tensor::Random({2, 5, 8});
    const Tensor dx = module.Backward(upstream);
    REQUIRE(ShapesEqual(dx.Shape(), {2, 5, 3}));
    const auto loss = [&](const Tensor& x) {
        LSTMModule probe(3, 4, 1, true, true);
        probe.SetParameters(module_params);
        const Tensor y = probe.Forward(x);
        const float* py = y.ReadData<float>();
        const float* pu = upstream.ReadData<float>();
        double total = 0.0;
        for (size_t i = 0; i < y.NumElements(); ++i) total += double(py[i]) * pu[i];
        return total;
    };
    const float* dx_data = dx.ReadData<float>();
    const float eps = 1e-3f;
    for (size_t i : {size_t{0}, size_t{7}, size_t{16}, size_t{29}}) {
        Tensor plus = input.Clone();
        Tensor minus = input.Clone();
        plus.MutableData<float>()[i] += eps;
        minus.MutableData<float>()[i] -= eps;
        const double numeric = (loss(plus) - loss(minus)) / (2.0 * eps);
        REQUIRE_THAT(dx_data[i], WithinAbs(static_cast<float>(numeric), 2e-3f));
    }
    // Gradients exist for both branches.
    const auto grads = module.GetGradients();
    REQUIRE(grads.count("layer0.forward.W_ih") == 1);
    REQUIRE(grads.count("layer0.reverse.W_ih") == 1);
    REQUIRE(grads.at("layer0.reverse.W_ih").NumElements() == 16 * 3);
}

TEST_CASE("LSTMLayer - State persistence", "[lstm][state]") {
    LSTMLayer lstm(4, 8, 1, true, false, 0.0f);

    // First forward pass
    Tensor input1 = Tensor::Random({2, 3, 4});
    lstm.Forward(input1);
    Tensor h1 = lstm.GetHiddenState().Clone();
    Tensor c1 = lstm.GetCellState().Clone();

    // Second forward pass (should use previous state)
    Tensor input2 = Tensor::Random({2, 3, 4});
    lstm.Forward(input2);
    Tensor h2 = lstm.GetHiddenState();
    Tensor c2 = lstm.GetCellState();

    // States should have changed
    REQUIRE_FALSE(TensorsApproxEqual(h1, h2));
    REQUIRE_FALSE(TensorsApproxEqual(c1, c2));

    // Reset state
    lstm.ResetState();

    // Forward pass after reset
    lstm.Forward(input1);
    Tensor h3 = lstm.GetHiddenState();

    // h3 should match h1 (same input, reset state)
    REQUIRE(TensorsApproxEqual(h1, h3, 1e-5f));
}

TEST_CASE("Recurrent layers are stateless per Forward unless an initial state is set",
          "[lstm][gru][state]") {
    // Owner ruling 2026-09-23 (track68): the CPU/AF paths start every
    // Forward from zero, like the native provider and PyTorch. An explicit
    // SetHiddenState applies to the NEXT Forward only.
    const Tensor input = Tensor::Random({2, 3, 4});
    const Tensor smaller = Tensor::Random({1, 3, 4});

    {
        LSTMLayer lstm(4, 8, 1, true, false, 0.0f);
        const Tensor first = lstm.Forward(input);
        const Tensor h_first = lstm.GetHiddenState().Clone();
        const Tensor second = lstm.Forward(input);
        REQUIRE(TensorsApproxEqual(first, second, 1e-6f));
        REQUIRE(TensorsApproxEqual(h_first, lstm.GetHiddenState(), 1e-6f));

        Tensor h0 = Tensor::Ones({1, 2, 8});
        Tensor c0 = Tensor::Ones({1, 2, 8});
        lstm.SetHiddenState(h0);
        lstm.SetCellState(c0);
        const Tensor seeded = lstm.Forward(input);
        REQUIRE_FALSE(TensorsApproxEqual(seeded, first, 1e-6f));
        // One-shot: the following Forward is back to the zero state.
        const Tensor third = lstm.Forward(input);
        REQUIRE(TensorsApproxEqual(third, first, 1e-6f));

        // A smaller final batch must not index the previous batch's state.
        Tensor small_out;
        REQUIRE_NOTHROW(small_out = lstm.Forward(smaller));
        REQUIRE(ShapesEqual(small_out.Shape(), {1, 3, 8}));
        REQUIRE(ShapesEqual(lstm.GetHiddenState().Shape(), {1, 1, 8}));
    }

    {
        GRULayer gru(4, 8, 1, true, false, 0.0f);
        const Tensor first = gru.Forward(input);
        const Tensor second = gru.Forward(input);
        REQUIRE(TensorsApproxEqual(first, second, 1e-6f));

        gru.SetHiddenState(Tensor::Ones({1, 2, 8}));
        const Tensor seeded = gru.Forward(input);
        REQUIRE_FALSE(TensorsApproxEqual(seeded, first, 1e-6f));
        const Tensor third = gru.Forward(input);
        REQUIRE(TensorsApproxEqual(third, first, 1e-6f));

        Tensor small_out;
        REQUIRE_NOTHROW(small_out = gru.Forward(smaller));
        REQUIRE(ShapesEqual(small_out.Shape(), {1, 3, 8}));
        REQUIRE(ShapesEqual(gru.GetHiddenState().Shape(), {1, 1, 8}));
    }
}

TEST_CASE("LSTMLayer - Backward pass runs without error", "[lstm][backward]") {
    LSTMLayer lstm(4, 8, 1, true, false, 0.0f);

    Tensor input = Tensor::Random({2, 5, 4});
    Tensor output = lstm.Forward(input);

    // Gradient has same shape as output
    Tensor grad_output = Tensor::Ones(output.Shape());

    // Backward should not throw
    REQUIRE_NOTHROW(lstm.Backward(grad_output));

    // Check that parameters exist
    auto params = lstm.GetParameters();
    REQUIRE(params.size() > 0);
}

// ============================================================================
// GRU LAYER TESTS
// ============================================================================

TEST_CASE("GRULayer - Output shape", "[gru][shape]") {
    GRULayer gru(10, 20, 1, true, false, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    Tensor output = gru.Forward(input);

    REQUIRE(ShapesEqual(output.Shape(), {4, 5, 20}));
}

TEST_CASE("GRULayer rejects invalid input shape", "[gru][validation]") {
    GRULayer gru(10, 20, 1, true, false, 0.0f);

    REQUIRE_THROWS_AS(gru.Forward(Tensor::Zeros({2, 10})), std::invalid_argument);
    REQUIRE_THROWS_AS(gru.Forward(Tensor::Zeros({2, 3, 9})), std::invalid_argument);
}

TEST_CASE("GRULayer - Bidirectional output shape", "[gru][shape][bidirectional]") {
    GRULayer gru(10, 20, 1, true, true, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    Tensor output = gru.Forward(input);

    REQUIRE(ShapesEqual(output.Shape(), {4, 5, 40}));
}

TEST_CASE("GRULayer - Hidden state shape", "[gru][state]") {
    GRULayer gru(10, 20, 2, true, false, 0.0f);

    Tensor input = Tensor::Random({4, 5, 10});
    gru.Forward(input);

    Tensor h_n = gru.GetHiddenState();

    // h_n shape: [num_layers, batch, hidden_size]
    REQUIRE(ShapesEqual(h_n.Shape(), {2, 4, 20}));
}

TEST_CASE("GRULayer - Simple forward computation", "[gru][forward][computation]") {
    const int input_size = 2;
    const int hidden_size = 2;

    GRULayer gru(input_size, hidden_size, 1, true, false, 0.0f);

    std::vector<float> input_data = {0.5f, -0.5f};
    Tensor input({1, 1, 2}, input_data.data(), DataType::Float32);

    Tensor output = gru.Forward(input);

    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 2}));

    // GRU output is bounded by tanh: h_t = (1-z) * n + z * h_{t-1}
    // where z is sigmoid and n is tanh applied
    const float* out_data = output.Data<float>();
    REQUIRE(out_data[0] >= -1.0f);
    REQUIRE(out_data[0] <= 1.0f);
    REQUIRE(out_data[1] >= -1.0f);
    REQUIRE(out_data[1] <= 1.0f);
}

TEST_CASE("GRULayer - Matches one-step gate equation", "[gru][forward][reference]") {
    GRULayer gru(1, 1, 1, true, false, 0.0f);
    gru.SetParameters(GruOneUnitParams(1.0f));

    std::vector<float> input_data = {0.5f};
    Tensor input({1, 1, 1}, input_data.data(), DataType::Float32);

    Tensor output = gru.Forward(input);
    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 1}));
    REQUIRE_THAT(output.Data<float>()[0], WithinAbs(GruOneStepRef(0.5f, 1.0f), 1e-5f));
}

TEST_CASE("BiGRULayer - Concatenates forward and reverse reference outputs", "[gru][bidirectional][reference]") {
    GRULayer gru(1, 1, 1, true, true, 0.0f);
    auto params = GruOneUnitParams(1.0f);
    params["layer0_W_ih_reverse"] = FilledTensor({3, 1}, 0.5f);
    params["layer0_W_hh_reverse"] = FilledTensor({3, 1}, 0.0f);
    params["layer0_b_ih_reverse"] = FilledTensor({3}, 0.0f);
    params["layer0_b_hh_reverse"] = FilledTensor({3}, 0.0f);
    gru.SetParameters(params);

    std::vector<float> input_data = {0.5f};
    Tensor input({1, 1, 1}, input_data.data(), DataType::Float32);

    Tensor output = gru.Forward(input);
    REQUIRE(ShapesEqual(output.Shape(), {1, 1, 2}));
    REQUIRE_THAT(output.Data<float>()[0], WithinAbs(GruOneStepRef(0.5f, 1.0f), 1e-5f));
    REQUIRE_THAT(output.Data<float>()[1], WithinAbs(GruOneStepRef(0.5f, 0.5f), 1e-5f));
}

TEST_CASE("GRULayer - State persistence", "[gru][state]") {
    GRULayer gru(4, 8, 1, true, false, 0.0f);

    Tensor input1 = Tensor::Random({2, 3, 4});
    gru.Forward(input1);
    Tensor h1 = gru.GetHiddenState().Clone();

    Tensor input2 = Tensor::Random({2, 3, 4});
    gru.Forward(input2);
    Tensor h2 = gru.GetHiddenState();

    REQUIRE_FALSE(TensorsApproxEqual(h1, h2));

    gru.ResetState();
    gru.Forward(input1);
    Tensor h3 = gru.GetHiddenState();

    REQUIRE(TensorsApproxEqual(h1, h3, 1e-5f));
}

TEST_CASE("GRULayer - Backward pass runs without error", "[gru][backward]") {
    GRULayer gru(4, 8, 1, true, false, 0.0f);

    Tensor input = Tensor::Random({2, 5, 4});
    Tensor output = gru.Forward(input);

    Tensor grad_output = Tensor::Ones(output.Shape());

    REQUIRE_NOTHROW(gru.Backward(grad_output));

    auto params = gru.GetParameters();
    REQUIRE(params.size() > 0);
}

// ============================================================================
// INTEGRATION TESTS
// ============================================================================

TEST_CASE("Embedding + LSTM integration", "[integration]") {
    // Common NLP pipeline: Embedding -> LSTM
    const int vocab_size = 100;
    const int embed_dim = 16;
    const int hidden_size = 32;

    EmbeddingLayer embed(vocab_size, embed_dim);
    LSTMLayer lstm(embed_dim, hidden_size, 1, true, false, 0.0f);

    // Input: batch of token indices [batch=2, seq_len=10]
    std::vector<int32_t> indices(20);
    for (int i = 0; i < 20; i++) indices[i] = i % vocab_size;

    Tensor input({2, 10}, indices.data(), DataType::Int32);

    // Forward pass
    Tensor embedded = embed.Forward(input);  // [2, 10, 16]
    REQUIRE(ShapesEqual(embedded.Shape(), {2, 10, 16}));

    Tensor lstm_out = lstm.Forward(embedded);  // [2, 10, 32]
    REQUIRE(ShapesEqual(lstm_out.Shape(), {2, 10, 32}));
}

TEST_CASE("Embedding + GRU integration", "[integration]") {
    const int vocab_size = 100;
    const int embed_dim = 16;
    const int hidden_size = 32;

    EmbeddingLayer embed(vocab_size, embed_dim);
    GRULayer gru(embed_dim, hidden_size, 1, true, false, 0.0f);

    std::vector<int32_t> indices(20);
    for (int i = 0; i < 20; i++) indices[i] = i % vocab_size;

    Tensor input({2, 10}, indices.data(), DataType::Int32);

    Tensor embedded = embed.Forward(input);
    REQUIRE(ShapesEqual(embedded.Shape(), {2, 10, 16}));

    Tensor gru_out = gru.Forward(embedded);
    REQUIRE(ShapesEqual(gru_out.Shape(), {2, 10, 32}));
}

TEST_CASE("TransformerDecoderModule preserves sequence shape", "[transformer][decoder][module]") {
    TransformerDecoderModule decoder(2, 1, 4, 0.0f, false);

    float input_values[] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f
    };
    Tensor input({1, 3, 2}, input_values, DataType::Float32);

    Tensor output = decoder.Forward(input);
    REQUIRE(output.Shape() == std::vector<size_t>{1, 3, 2});

    float grad_values[] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f
    };
    Tensor grad_output({1, 3, 2}, grad_values, DataType::Float32);
    Tensor grad_input = decoder.Backward(grad_output);
    REQUIRE(grad_input.Shape() == std::vector<size_t>{1, 3, 2});

    REQUIRE_FALSE(decoder.GetParameters().empty());
    REQUIRE(decoder.GetName().find("TransformerDecoder") != std::string::npos);
}

TEST_CASE("TransformerDecoderLayer single-input path does not use cross attention",
          "[transformer][decoder][causal]") {
    TransformerDecoderLayer baseline(2, 1, 4, 0.0f, false);
    TransformerDecoderLayer mutated(2, 1, 4, 0.0f, false);
    auto params = baseline.GetParameters();
    mutated.SetParameters(params);

    for (auto& [name, tensor] : params) {
        if (name.find("cross_attn.") != 0) {
            continue;
        }
        float* data = tensor.Data<float>();
        for (size_t i = 0; i < tensor.NumElements(); ++i) {
            data[i] = 17.0f;
        }
    }
    mutated.SetParameters(params);

    float input_values[] = {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f
    };
    Tensor input({1, 3, 2}, input_values, DataType::Float32);

    Tensor baseline_out = baseline.Forward(input);
    Tensor mutated_out = mutated.Forward(input);
    REQUIRE(TensorsApproxEqual(baseline_out, mutated_out, 1e-5f));
}

TEST_CASE("PositionalEncodingModule adds sinusoidal sequence positions",
          "[language_model][positional_encoding]") {
    PositionalEncodingModule pos(4, 3);
    Tensor input = Tensor::Zeros({1, 2, 4});

    Tensor output = pos.Forward(input);
    REQUIRE(output.Shape() == std::vector<size_t>{1, 2, 4});
    const float* data = output.Data<float>();
    REQUIRE(data[0] == Catch::Approx(0.0f).margin(1e-6f));
    REQUIRE(data[1] == Catch::Approx(1.0f).margin(1e-6f));
    REQUIRE(data[2] == Catch::Approx(0.0f).margin(1e-6f));
    REQUIRE(data[3] == Catch::Approx(1.0f).margin(1e-6f));
    REQUIRE(data[4] == Catch::Approx(std::sin(1.0)).margin(1e-6f));
    REQUIRE(data[5] == Catch::Approx(std::cos(1.0)).margin(1e-6f));
    REQUIRE(data[6] == Catch::Approx(std::sin(0.01)).margin(1e-6f));
    REQUIRE(data[7] == Catch::Approx(std::cos(0.01)).margin(1e-6f));

    Tensor grad = pos.Backward(output);
    REQUIRE(TensorsApproxEqual(grad, output));
}

TEST_CASE("Minimal causal LM module stack produces token logits and gradients",
          "[language_model][transformer][decoder]") {
    SequentialModel model;
    model.Add<EmbeddingModule>(5, 2, 0);
    model.Add<PositionalEncodingModule>(2, 3);
    model.Add<TransformerDecoderModule>(2, 1, 4, 0.0f, false);
    model.Add<TimeDistributedDenseModule>(2, 5, true);

    int64_t token_values[] = {1, 2, 3};
    Tensor input_ids({1, 3}, token_values, DataType::Int64);

    Tensor logits = model.Forward(input_ids);
    REQUIRE(logits.Shape() == std::vector<size_t>{1, 3, 5});

    int64_t target_values[] = {2, 3, -100};
    Tensor target_ids({1, 3}, target_values, DataType::Int64);
    CrossEntropyLoss loss(Reduction::Mean, -100);

    Tensor loss_value = loss.Forward(logits, target_ids);
    REQUIRE(std::isfinite(loss_value.Data<float>()[0]));

    Tensor grad_logits = loss.Backward(logits, target_ids);
    REQUIRE(grad_logits.Shape() == std::vector<size_t>{1, 3, 5});

    (void)model.Backward(grad_logits);
    REQUIRE_FALSE(model.GetParameters().empty());
    REQUIRE_FALSE(model.GetGradients().empty());
}

TEST_CASE("Minimal causal LM stack supports toy next-token training step",
          "[language_model][transformer][decoder][training]") {
    SequentialModel model;
    model.Add<EmbeddingModule>(3, 4, 0);
    model.Add<PositionalEncodingModule>(4, 3);
    model.Add<TransformerDecoderModule>(4, 1, 8, 0.0f, false);
    model.Add<TimeDistributedDenseModule>(4, 3, true);

    int64_t token_values[] = {0, 1, 2};
    Tensor input_ids({1, 3}, token_values, DataType::Int64);

    int64_t target_values[] = {1, 2, 0};
    Tensor target_ids({1, 3}, target_values, DataType::Int64);

    CrossEntropyLoss loss(Reduction::Mean, -100);
    SGDOptimizer optimizer(0.05);

    Tensor initial_loss = loss.Forward(model.Forward(input_ids), target_ids);
    REQUIRE(std::isfinite(initial_loss.Data<float>()[0]));

    for (int step = 0; step < 50; ++step) {
        Tensor logits = model.Forward(input_ids);
        Tensor loss_value = loss.Forward(logits, target_ids);
        REQUIRE(std::isfinite(loss_value.Data<float>()[0]));
        Tensor grad_logits = loss.Backward(logits, target_ids);
        (void)model.Backward(grad_logits);
        model.UpdateParameters(&optimizer);
    }

    Tensor final_loss = loss.Forward(model.Forward(input_ids), target_ids);
    REQUIRE(std::isfinite(final_loss.Data<float>()[0]));
    REQUIRE_FALSE(model.GetParameters().empty());
    REQUIRE_FALSE(model.GetGradients().empty());
}

// ============================================================================
// DETERMINISM TESTS
// ============================================================================

TEST_CASE("LSTM - Deterministic with same input", "[lstm][determinism]") {
    LSTMLayer lstm1(8, 16, 1, true, false, 0.0f);

    // Get parameters from lstm1
    auto params = lstm1.GetParameters();

    // Create lstm2 with same parameters
    LSTMLayer lstm2(8, 16, 1, true, false, 0.0f);
    lstm2.SetParameters(params);

    // Same input - create deterministic input
    std::vector<float> input_data(2 * 5 * 8, 0.5f);
    Tensor input({2, 5, 8}, input_data.data(), DataType::Float32);

    lstm1.ResetState();
    lstm2.ResetState();

    Tensor out1 = lstm1.Forward(input);
    Tensor out2 = lstm2.Forward(input);

    REQUIRE(TensorsApproxEqual(out1, out2, 1e-5f));
}

TEST_CASE("GRU - Deterministic with same input", "[gru][determinism]") {
    GRULayer gru1(8, 16, 1, true, false, 0.0f);

    auto params = gru1.GetParameters();

    GRULayer gru2(8, 16, 1, true, false, 0.0f);
    gru2.SetParameters(params);

    std::vector<float> input_data(2 * 5 * 8, 0.5f);
    Tensor input({2, 5, 8}, input_data.data(), DataType::Float32);

    gru1.ResetState();
    gru2.ResetState();

    Tensor out1 = gru1.Forward(input);
    Tensor out2 = gru2.Forward(input);

    REQUIRE(TensorsApproxEqual(out1, out2, 1e-5f));
}

TEST_CASE("Tied projection checks the saved forward and expanded logits", "[embedding][tied]") {
    EmbeddingModule embedding(3, 2);
    TiedOutputProjectionModule head(embedding, true);
    const Tensor input = Tensor::Zeros({1, 2, 2});
    const Tensor dy = Tensor::Zeros({1, 2, 3});
    REQUIRE_THROWS_AS(head.Backward(dy), std::runtime_error);
    head.Forward(input);
    REQUIRE_THROWS_AS(head.Backward(Tensor::Zeros({1, 2, 3}, DataType::Int32)), std::runtime_error);
    REQUIRE_THROWS_AS(head.Backward(Tensor::Zeros({2, 1, 3})), std::runtime_error);
    REQUIRE_THROWS_AS(head.Forward(Tensor::Zeros({1, 2, 3})), std::runtime_error);
    REQUIRE_THROWS_AS(head.Backward(dy), std::runtime_error);
    head.Forward(input);
    REQUIRE_THROWS_AS(head.SetParameters({{"bias", Tensor::Zeros({3}, DataType::Int32)}}), std::invalid_argument);
    head.SetParameters({{"bias", Tensor::Zeros({3})}});
    REQUIRE_THROWS_AS(head.Backward(dy), std::runtime_error);

    // Both operands are small. Their product would contain 2^31 logits.
    EmbeddingModule wide(65536, 1);
    TiedOutputProjectionModule expanded(wide);
    REQUIRE_THROWS_AS(expanded.Forward(Tensor::Zeros({1, 32768, 1})), std::invalid_argument);
}

TEST_CASE("Tied projection shares one table gradient and preserves frozen input gradients", "[embedding][tied]") {
    const float weights[] = {1, 0, 0, 2, 1, -1};
    const int32_t ids[] = {0, 1};
    const float upstream[] = {1, 2, 3, 4, 5, 6};
    const Tensor tokens({1, 2}, ids, DataType::Int32);
    const Tensor dy({1, 2, 3}, upstream, DataType::Float32);
    const auto check = [](const Tensor& value, const std::vector<float>& expected) {
        REQUIRE(value.NumElements() == expected.size());
        const float* data = value.ReadData<float>();
        for (size_t i = 0; i < expected.size(); ++i) REQUIRE(data[i] == expected[i]);
    };
    for (bool frozen : {false, true}) {
        CAPTURE(frozen);
        EmbeddingModule embedding(3, 2);
        embedding.LoadPretrainedWeights(Tensor({3, 2}, weights, DataType::Float32), frozen);
        TiedOutputProjectionModule head(embedding, true);
        const Tensor logits = head.Forward(embedding.Forward(tokens));
        check(logits, {1, 0, 1, 0, 4, -2});
        for (int pass = 0; pass < 2; ++pass) {
            const Tensor dx = head.Backward(dy);
            check(dx, {4, 1, 10, 4});
            check(head.GetGradients().at("bias"), {5, 7, 9});
            embedding.Backward(dx);
            if (frozen) {
                check(embedding.GetGradients().at("weight"), {0, 0, 0, 0, 0, 0});
            } else {
                // dY^T X + the two gathered rows' dX. Each pass consumes the projection contribution once.
                check(embedding.GetGradients().at("weight"), {5, 9, 12, 14, 3, 12});
            }
        }
    }
}
