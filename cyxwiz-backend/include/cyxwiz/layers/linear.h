// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "layer_base.h"
#include "linear_sparse_csr.h"
#include "../tensor.h"
#include "../api_export.h"
#include <map>
#include <memory>
#include <string>

namespace cyxwiz {

/**
 * @brief Linear (fully-connected / dense) layer
 *
 * Performs: output = input @ weight^T + bias
 *
 * Parameters:
 *   - weight: shape [out_features, in_features]
 *   - bias: shape [out_features] (optional)
 *
 * Input: [batch_size, in_features] or [in_features]
 * Output: [batch_size, out_features] or [out_features]
 */
class CYXWIZ_API LinearLayer : public Layer {
public:
    /**
     * @brief Construct a Linear layer
     * @param in_features Number of input features
     * @param out_features Number of output features
     * @param use_bias Whether to include bias term (default: true)
     */
    LinearLayer(size_t in_features, size_t out_features, bool use_bias = true);

    ~LinearLayer() override = default;

    /**
     * @brief Forward pass
     * @param input Input tensor [batch, in_features] or [in_features]
     * @return Output tensor [batch, out_features] or [out_features]
     */
    Tensor Forward(const Tensor& input) override;

    /**
     * Project a host CSR batch without materializing a dense input Tensor.
     * Output remains a normal dense Tensor for downstream modules.
     */
    Tensor ForwardSparseCsr(const LinearSparseCsrBatchView& input);

    /**
     * @brief Backward pass (compute gradients)
     * @param grad_output Gradient from next layer
     * @return Gradient w.r.t input
     *
     * Also computes and stores gradients for weight and bias
     */
    Tensor Backward(const Tensor& grad_output) override;

    /**
     * @brief Token-wise projection of [batch, seq, in] -> [batch, seq, out]
     * without layout copies (TOFIX118 P8): the semantic 3D array is already a
     * [batch*seq, in] matrix in memory, so the multiplies run in place.
     * Same parameters and gradients as Forward/Backward on the flattened
     * input.
     */
    Tensor ForwardSequence(const Tensor& input);
    Tensor BackwardSequence(const Tensor& grad_output);

    /**
     * Compute weight/bias gradients from the CSR input used for the matching
     * forward pass. No dense input gradient is produced because this method is
     * valid only at the first model layer.
     */
    void BackwardSparseCsr(const LinearSparseCsrBatchView& input,
                           const Tensor& grad_output);

    /**
     * @brief Get layer parameters
     * @return Map of parameter name -> tensor
     */
    std::map<std::string, Tensor> GetParameters() override;

    /**
     * @brief Set layer parameters
     * @param params Map of parameter name -> tensor
     */
    void SetParameters(const std::map<std::string, Tensor>& params) override;

    /**
     * @brief Get parameter gradients
     * @return Map of parameter name -> gradient tensor
     */
    std::map<std::string, Tensor> GetGradients();

    /**
     * @brief Set the gradients a backward computed elsewhere (the fused
     * kernels of a chain of Dense layers, FusedMlp::BackwardIntoLayers), as
     * Backward leaves them: GetGradients reports them.
     * @param weight_grad [out_features, in_features]
     * @param bias_grad [out_features]; ignored without a bias
     */
    void SetGradients(Tensor weight_grad, Tensor bias_grad);

    // Lets go of the last Backward's gradients once their owner has used them
    // (GetGradients then gives zeros); the next Backward makes new ones.
    void ReleaseGradients() { weight_grad_ = bias_grad_ = Tensor(); }

    /**
     * @brief Initialize weights using Xavier/Glorot initialization
     */
    void InitializeWeights();

    // Accessors
    size_t GetInFeatures() const { return in_features_; }
    size_t GetOutFeatures() const { return out_features_; }
    bool HasBias() const { return use_bias_; }

private:
    size_t in_features_;
    size_t out_features_;
    bool use_bias_;

    // Parameters
    Tensor weight_;  // [out_features, in_features]
    Tensor bias_;    // [out_features]

    // Gradients (computed during backward pass)
    Tensor weight_grad_;  // [out_features, in_features]
    Tensor bias_grad_;    // [out_features]

    // Cache for backward pass
    Tensor input_cache_;  // Cached input from forward pass

    // The forward's device CSR batch, which the backward of the same batch
    // reuses: one upload of the batch per step, not two (ORA-32).
    struct SparseCsrDevice;
    std::shared_ptr<SparseCsrDevice> sparse_device_;
    // The forward uploads its batch (fresh: a batcher may refill the same
    // buffers); the backward reuses that upload when it is the same view.
    SparseCsrDevice& SparseCsrFor(const LinearSparseCsrBatchView& input, bool reuse);
};

/**
 * @brief Dense layer that scores by angle: output c = scale * cos(x, w_c)
 *
 * Rows and class weights are divided by their lengths before the product, so
 * an output says how near a row points to a class, from -scale to scale, and
 * not how long either is: the classifier of the margin losses (AngularMarginLoss
 * takes its output as it is) and of face and speaker embeddings. No bias. The
 * scale is a setting, not a weight: cosines alone, between -1 and 1, cannot make
 * a softmax sure of one class among many.
 *
 * Length rule: v / max(|v|, kNormFloor), which is
 * torch.nn.functional.normalize(v, eps=1e-6), for the rows and for the class
 * weights. A zero vector gives 0 for every class; below the floor the gradient
 * is that of v / kNormFloor. torch's own default, 1e-12, is not used: a zero
 * row's gradient would be 1e12 times the others', which is finite and still
 * ends the training.
 *
 * Parameter: weight [classes, in_features], made as LinearLayer's.
 *
 * Input: [batch, in_features] or [batch, steps, in_features]
 * Output: the same with `classes` as its last size
 */
class CYXWIZ_API CosineDenseLayer : public Layer {
public:
    // The shortest length a vector is divided by.
    static constexpr float kNormFloor = 1e-6f;

    // Throws std::invalid_argument for a scale that is not a finite value above 0.
    CosineDenseLayer(size_t in_features, size_t classes, float scale = 30.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return {{"weight", weight_}}; }
    // Throws std::invalid_argument for a weight of another shape.
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() { return {{"weight", weight_grad_}}; }
    // Lets go of the last Backward's gradients (GetGradients then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients() { weight_grad_ = Tensor(); }
    std::string GetName() const override;

    size_t InFeatures() const { return in_features_; }
    size_t Classes() const { return classes_; }
    float Scale() const { return scale_; }

private:
    size_t in_features_;
    size_t classes_;
    float scale_;
    Tensor weight_;       // [classes, in_features]
    Tensor weight_grad_;  // [classes, in_features]
};

/**
 * @brief A [rows, cols] weight with orthonormal rows or columns, times gain
 *
 * torch.nn.init.orthogonal_: QR of a standard-normal matrix (the taller way
 * round), Q's columns signed by R's diagonal. Draws from the current
 * ArrayFire random engine, so SeedCurrentArrayFireRandomEngine repeats it.
 */
CYXWIZ_API Tensor OrthogonalWeights(size_t rows, size_t cols, float gain);

} // namespace cyxwiz
