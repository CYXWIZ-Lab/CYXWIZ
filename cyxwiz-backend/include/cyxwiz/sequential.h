// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include "tensor.h"
#include "layer.h"
#include "sequence_lengths.h"
#include "model_cost.h"
#include "activation.h"
#include "optimizer.h"
#include "layers/linear.h"
#include "layers/convolution.h"
#include "layers/pooling.h"
#include "layers/upsampling.h"
#include "layers/normalization.h"
#include "layers/attention.h"
#include "layers/transformer.h"
#include "activations/relu.h"
#include "activations/sigmoid.h"
#include "activations/tanh.h"
#include <cstdint>
#include <set>
#include <vector>
#include <memory>
#include <string>
#include <variant>
#include <functional>

namespace cyxwiz {

// What a stored value of a model is to training (SequentialModel::GetState).
enum class ModelStateRole {
    Trainable,  // has a gradient; the optimizer updates it
    Statistic,  // changes in training without a gradient (Module::GetStateNames)
    Frozen      // belongs to a layer that is not trainable
};

struct ModelStateEntry {
    std::string name;  // "layer<i>.<parameter>", as in GetParameters
    Tensor value;
    ModelStateRole role = ModelStateRole::Trainable;
};

/**
 * @brief Module types that can be added to a SequentialModel
 */
enum class ModuleType {
    Linear,
    ReLU,
    Sigmoid,
    Tanh,
    Softmax,
    Dropout,
    BatchNorm,
    Flatten,
    LeakyReLU,
    ELU,
    GELU,
    Swish,
    Mish,
    Embedding,
    PositionalEncoding,
    TransformerEncoder,
    TransformerDecoder,
    LayerNorm,
    MultiHeadAttention,
    Hardswish,
    Hardsigmoid,
    ReLU6
};

enum class TensorUnaryOp {
    Abs,
    Exp,
    Log,
    Sqrt,
    Sign,
    Pow,
    Clip
};

enum class TensorReductionOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
    Var,
    Std
};

enum class TensorShapeOp {
    BroadcastTo,
    Expand,
    IndexSelect
};

enum class TensorMaskOp {
    CompareGreater,
    CompareGreaterEqual,
    CompareLess,
    CompareLessEqual,
    CompareEqual,
    CompareNotEqual,
    LogicalNot
};

/**
 * @brief Canonical model-facing training unit.
 *
 * Modules are the objects owned by SequentialModel. They provide the stable
 * runtime contract for forward/backward execution, parameter and gradient
 * collection, freezing, training/eval mode, and serialization metadata. A
 * module may wrap a lower-level Layer primitive, but model builders and graph
 * training paths should target Module/SequentialModel rather than direct Layer
 * ownership.
 */
class CYXWIZ_API Module {
public:
    virtual ~Module() = default;

    /**
     * @brief Forward pass
     * @param input Input tensor
     * @return Output tensor
     */
    virtual Tensor Forward(const Tensor& input) = 0;

    /**
     * @brief Backward pass
     * @param grad_output Gradient from next layer
     * @return Gradient w.r.t input
     */
    virtual Tensor Backward(const Tensor& grad_output) = 0;

    /**
     * @brief Get trainable parameters
     * @return Map of parameter name -> tensor (empty if no parameters)
     */
    virtual std::map<std::string, Tensor> GetParameters() { return {}; }

    /**
     * @brief Set trainable parameters
     * @param params Map of parameter name -> tensor
     */
    virtual void SetParameters(const std::map<std::string, Tensor>& /*params*/) {}

    /**
     * @brief Get parameter gradients
     * @return Map of parameter name -> gradient tensor (empty if no parameters)
     */
    virtual std::map<std::string, Tensor> GetGradients() { return {}; }

    /**
     * @brief Let go of the gradients of the last Backward
     *
     * Called once their reader has taken them, so that the device holds one
     * layer's gradients at a time and not the whole model's: a batch worked
     * through in pieces adds each layer's to a sum right after its Backward.
     * Until the next Backward, which makes them anew, GetGradients has nothing
     * to give: its tensors may be missing, empty or zero. Nothing else changes,
     * neither the parameters nor what Forward kept for Backward.
     *
     * A module that keeps its gradients in members drops them here; one that
     * wraps another module calls that module's. The default does nothing: the
     * module still trains, and holds its gradients until the next Backward.
     */
    virtual void ReleaseGradients() {}

    /**
     * @brief Check if module has trainable parameters
     */
    virtual bool HasParameters() const { return false; }

    /**
     * @brief Get module name for debugging
     */
    virtual std::string GetName() const = 0;

    /**
     * @brief Set training mode (affects Dropout, BatchNorm)
     */
    virtual void SetTraining(bool training) { is_training_ = training; }

    bool IsTraining() const { return is_training_; }

    /**
     * @brief Set trainable state for transfer learning
     * @param trainable If false, parameters won't be updated during training
     */
    void SetTrainable(bool trainable) { trainable_ = trainable; }

    /**
     * @brief Check if module is trainable
     */
    bool IsTrainable() const { return trainable_; }

    /**
     * @brief Freeze the module (disable parameter updates)
     */
    void Freeze() { trainable_ = false; }

    /**
     * @brief Unfreeze the module (enable parameter updates)
     */
    void Unfreeze() { trainable_ = true; }

    // Incremental (KV-cached) decoding for causal language models. A module
    // is PositionWise when each output position depends only on the same input
    // position (embeddings, norms over features, dense layers, activations):
    // it can process just the new tokens with Forward. Stateful modules keep
    // per-sequence state (attention key/value caches, position offsets) and
    // implement ForwardIncremental. Unsupported modules make the model fall
    // back to full recomputation.
    enum class IncrementalDecoding { Unsupported, PositionWise, Stateful };
    virtual IncrementalDecoding GetIncrementalDecoding() const { return IncrementalDecoding::Unsupported; }
    // input holds positions [position_offset, position_offset + seq_len).
    virtual Tensor ForwardIncremental(const Tensor& input, size_t /*position_offset*/) { return Forward(input); }
    virtual void ResetIncrementalState() {}

    // Modules with several inputs (Cross Attention). The graph runtime passes
    // one tensor per input pin, in pin order, and gets one gradient per input
    // pin back. A single-input module keeps the defaults.
    virtual size_t InputCount() const { return 1; }
    virtual Tensor ForwardInputs(const std::vector<Tensor>& inputs) { return Forward(inputs.at(0)); }
    virtual std::vector<Tensor> BackwardInputs(const Tensor& grad_output) { return {Backward(grad_output)}; }

    // The names among GetParameters() that are state the module keeps, not
    // trained (torch buffers, such as BatchNorm's running statistics): they
    // have no gradient and the optimizer leaves them; checkpoints save them
    // with the weights.
    virtual std::vector<std::string> GetStateNames() const { return {}; }

    // For memory estimates: the elements the module keeps from one training
    // step to the next beyond its output, per sample of sample_input_shape (no
    // batch axis): what its forward caches for the backward pass, such as
    // attention weights or a recurrent layer's per-step gates, and what its
    // backward leaves. 0 when the output, and the input the previous module
    // already holds, are all it keeps.
    virtual size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
        (void)sample_input_shape;
        return 0;
    }
    // For memory estimates: the elements the module's backward pass holds at
    // once while it runs beyond what it keeps and the gradients of its output
    // and input (a convolution's unfolded input columns and their gradient),
    // per sample; freed when it returns, so only the largest over the model
    // counts. A forward pass that holds more counts here instead, less one
    // output and one input: attention makes its new caches beside the last
    // step's. 0 when neither needs more.
    virtual size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
        (void)sample_input_shape;
        return 0;
    }

protected:
    bool is_training_ = true;
    bool trainable_ = true;  // For transfer learning - frozen layers won't update
    Tensor input_cache_;  // Cached input for backward pass
};

/**
 * @brief SequentialModel adapter for Conv1DLayer ([L,C,N] -> [L_out,F,N],
 * torch Conv1d with dilation and groups; BatchFirst: [N,L,C] -> [N,L_out,F]).
 *
 * Reads a padded batch's lengths, one-shot, through the windows before it
 * (WindowedSequenceLengthReader).
 */
class CYXWIZ_API Conv1DModule : public Module, public WindowedSequenceLengthReader {
public:
    Conv1DModule(int in_channels, int out_channels, int kernel_size,
                 int stride = 1, int padding = 0, int dilation = 1,
                 bool use_bias = true, int groups = 1,
                 SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<Conv1DLayer> layer_;
    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int dilation_;
    bool use_bias_;
    int groups_;
};

/**
 * @brief SequentialModel ownership adapter for the legacy Conv2D primitive.
 *
 * Preserves the existing `[H,W,C,N]` Tensor contract and convolution math.
 * The node remains blocked in Studio until that primitive has an
 * ArrayFire-first forward/backward implementation and the full Part F gates.
 */
class CYXWIZ_API Conv2DModule : public Module {
public:
    Conv2DModule(int in_channels, int out_channels, int kernel_size,
                 int stride = 1, int padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<Conv2DLayer> layer_;
    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    bool use_bias_;
};

/**
 * @brief SequentialModel adapter for DepthwiseConv2DLayer ([H,W,C,N] ->
 * [out_h,out_w,C*M,N], torch Conv2d groups=C).
 */
class CYXWIZ_API DepthwiseConv2DModule : public Module {
public:
    DepthwiseConv2DModule(int channels, int depth_multiplier, int kernel_size,
                          int stride = 1, int padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<DepthwiseConv2DLayer> layer_;
    int channels_;
    int multiplier_;
    int kernel_size_;
    int stride_;
    int padding_;
};

/**
 * @brief SequentialModel ownership adapter for ConvTranspose2DLayer.
 *
 * Preserves the existing `[H,W,C,N]` Tensor contract and native formulas.
 * Studio remains blocked until the primitive is ArrayFire-first and has the
 * complete Part F numerical, residency, fallback, and ModelBuilder evidence.
 */
class CYXWIZ_API ConvTranspose2DModule : public Module {
public:
    ConvTranspose2DModule(int in_channels, int out_channels, int kernel_size,
                          int stride = 1, int padding = 0,
                          int output_padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<ConvTranspose2DLayer> layer_;
    int in_channels_;
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int output_padding_;
    bool use_bias_;
};

/**
 * @brief 3-D convolution on rows (TOFIX140 Group C), torch.nn.Conv3d.
 *
 * Rows [N, C*D*H*W] in torch's channel-major order (x.view(N, C, D, H, W))
 * -> rows [N, F*D'*H'*W'] (torch Conv3d(...)(x).flatten(1)), with
 * D' = (D + 2p - k) / s + 1 (and H', W' alike). `weight` is [F, C*k*k*k],
 * torch's weight.flatten(1); `bias` is [F]. ArrayFire path: the column
 * matrix is one sparse gather (built once for the sample shape) times the
 * input, the convolution one matmul; backward is the transposed gather, so
 * nothing leaves the device. There is no second CPU implementation: the CPU
 * is ArrayFire's CPU backend.
 */
class CYXWIZ_API Conv3DModule : public Module {
public:
    Conv3DModule(size_t depth, size_t height, size_t width, size_t in_channels, size_t filters,
                 int kernel_size, int stride = 1, int padding = 0, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

    // The [D', H', W', F] sample each output row holds.
    std::vector<size_t> OutputSample() const { return {out_depth_, out_height_, out_width_, filters_}; }

private:
    struct DeviceGather;

    size_t depth_, height_, width_, in_channels_, filters_;
    int kernel_size_, stride_, padding_;
    bool use_bias_;
    size_t out_depth_ = 0, out_height_ = 0, out_width_ = 0;
    size_t column_size_ = 0;  // C*k^3: one patch
    size_t patches_ = 0;      // D'*H'*W'
    std::shared_ptr<DeviceGather> device_;
    Tensor weight_, bias_, grad_weight_, grad_bias_;
    Tensor input_;
    bool has_forward_ = false;
};

/**
 * @brief Parameter-free SequentialModel adapter for Upsample2DLayer.
 *
 * Nearest/bilinear execution is ArrayFire-first with observed native fallback.
 * Studio still requires spatial batch-layout and saved-graph integration.
 */
class CYXWIZ_API Upsample2DModule : public Module {
public:
    explicit Upsample2DModule(
        int scale_factor = 2,
        UpsampleMode mode = UpsampleMode::Nearest);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<Upsample2DLayer> layer_;
    int scale_factor_;
    UpsampleMode mode_;
};

/**
 * @brief Parameter-free SequentialModel adapter for PixelShuffleLayer.
 *
 * Depth-to-space execution is ArrayFire-first with observed native fallback.
 * Studio still requires spatial batch-layout and saved-graph integration.
 */
class CYXWIZ_API PixelShuffleModule : public Module {
public:
    explicit PixelShuffleModule(int upscale_factor);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<PixelShuffleLayer> layer_;
    int upscale_factor_;
};

/**
 * @brief Parameter-free SequentialModel adapter for MaxPool2DLayer.
 *
 * Studio remains blocked until the current ArrayFire/native fallback path has
 * complete numerical, padding, residency, and strict-fallback evidence.
 */
class CYXWIZ_API MaxPool2DModule : public Module {
public:
    MaxPool2DModule(int pool_size, int stride = -1, int padding = 0);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<MaxPool2DLayer> layer_;
    int pool_size_;
    int stride_;
    int padding_;
};

/**
 * @brief Parameter-free SequentialModel adapter for AvgPool2DLayer.
 *
 * Studio remains blocked until the current ArrayFire/native fallback path has
 * complete numerical, padding, residency, and strict-fallback evidence.
 */
class CYXWIZ_API AvgPool2DModule : public Module {
public:
    AvgPool2DModule(int pool_size, int stride = -1, int padding = 0);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<AvgPool2DLayer> layer_;
    int pool_size_;
    int stride_;
    int padding_;
};

/**
 * @brief Parameter-free SequentialModel adapters for MaxPool1DLayer and
 * AvgPool1DLayer ([L,C,N] -> [L_out,C,N], torch MaxPool1d / AvgPool1d;
 * BatchFirst: [N,L,C] -> [N,L_out,C]). They read a padded batch's lengths as
 * Conv1DModule does.
 */
class CYXWIZ_API MaxPool1DModule : public Module, public WindowedSequenceLengthReader {
public:
    MaxPool1DModule(int pool_size, int stride = -1, int padding = 0,
                    SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<MaxPool1DLayer> layer_;
};

class CYXWIZ_API AvgPool1DModule : public Module, public WindowedSequenceLengthReader {
public:
    AvgPool1DModule(int pool_size, int stride = -1, int padding = 0,
                    SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<AvgPool1DLayer> layer_;
};

/**
 * @brief Parameter-free SequentialModel adapter for GlobalAvgPool2DLayer:
 * [H,W,C,N] in, [N,C] rows out (torch adaptive_avg_pool2d(x, 1).flatten(1)),
 * so it ends a spatial section the way Flatten does.
 */
class CYXWIZ_API GlobalAvgPool2DModule : public Module {
public:
    GlobalAvgPool2DModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<GlobalAvgPool2DLayer> layer_;
};

/**
 * @brief Parameter-free SequentialModel adapter for GlobalMaxPool2DLayer:
 * [H,W,C,N] in, [N,C] rows out (torch adaptive_max_pool2d(x, 1).flatten(1)).
 */
class CYXWIZ_API GlobalMaxPool2DModule : public Module {
public:
    GlobalMaxPool2DModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<GlobalMaxPool2DLayer> layer_;
};

/**
 * @brief Parameter-free SequentialModel adapter for SequencePoolLayer: pools a
 * sequence over time into [N,F] rows ([N,2F] for MeanStd), each row over its
 * own steps when the batch's lengths are given before the Forward (one-shot,
 * as the recurrent modules: no other forward inherits them; null: every step
 * is real). Batch-first [N,T,F] (audio frames, token vectors, a recurrent or
 * attention layer's steps) or time-first [T,F,N] (a 1-D convolution's
 * [L,C,N]).
 */
class CYXWIZ_API SequencePoolModule : public Module, public WindowedSequenceLengthReader {
public:
    explicit SequencePoolModule(SequencePoolStatistic statistic,
                                SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst,
                                float std_epsilon = 1e-5f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return layer_->GetName(); }

private:
    std::unique_ptr<SequencePoolLayer> layer_;
};

/**
 * @brief SequentialModel adapter for AttentivePoolLayer: a sequence [N,T,C]
 * (time first: [T,C,N]) to [N,2C] rows, each channel's mean and std over the
 * row's steps, weighted by a small attention layer of its own (attentive
 * statistics pooling, the pooling of ECAPA-TDNN). `context`: a step is weighed
 * against the row's plain mean and std too. Lengths as SequencePoolModule.
 * Parameters: attention_weight [A, C or 3C], attention_bias [A], score_weight
 * [C, A], score_bias [C].
 */
class CYXWIZ_API AttentivePoolModule : public Module, public WindowedSequenceLengthReader {
public:
    explicit AttentivePoolModule(size_t channels, size_t attention_size = 128, bool context = true,
                                 SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst, float std_epsilon = 1e-5f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return layer_->GetParameters(); }
    void SetParameters(const std::map<std::string, Tensor>& params) override { layer_->SetParameters(params); }
    std::map<std::string, Tensor> GetGradients() override { return layer_->GetGradients(); }
    void ReleaseGradients() override { layer_->ReleaseGradients(); }
    bool HasParameters() const override { return true; }
    std::string GetName() const override { return layer_->GetName(); }
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

private:
    std::unique_ptr<AttentivePoolLayer> layer_;
};

/**
 * @brief Parameter-free SequentialModel adapter for AdaptiveAvgPool2DLayer:
 * [H,W,C,N] -> [out_h,out_w,C,N] (torch AdaptiveAvgPool2d).
 */
class CYXWIZ_API AdaptiveAvgPool2DModule : public Module {
public:
    AdaptiveAvgPool2DModule(int out_h, int out_w);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<AdaptiveAvgPool2DLayer> layer_;
    int out_h_;
    int out_w_;
};

/**
 * @brief Wrapper for LinearLayer
 */
class CYXWIZ_API LinearModule : public Module {
public:
    LinearModule(size_t in_features, size_t out_features, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    Tensor ForwardSparseCsr(const LinearSparseCsrBatchView& input);
    void BackwardSparseCsr(const LinearSparseCsrBatchView& input,
                           const Tensor& grad_output);
    // [batch, seq, in] -> [batch, seq, out] without layout copies (LinearLayer).
    Tensor ForwardSequence(const Tensor& input);
    Tensor BackwardSequence(const Tensor& grad_output);
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    // The gradients a backward computed elsewhere (a chain's fused kernels,
    // FusedMlp::BackwardIntoLayers), kept as Backward keeps its own
    // (LinearLayer::SetGradients).
    void SetGradients(Tensor weight_grad, Tensor bias_grad);
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<LinearLayer> layer_;
    size_t in_features_;
    size_t out_features_;
};

/**
 * @brief SequentialModel adapter for CosineDenseLayer: [N,D] or [N,T,D] to
 * scale * cos(x, w_c) for each class c, no bias. AngularMarginLoss takes the
 * output as it is, with the same scale. Parameter: weight [classes, D].
 */
class CYXWIZ_API CosineDenseModule : public Module {
public:
    CosineDenseModule(size_t in_features, size_t classes, float scale = 30.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override { return layer_->GetParameters(); }
    void SetParameters(const std::map<std::string, Tensor>& params) override { layer_->SetParameters(params); }
    std::map<std::string, Tensor> GetGradients() override { return layer_->GetGradients(); }
    void ReleaseGradients() override { layer_->ReleaseGradients(); }
    bool HasParameters() const override { return true; }
    std::string GetName() const override { return layer_->GetName(); }
    float Scale() const { return layer_->Scale(); }
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes: a Dense layer's.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;
    // Backward holds the unit rows and their gradient.
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

private:
    std::unique_ptr<CosineDenseLayer> layer_;
};

/**
 * @brief The choices inside a Squeeze-and-Excitation block. The defaults are
 * the paper's block; MobileNetV3 uses ReLU with a Hardsigmoid gate.
 */
struct SqueezeExcitationOptions {
    ActivationType activation = ActivationType::ReLU;  // between the two Linear layers: ReLU, Hardswish or Swish
    ActivationType gate = ActivationType::Sigmoid;     // the value per channel: Sigmoid or Hardsigmoid
    bool use_bias = true;                              // both Linear layers
};

/**
 * @brief Squeeze-and-Excitation on `[H,W,C,N]` (torchvision.ops.SqueezeExcitation):
 * each channel's mean over the map goes through Linear(C -> squeeze) -
 * activation - Linear(squeeze -> C) - gate, and the map is multiplied by that
 * one value per sample and channel. The output has the input's shape.
 * Parameters: reduce_weight [squeeze, C], expand_weight [C, squeeze] and, with
 * bias, reduce_bias [squeeze], expand_bias [C].
 */
class CYXWIZ_API SqueezeExcitationModule : public Module {
public:
    SqueezeExcitationModule(size_t channels, size_t squeeze_channels, SqueezeExcitationOptions options = {});

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;
    // Backward holds the gate laid over the map and two products of the map's size.
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

protected:
    // Makes gate_, the value per channel, from the squeezed channels [N,C].
    void MakeGate(const Tensor& squeezed);
    // The gradient of the squeezed channels from the gate's [N,C]; the
    // weights' gradients are kept on the way.
    Tensor GateBackward(const Tensor& to_gate);
    size_t Channels() const { return channels_; }

    Tensor gate_;  // [N,C], the last Forward's

private:
    // The gate [N,C] laid over the map's shape [H,W,C,N].
    Tensor Over(const std::vector<size_t>& shape) const;

    std::unique_ptr<GlobalAvgPool2DLayer> pool_;
    std::unique_ptr<LinearModule> reduce_;
    std::unique_ptr<LinearModule> expand_;
    std::unique_ptr<Activation> activation_;
    std::unique_ptr<Activation> gate_activation_;
    size_t channels_;
    size_t squeeze_channels_;
    SqueezeExcitationOptions options_;
    Tensor reduce_out_;  // before the activation
    Tensor expand_out_;  // before the gate
};

/**
 * @brief Squeeze-and-Excitation over time: SqueezeExcitationModule's gate on a
 * sequence [N,T,C] (time first: a 1-D convolution's [T,C,N]). The squeeze is
 * each channel's mean over the row's steps, and every step of the row is
 * multiplied by the row's one value per channel. Reads a padded batch's lengths
 * as SequencePoolModule does: the mean is over the row's own steps, and the
 * padded steps are never read, give 0 and get a gradient of exactly 0.
 * Parameters, options and their defaults are the image module's.
 *
 * A module of its own, not lengths on the image one: the model gives the
 * batch's lengths to every module that is a SequenceLengthReader, and an image
 * has none to read.
 */
class CYXWIZ_API SequenceSqueezeExcitationModule : public SqueezeExcitationModule, public WindowedSequenceLengthReader {
public:
    SequenceSqueezeExcitationModule(size_t channels, size_t squeeze_channels, SqueezeExcitationOptions options = {},
                                    SequenceTimeAxis axis = SequenceTimeAxis::BatchFirst);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    std::unique_ptr<SequencePoolLayer> mean_;
    std::shared_ptr<const SequenceLengths> forward_lengths_;  // the last Forward's, for its Backward
};

/**
 * @brief Wrapper for EmbeddingLayer — token-ID lookup table.
 *
 * Translates [batch, seq_len] integer indices into
 * [batch, seq_len, embedding_dim] dense float vectors. The underlying
 * `cyxwiz::EmbeddingLayer` expects an int32 Tensor, but CyxWiz's training
 * pipeline carries all tensors as float32 (IBatcher contract). This
 * wrapper casts float → int32 on each forward pass so text pipelines can
 * drop an Embedding node between DataLoader and the MLP head without
 * changing the batcher type.
 */
// Applies a Dense projection independently to each timestep:
// [batch, seq_len, in_features] -> [batch, seq_len, out_features].
class CYXWIZ_API TimeDistributedDenseModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    TimeDistributedDenseModule(size_t in_features,
                               size_t out_features,
                               bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    LinearModule linear_;
    size_t in_features_;
    size_t out_features_;
    std::vector<size_t> input_shape_;
};

// Token embedding lookup: [batch, seq_len] -> [batch, seq_len, embedding_dim].
class CYXWIZ_API EmbeddingModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    EmbeddingModule(size_t num_embeddings, size_t embedding_dim,
                    int padding_idx = -1, float max_norm = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    void LoadPretrainedWeights(const Tensor& weights, bool freeze = false);
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    EmbeddingLayer& GetLayer() { return *layer_; }
    size_t NumEmbeddings() const { return num_embeddings_; }
    size_t EmbeddingDim() const { return embedding_dim_; }
    float MaxNorm() const { return max_norm_; }

private:
    std::unique_ptr<EmbeddingLayer> layer_;
    size_t num_embeddings_;
    size_t embedding_dim_;
    int padding_idx_;
    float max_norm_;
};

// Output projection tied to an EmbeddingModule's table (GPT-2 / most small
// LMs): logits[b, s, v] = sum_d h[b, s, d] * E[v, d] (+ bias[v]). The table
// stays owned by the embedding; this module's weight gradient is added to
// the embedding's gradient, so the weights are shared and saved once. The
// embedding module must outlive this module (same SequentialModel).
class CYXWIZ_API TiedOutputProjectionModule : public Module {
public:
    TiedOutputProjectionModule(EmbeddingModule& embedding, bool use_bias = false);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return use_bias_; }
    std::string GetName() const override;
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }

private:
    EmbeddingModule& embedding_;
    bool use_bias_;
    Tensor bias_;
    Tensor grad_bias_;
    Tensor cached_input_;
};

// Focused token-feature fusion for sequence taggers.
// Input is [batch, seq_len, 2] ids: channel 0 = word, channel 1 = POS.
// Output is [batch, seq_len, word_embedding_dim + pos_embedding_dim].
class CYXWIZ_API SequenceFeatureFusionModule : public Module {
public:
    SequenceFeatureFusionModule(size_t word_num_embeddings,
                                size_t word_embedding_dim,
                                size_t pos_num_embeddings,
                                size_t pos_embedding_dim,
                                int word_padding_idx = -1,
                                int pos_padding_idx = -1);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;

    size_t WordNumEmbeddings() const { return word_embedding_.NumEmbeddings(); }
    size_t PosNumEmbeddings() const { return pos_embedding_.NumEmbeddings(); }

private:
    EmbeddingModule word_embedding_;
    EmbeddingModule pos_embedding_;
    size_t word_embedding_dim_;
    size_t pos_embedding_dim_;
    size_t fused_embedding_dim_;
    std::vector<size_t> input_shape_;
};

/**
 * @brief Parameter-free sinusoidal positional encoding.
 *
 * Consumes and returns `[batch, seq_len, d_model]` tensors. Gradients pass
 * through unchanged because the encoding is constant.
 */
class CYXWIZ_API PositionalEncodingModule : public Module {
public:
    explicit PositionalEncodingModule(size_t d_model,
                                      size_t max_sequence_length = 512);
    size_t ModelWidth() const { return d_model_; }
    size_t MaxSequenceLength() const { return max_sequence_length_; }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::Stateful; }
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset) override;

private:
    Tensor ForwardAt(const Tensor& input, size_t position_offset);
    size_t d_model_;
    size_t max_sequence_length_;
};

/**
 * @brief Learned absolute position embeddings (GPT-2): output = input + P[0:seq_len].
 *
 * `weight` is [max_sequence_length, d_model], initialized N(0, 0.02). Consumes
 * and returns `[batch, seq_len, d_model]`; the weight gradient is the batch sum
 * of the output gradient for the used positions (zero for the others).
 */
class CYXWIZ_API LearnedPositionalEmbeddingModule : public Module {
public:
    LearnedPositionalEmbeddingModule(size_t d_model, size_t max_sequence_length = 512);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::Stateful; }
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset) override;

private:
    Tensor ForwardAt(const Tensor& input, size_t position_offset);
    size_t d_model_;
    size_t max_sequence_length_;
    // Both dimensions are bounded by the checked device index range.
    std::int32_t cached_batch_ = 0;
    std::int32_t cached_seq_len_ = 0;
    Tensor weight_;
    Tensor grad_weight_;
};

/**
 * @brief Wrapper for LSTMLayer — recurrent sequence processor.
 *
 * Consumes `[batch, seq_len, input_size]` float tensors and produces
 * either:
 *   - `[batch, hidden_size * num_directions]` when `return_sequences`
 *     is false (default — the "last timestep" reduction every
 *     classification head expects), OR
 *   - `[batch, seq_len, hidden_size * num_directions]` when
 *     `return_sequences` is true (Keras / PyTorch convention; needed
 *     for stacked LSTM / sequence-to-sequence heads).
 *
 * The underlying `cyxwiz::LSTMLayer` always returns the full sequence
 * output; this wrapper slices out the last timestep per-sample when
 * `return_sequences=false` so a Dense classification head can sit
 * directly after the LSTM without an intervening Flatten.
 *
 * For `Backward` with `return_sequences=false`, the incoming
 * `[batch, hidden]` gradient is re-expanded to
 * `[batch, seq_len, hidden]` with zeros everywhere except the last
 * timestep — which is the correct dL/d(full_output) because only the
 * last timestep affected the downstream loss.
 *
 * Given a padded batch's lengths, its layer gives each row PyTorch's packed
 * result, and return_sequences=false reads each row's last real step.
 */
class CYXWIZ_API LSTMModule : public Module, public WindowedSequenceLengthReader {
public:
    // dropout: on every stacked level's output but the last, while training
    // (PyTorch's nn.LSTM dropout); 0 <= dropout < 1.
    LSTMModule(size_t input_size, size_t hidden_size,
               size_t num_layers = 1,
               bool bidirectional = false,
               bool return_sequences = false,
               float dropout = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // The weight gradients its backward pass holds while it sums them over the
    // steps, one level at a time: elements whatever the batch.
    size_t GradientSumElements() const;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    // Batch-first LSTMLayer; a bidirectional one builds its forward and
    // reverse directions on the device. Its layer{L}_X / layer{L}_X_reverse
    // keys appear here as layer{L}.forward.X / layer{L}.reverse.X (saved
    // models depend on these names); unidirectional keys pass through.
    std::unique_ptr<LSTMLayer> layer_;
    size_t input_size_;
    size_t hidden_size_;
    bool bidirectional_;
    bool return_sequences_;
    // Cached full LSTM output shape [batch, seq_len, hidden*dirs] so
    // Backward can re-expand the last-step gradient when
    // return_sequences_ is false.
    std::vector<size_t> last_full_output_shape_;
    // The lengths the last Forward used, for its Backward.
    std::shared_ptr<const SequenceLengths> forward_lengths_;
};

/**
 * @brief Module wrapper around GRULayer.
 *
 * Mirrors LSTMModule: the underlying GRULayer always returns the full
 * sequence output [batch, seq_len, hidden_size * num_directions]. When
 * `return_sequences == false`, this wrapper slices out the final
 * timestep so the Module yields [batch, hidden_size * num_directions]
 * — the shape a downstream Dense classifier expects without an
 * intervening Flatten. Backward re-expands the [batch, hidden] gradient
 * back to the full [batch, seq_len, hidden] shape with zeros at every
 * non-terminal step before delegating to GRULayer::Backward.
 *
 * Given a padded batch's lengths, its layer gives each row PyTorch's packed
 * result, and return_sequences=false reads each row's last real step.
 */
class CYXWIZ_API GRUModule : public Module, public WindowedSequenceLengthReader {
public:
    // dropout: as LSTMModule's (PyTorch's nn.GRU dropout).
    GRUModule(size_t input_size, size_t hidden_size,
              size_t num_layers = 1,
              bool bidirectional = false,
              bool return_sequences = false,
              float dropout = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // The weight gradients its backward pass holds while it sums them over the
    // steps, one level at a time: elements whatever the batch.
    size_t GradientSumElements() const;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    // Same layout and key translation as LSTMModule.
    std::unique_ptr<GRULayer> layer_;
    size_t input_size_;
    size_t hidden_size_;
    bool bidirectional_;
    bool return_sequences_;
    std::vector<size_t> last_full_output_shape_;
    // The lengths the last Forward used, for its Backward.
    std::shared_ptr<const SequenceLengths> forward_lengths_;
};

/**
 * @brief Wrapper around RNNLayer (vanilla Elman RNN, tanh|relu).
 *
 * Mirrors LSTMModule: Keras-style `return_sequences=false` reduction to
 * the last timestep with symmetric gradient re-expansion in Backward.
 * Batch-first only; bidirectional runs inside the layer, on the device.
 *
 * Given a padded batch's lengths, its layer gives each row PyTorch's packed
 * result, and return_sequences=false reads each row's last real step.
 */
class CYXWIZ_API RNNModule : public Module, public WindowedSequenceLengthReader {
public:
    // dropout: as LSTMModule's (PyTorch's nn.RNN dropout).
    RNNModule(size_t input_size, size_t hidden_size,
              size_t num_layers = 1,
              bool return_sequences = false,
              const std::string& nonlinearity = "tanh",
              bool bidirectional = false,
              float dropout = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // The weight gradients its backward pass holds while it sums them over the
    // steps, one level at a time: elements whatever the batch.
    size_t GradientSumElements() const;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    // Same layout and key translation as LSTMModule.
    std::unique_ptr<RNNLayer> layer_;
    size_t input_size_;
    size_t hidden_size_;
    bool return_sequences_;
    std::string nonlinearity_;
    bool bidirectional_;
    std::vector<size_t> last_full_output_shape_;
    // The lengths the last Forward used, for its Backward.
    std::shared_ptr<const SequenceLengths> forward_lengths_;
};

/**
 * @brief Wrapper around TransformerEncoderLayer.
 *
 * Consumes and returns `[batch, seq_len, d_model]` tensors. Use a
 * Flatten or pooling module after this wrapper before a Dense
 * classification head. Given a padded batch's lengths, its self-attention
 * gives padded keys no attention (PyTorch's src_key_padding_mask).
 */
// Attention/transformer module dimensions must fit a positive int. Invalid
// widths, head counts and dropout throw; construction never repairs architecture.
class CYXWIZ_API TransformerEncoderModule : public Module, public WindowedSequenceLengthReader {
public:
    TransformerEncoderModule(size_t d_model, size_t num_heads,
                             size_t dim_feedforward = 2048,
                             float dropout = 0.1f,
                             bool norm_first = false);
    TransformerEncoderModule(size_t d_model, size_t num_heads,
                             size_t dim_feedforward, float dropout,
                             bool norm_first, float ffn_dropout);
    const TransformerEncoderLayer& GetLayer() const & { return *layer_; }
    const TransformerEncoderLayer& GetLayer() const && = delete;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    std::unique_ptr<TransformerEncoderLayer> layer_;
    size_t d_model_;
    size_t num_heads_;
    size_t dim_feedforward_;
    float dropout_;
    bool norm_first_;
};

/**
 * @brief Wrapper around TransformerDecoderLayer.
 *
 * Consumes and returns `[batch, seq_len, d_model]` tensors. The wrapped
 * decoder layer owns causal self-attention masking for single-input forward.
 */
class CYXWIZ_API TransformerDecoderModule : public Module {
public:
    TransformerDecoderModule(size_t d_model, size_t num_heads,
                             size_t dim_feedforward = 2048,
                             float dropout = 0.1f,
                             bool norm_first = false);
    TransformerDecoderModule(size_t d_model, size_t num_heads,
                             size_t dim_feedforward, float dropout,
                             bool norm_first, float ffn_dropout);
    // Configurable block (norm type, FFN type/activation, FFN bias); tofix112.
    TransformerDecoderModule(size_t d_model, size_t num_heads,
                             size_t dim_feedforward, float dropout,
                             bool norm_first, float ffn_dropout,
                             const TransformerBlockOptions& options);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // A looped block temporarily holds one pass's gradients alongside the
    // running sum. Count elements independent of batch size, zero for one pass.
    size_t PassGradientElements() const;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::Stateful; }
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset) override;
    void ResetIncrementalState() override;

private:
    std::unique_ptr<TransformerDecoderLayer> layer_;
    size_t d_model_;
    size_t num_heads_;
    size_t dim_feedforward_;
    float dropout_;
    bool norm_first_;
};

/**
 * @brief Wrapper around MultiHeadAttentionLayer for self-attention.
 *
 * Consumes and returns `[batch, seq_len, embed_dim]` tensors. Cross attention
 * (separate query and key/value inputs) is CrossAttentionModule.
 */
// Attention-level choices for the standalone MultiHeadAttention node
// (tofix112): the same options the decoder block uses, so research blocks can
// be composed from separate nodes. Defaults are plain bidirectional attention.
struct CYXWIZ_API MultiHeadAttentionOptions {
    bool causal = false;          // hide future positions
    int sliding_window = 0;       // causal only; 0 = full
    int num_kv_heads = 0;         // 0 = num_heads (grouped-query attention otherwise)
    bool qk_norm = false;
    float qk_norm_eps = 1e-5f;
    bool rope = false;
    float rope_base = 10000.0f;
    float rope_fraction = 1.0f;
    bool alibi = false;           // causal only
    float logit_softcap = 0.0f;
};

// Given a padded batch's lengths, padded keys get no attention (PyTorch's
// key_padding_mask). A causal attention's real queries see no later pad
// anyway, so they are unchanged; its padded queries attend to the real keys
// only (is_causal with key_padding_mask); with a sliding window it ignores the
// lengths (a padded query past the window would see no key).
class CYXWIZ_API MultiHeadAttentionModule : public Module, public WindowedSequenceLengthReader {
public:
    MultiHeadAttentionModule(size_t embed_dim, size_t num_heads,
                             float dropout = 0.0f,
                             bool use_bias = true);
    MultiHeadAttentionModule(size_t embed_dim, size_t num_heads, float dropout,
                             bool use_bias, const MultiHeadAttentionOptions& options);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;
    // Only causal attention can decode incrementally.
    IncrementalDecoding GetIncrementalDecoding() const override {
        return options_.causal ? IncrementalDecoding::Stateful : IncrementalDecoding::Unsupported;
    }
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset) override;
    void ResetIncrementalState() override;

    size_t EmbedDim() const { return embed_dim_; }
    size_t NumHeads() const { return num_heads_; }
    const MultiHeadAttentionOptions& Options() const & { return options_; }
    const MultiHeadAttentionOptions& Options() const && = delete;
    MultiHeadAttentionLayer::ProjectionViews Projections() const & { return layer_->Projections(); }
    MultiHeadAttentionLayer::ProjectionViews Projections() const && = delete;

private:
    std::unique_ptr<MultiHeadAttentionLayer> layer_;
    size_t embed_dim_;
    size_t num_heads_;
    float dropout_;
    bool use_bias_;
    MultiHeadAttentionOptions options_;
};

/**
 * @brief Cross attention over MultiHeadAttentionLayer (TOFIX140 Group C).
 *
 * Three inputs, in pin order: query [batch, tq, embed_dim], key and value
 * [batch, tk, embed_dim] (torch nn.MultiheadAttention(q, k, v), batch_first).
 * Returns [batch, tq, embed_dim]; BackwardInputs returns {dQ, dK, dV}. Only
 * the graph runtime drives it (Forward with one tensor is refused).
 */
class CYXWIZ_API CrossAttentionModule : public Module, public SequenceLengthsBySlotReader {
public:
    CrossAttentionModule(size_t embed_dim, size_t num_heads, float dropout = 0.0f, bool use_bias = true);

    // Key and Value describe the same positions. Their per-row lengths must
    // agree. The output still contains one row per Query position.
    static constexpr size_t kKeyLengthsSlot = 0;
    static constexpr size_t kValueLengthsSlot = 1;
    size_t SequenceLengthSlots() const override { return 2; }
    void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) override;
    void SetLengthWindowsAt(size_t slot, std::vector<SequenceWindow> windows);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 3; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

    // Float elements per sample. The graph supplies both pin lengths.
    struct TrainingMemory {
        size_t cached;
        size_t working;
    };
    TrainingMemory MemoryPerSample(size_t queries, size_t keys, bool fused) const;
    size_t EmbedDim() const { return embed_dim_; }
    size_t NumHeads() const { return num_heads_; }
    MultiHeadAttentionLayer::ProjectionViews Projections() const & { return layer_->Projections(); }
    MultiHeadAttentionLayer::ProjectionViews Projections() const && = delete;

private:
    std::unique_ptr<MultiHeadAttentionLayer> layer_;
    size_t embed_dim_;
    size_t num_heads_;
    std::shared_ptr<const SequenceLengths> lengths_[2];
    std::vector<SequenceWindow> windows_[2];
};

/**
 * @brief The Length Regulator (FastSpeech): each token's vector repeated by
 * its duration in frames.
 *
 * Three inputs, in pin order: Encodings float [batch, tokens, D]; Durations,
 * whole frames per token, int32 or int64 [batch, tokens] (0 on padded
 * tokens); Predicted durations, float [batch, tokens] or [batch, tokens, 1].
 * Returns Frames [batch, frames, D]: each row its tokens in order, token t
 * repeated durations[b, t] times, then zero frames to the batch's frame
 * count. The Durations input is read when it has a value this forward (an
 * empty tensor: none); otherwise the frames per token come from Predicted by
 * SpeakDurations. Predicted is never read while Durations has a value.
 *
 * Computed on the device as one alignment matrix A [batch, frames, tokens],
 * A[b, j, t] = 1 when cumsum(d)[b, t] - d[b, t] <= j < cumsum(d)[b, t], and
 * one batched matmul A x Encodings. BackwardInputs returns
 * {A^T x dFrames, empty, empty}: whole frame counts have no gradient.
 *
 * Lengths (SequenceLengthsBySlotReader, one forward each): slot
 * kTokenLengthsSlot, the tokens' (only SpeakDurations reads them: padded
 * tokens get 0 frames); slot kFrameLengthsSlot, the frames' the output must
 * match, whose MaxLength() is the batch's frame count (training: the
 * recordings' padded length, no value read back). Without them the frame
 * count is the longest row's sum, read back once (Speak). A row whose sum
 * passes the frame count is cut there. MadeSequenceLengths() is each row's
 * frames, min(sum of its durations, frame count), made on the device.
 */
class CYXWIZ_API LengthRegulatorModule : public Module,
                                         public SequenceLengthsBySlotReader,
                                         public SequenceLengthsMaker {
public:
    // What the Predicted durations input carries: log(1 + frames) (the
    // duration loss's log1p targets) or frames as they are.
    enum class PredictedForm { Log1p, Frames };
    static constexpr size_t kTokenLengthsSlot = 0;
    static constexpr size_t kFrameLengthsSlot = 1;

    // duration_scale (Speak only) in [0.25, 4]; throws std::invalid_argument
    // outside it.
    explicit LengthRegulatorModule(PredictedForm predicted_form = PredictedForm::Log1p, float duration_scale = 1.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 3; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    std::string GetName() const override;

    size_t SequenceLengthSlots() const override { return 2; }
    void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) override;
    std::shared_ptr<const SequenceLengths> MadeSequenceLengths() const override { return made_lengths_; }

    // The most frames one row may be spoken as, unless told otherwise.
    static constexpr size_t kMaxSpeakFrames = size_t{1} << 20;

    // The frames per token Speak reads from a duration head's prediction
    // `predicted` [batch, tokens] (or [batch, tokens, 1]): on a real token
    // max(1, round(scale x (e^p - 1))) for Log1p, max(1, round(scale x p))
    // for Frames, rounding halves away from zero; 0 on a padded token
    // (`token_lengths`; null: every token is real). Int32 [batch, tokens],
    // computed on the device. Checked before anything as long as the frames
    // is made (two values read back): a prediction that is not a finite
    // number on a real token throws std::domain_error, a row of more than
    // `max_frames` frames std::length_error.
    static Tensor SpeakDurations(const Tensor& predicted, const SequenceLengths* token_lengths,
                                 PredictedForm predicted_form, float duration_scale,
                                 size_t max_frames = kMaxSpeakFrames);

    // Speak's settings, from the next forward on: the duration scale (range as
    // in the constructor) and the most frames a row may get.
    void SetDurationScale(float duration_scale);
    float DurationScale() const { return duration_scale_; }
    void SetMaxSpeakFrames(size_t max_frames) { max_speak_frames_ = max_frames; }
    // The last forward's frames per token (int32 [batch, tokens]), as given or
    // as SpeakDurations made them. Empty before a forward.
    const Tensor& LastDurations() const { return durations_; }

private:
    PredictedForm predicted_form_;
    float duration_scale_;
    size_t max_speak_frames_ = kMaxSpeakFrames;
    std::shared_ptr<const SequenceLengths> token_lengths_;  // for the next forward only
    std::shared_ptr<const SequenceLengths> frame_lengths_;  // for the next forward only
    std::shared_ptr<const SequenceLengths> made_lengths_;
    // The last forward's durations (int32 [batch, tokens]) and frame count:
    // the backward rebuilds A from them rather than keeping it.
    Tensor durations_;
    size_t frames_ = 0;
    std::vector<size_t> encodings_shape_;
};

/**
 * @brief Duration Average (FastPitch): one value per frame averaged over each
 * token's frames, one value per token; the way back from the Length
 * Regulator's frames.
 *
 * Four inputs, in pin order: Values, floating point [batch, frames] or
 * [batch, frames, 1]; Weights, a number of 0 or more per frame, shaped the
 * same; Durations, whole frames per token, int32 or int64 [batch, tokens] (0
 * on padded tokens); Predicted, floating point [batch, tokens] or [batch,
 * tokens, 1]. Returns [batch, tokens, 1].
 *
 * With Values this forward (an empty tensor: none), which then needs
 * Durations: the sum of value x weight over the token's frames divided by the
 * sum of their weights, and 0 where the weights sum to 0 (a token of 0 frames,
 * or one whose every frame weighs 0). Without Weights each frame weighs 1. A
 * frame of weight 0 and a frame past the row's durations are not read; a row
 * whose durations pass the frames is cut there. Predicted is never read.
 *
 * Without Values (Speak): Predicted as it is, plus the shift of
 * SetPredictedShift, on each real token, 0 on a padded one. A prediction that
 * is not a finite number on a real token throws std::domain_error (one value
 * read back).
 *
 * Computed on the device as one batched matmul with the Length Regulator's
 * alignment matrix transposed. No gradient flows through it: Values are data
 * and Durations are counts, so BackwardInputs returns four empty tensors, and
 * nothing before Predicted learns through it.
 *
 * Lengths (SequenceLengthsBySlotReader, one forward): slot kTokenLengthsSlot,
 * the tokens', read only with Predicted; without them every token is real.
 */
class CYXWIZ_API DurationAverageModule : public Module, public SequenceLengthsBySlotReader {
public:
    static constexpr size_t kTokenLengthsSlot = 0;

    DurationAverageModule() = default;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 4; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    std::string GetName() const override;

    size_t SequenceLengthSlots() const override { return 1; }
    void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) override;

    // Added to every real token's prediction from the next forward on, in the
    // prediction's own unit; never to an average of Values. Throws
    // std::invalid_argument for a shift that is not a finite number.
    void SetPredictedShift(float shift);
    float PredictedShift() const { return predicted_shift_; }

private:
    float predicted_shift_ = 0.0f;
    std::shared_ptr<const SequenceLengths> token_lengths_;  // for the next forward only
};

/**
 * @brief Monotonic Alignment (monotonic alignment search, Glow-TTS / VITS /
 * Grad-TTS): each token's frames along the most likely monotonic path of
 * tokens over frames.
 *
 * Two inputs, in pin order: Means float [batch, tokens, F], each token's Mel
 * mean made by the model; Frames float [batch, frames, F], the recordings'
 * Mel frames. Returns Durations int32 [batch, tokens]: each row's real tokens
 * get at least one frame each and sum to the row's frames; padded tokens get
 * 0. No gradient flows through it (an argmax): BackwardInputs returns
 * {empty, empty}. The Means learn through a loss on them (Grad-TTS's prior
 * loss: a Length Regulator of the Means by these Durations into an MSE on the
 * frames).
 *
 * The score of frame j under token t is Grad-TTS's unit-variance Gaussian
 * log-likelihood, AlignmentScore. The path starts on the first token at the
 * first frame, ends on the row's last token at its last frame, and moves on by
 * at most one token a frame; it maximises the sum of its frames' scores
 * (BestPathDurations: the VITS recurrence, the same float32 adds in the same
 * order, so the same score gives the same durations).
 *
 * Lengths (SequenceLengthsBySlotReader, one forward each): slot
 * kTokenLengthsSlot, the tokens' (the Means'); slot kFrameLengthsSlot, the
 * frames'. Without them every token, or every frame, is real. A row with more
 * tokens than frames has no monotonic path; its durations are not defined
 * (the batcher refuses such rows before training).
 */
class CYXWIZ_API MonotonicAlignmentModule : public Module, public SequenceLengthsBySlotReader {
public:
    static constexpr size_t kTokenLengthsSlot = 0;
    static constexpr size_t kFrameLengthsSlot = 1;
    // Frames of the recurrence evaluated together on the device (one kernel
    // where the device's kernel parameter space holds them; see the source).
    static constexpr size_t kFramesPerEvaluation = 4;
    static constexpr size_t kMaxFramesPerEvaluation = 16;

    MonotonicAlignmentModule() = default;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 2; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    std::string GetName() const override;

    size_t SequenceLengthSlots() const override { return 2; }
    void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) override;

    // The score S float32 [batch, frames, tokens] of `frames` [batch, frames,
    // F] under `means` [batch, tokens, F] (float32 or float64):
    // S[b, j, t] = -0.5 |y_bj|^2 + y_bj . mu_bt - 0.5 |mu_bt|^2 - 0.5 F log(2 pi),
    // y . mu by one batched matmul. Throws std::invalid_argument for other
    // shapes or types.
    static Tensor AlignmentScore(const Tensor& means, const Tensor& frames);

    // The durations int32 [batch, tokens] along the best monotonic path
    // through `score` float32 [batch, frames, tokens], each row cropped to its
    // `token_lengths` and `frame_lengths` (null: all). On the device: one
    // loop over frames, vectorised over tokens and rows, then one back over
    // them; `frames_per_evaluation` frames of each loop (1 to
    // kMaxFramesPerEvaluation) are evaluated together, with the same results
    // for every count.
    static Tensor BestPathDurations(const Tensor& score, const SequenceLengths* token_lengths,
                                    const SequenceLengths* frame_lengths,
                                    size_t frames_per_evaluation = kFramesPerEvaluation);

private:
    std::shared_ptr<const SequenceLengths> token_lengths_;  // for the next forward only
    std::shared_ptr<const SequenceLengths> frame_lengths_;  // for the next forward only
};

/**
 * @brief Linear (kernel) self-attention (Katharopoulos et al. 2020, TOFIX140 Group C).
 *
 * Input and output [batch, seq_len, embed_dim]. Per head, with learned
 * projections Q, K, V and feature map phi (elu(x) + 1 or relu(x)):
 *   out_i = phi(q_i) . sum_j phi(k_j) v_j^T / (phi(q_i) . sum_j phi(k_j) + eps)
 * No softmax and no 1/sqrt(d) scale. Non-causal attention costs O(T d^2)
 * (the key/value summary is built once); causal attention (j <= i) uses the
 * masked T x T form, O(T^2 d), the same result. Parameters W_q, b_q, ..., W_o,
 * b_o with weights [out, in] as torch.nn.Linear.
 *
 * Given a padded batch's lengths, padded keys are left out of the sums (their
 * phi(K) rows count 0). A causal one's real queries see no later pad anyway;
 * its padded queries read the real keys only.
 */
class CYXWIZ_API LinearAttentionModule : public Module, public WindowedSequenceLengthReader {
public:
    enum class FeatureMap { EluPlusOne, Relu };

    LinearAttentionModule(size_t embed_dim, size_t num_heads, FeatureMap feature_map = FeatureMap::EluPlusOne,
                          float eps = 1e-6f, bool causal = false, bool use_bias = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Its sizes for the multiply-add counter (cyxwiz/model_cost.h), for one
    // sample's input and output shapes.
    LayerCostInput CostInput(const std::vector<size_t>& input, const std::vector<size_t>& output) const;

private:
    Tensor key_mask_;  // [B * H, T, head_dim]: 1 at a real key, 0 at a pad (empty: none)
    Tensor Project(const Tensor& rows, const std::string& name) const;
    Tensor SplitHeads(const Tensor& rows) const;
    Tensor JoinHeads(const Tensor& heads) const;

    size_t embed_dim_;
    size_t num_heads_;
    size_t head_dim_;
    FeatureMap feature_map_;
    float eps_;
    bool causal_;
    bool use_bias_;
    std::map<std::string, Tensor> params_;
    std::map<std::string, Tensor> grads_;
    // Forward cache (rows are [batch * seq_len, embed_dim]; heads [batch * heads, seq_len, head_dim]).
    std::vector<size_t> input_shape_;
    Tensor rows_, q_pre_, k_pre_, phi_q_, phi_k_, v_, summary_, key_sum_, weights_, mask_, out_heads_, den_,
        context_;
};

/**
 * @brief Wrapper for ReLU activation
 */
class CYXWIZ_API ReLUModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    ReLUModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "ReLU"; }

private:
    std::unique_ptr<ReLU> activation_;
};

/**
 * @brief PReLU activation with optimizer-owned learned alpha parameters
 */
class CYXWIZ_API PReLUModule : public Module {
public:
    explicit PReLUModule(int num_parameters = 1, float init = 0.25f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;

private:
    std::unique_ptr<PReLUActivation> activation_;
    int num_parameters_;
};

/**
 * @brief Wrapper for Sigmoid activation
 */
class CYXWIZ_API SigmoidModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    SigmoidModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Sigmoid"; }

private:
    std::unique_ptr<Sigmoid> activation_;
};

/**
 * @brief Wrapper for Tanh activation
 */
class CYXWIZ_API TanhModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    TanhModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Tanh"; }

private:
    std::unique_ptr<Tanh> activation_;
};

/**
 * @brief Softmax activation module
 */
class CYXWIZ_API SoftmaxModule : public Module {
public:
    SoftmaxModule(int dim = -1);
    int Dim() const { return dim_; }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Softmax"; }

private:
    int dim_;
    Tensor output_cache_;  // Cache softmax output for backward
};

/**
 * @brief Dropout module for regularization
 */
class CYXWIZ_API DropoutModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    DropoutModule(float p = 0.5f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    void SetTraining(bool training) override;
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

private:
    float p_;  // Dropout probability
    DropoutLayer layer_;
};

/**
 * @brief Flatten module - reshapes input to [batch, features]
 */
class CYXWIZ_API FlattenModule : public Module {
public:
    FlattenModule(int start_dim = 1);
    int StartDim() const { return start_dim_; }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Flatten"; }

private:
    int start_dim_;
    std::vector<size_t> original_shape_;  // For backward reshape
    std::vector<size_t> output_shape_;    // Exact gradient contract
    DataType output_dtype_ = DataType::Float32;
};

/**
 * @brief Batch-preserving reshape module.
 *
 * The target shape describes one sample. Forward preserves the leading
 * batch dimension and reshapes [batch, ...] to [batch, target...].
 */
class CYXWIZ_API ReshapeModule : public Module {
public:
    explicit ReshapeModule(std::vector<size_t> target_sample_shape);
    const std::vector<size_t>& TargetSampleShape() const & { return target_sample_shape_; }
    const std::vector<size_t>& TargetSampleShape() const && = delete;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Reshape"; }

private:
    std::vector<size_t> target_sample_shape_;
    std::vector<size_t> original_shape_;  // For backward reshape
};

/**
 * @brief Batch-preserving permute module.
 *
 * The dims vector describes one sample. Forward preserves the leading
 * batch dimension and permutes only sample dimensions.
 */
class CYXWIZ_API PermuteModule : public Module {
public:
    explicit PermuteModule(std::vector<int> sample_dims);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Permute"; }

private:
    std::vector<int> sample_dims_;
    std::vector<int> inverse_sample_dims_;
};

/**
 * @brief Parameter-free elementwise tensor math module.
 */
class CYXWIZ_API TensorUnaryModule : public Module {
public:
    explicit TensorUnaryModule(TensorUnaryOp op,
                               float scalar = 0.0f,
                               float scalar2 = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    TensorUnaryOp op_;
    float scalar_;
    float scalar2_;
    Tensor output_cache_;
};

/**
 * @brief Batch-preserving tensor reduction module.
 *
 * The dim parameter addresses sample dimensions. dim=-1 reduces all
 * sample dimensions while preserving the leading batch dimension.
 */
class CYXWIZ_API TensorReductionModule : public Module {
public:
    TensorReductionModule(TensorReductionOp op, int dim = -1, bool keepdim = false);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    TensorReductionOp op_;
    int dim_;
    bool keepdim_;
    std::vector<size_t> original_shape_;
    std::vector<size_t> output_shape_;
    size_t reduced_count_ = 1;
    Tensor output_cache_;
};

/**
 * @brief Batch-preserving tensor shape/index module.
 *
 * The target shape and dim/indices parameters address sample dimensions.
 * The leading batch dimension is preserved automatically.
 */
class CYXWIZ_API TensorShapeModule : public Module {
public:
    explicit TensorShapeModule(TensorShapeOp op,
                               std::vector<size_t> target_shape = {},
                               int dim = 0,
                               std::vector<int> indices = {});
    TensorShapeOp Operation() const { return op_; }
    int SampleAxis() const { return dim_; }
    const std::vector<int>& Indices() const & { return indices_; }
    const std::vector<int>& Indices() const && = delete;

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    TensorShapeOp op_;
    std::vector<size_t> target_shape_;
    int dim_;
    int normalized_dim_ = 0;
    std::vector<int> indices_;
    std::vector<int> normalized_indices_;
    std::vector<size_t> original_shape_;
    std::vector<size_t> padded_input_shape_;
    std::vector<size_t> output_shape_;
    size_t sample_pad_ = 0;
};

/**
 * @brief Non-differentiable scalar compare/logical tensor mask module.
 *
 * This is intentionally single-input only. Multi-input mask/merge/linalg nodes
 * need graph-runtime tensor fan-in before they can be executable layers.
 */
class CYXWIZ_API TensorMaskModule : public Module {
public:
    explicit TensorMaskModule(TensorMaskOp op, float scalar = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;

private:
    TensorMaskOp op_;
    float scalar_;
};

/**
 * @brief Wrapper for LeakyReLU activation
 */
class CYXWIZ_API LeakyReLUModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    LeakyReLUModule(float negative_slope = 0.01f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;
    float NegativeSlope() const { return negative_slope_; }

private:
    std::unique_ptr<LeakyReLUActivation> activation_;
    float negative_slope_;
};

/**
 * @brief Wrapper for ELU activation
 */
class CYXWIZ_API ELUModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    ELUModule(float alpha = 1.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override;
    float Alpha() const { return alpha_; }

private:
    std::unique_ptr<ELUActivation> activation_;
    float alpha_;
};

/**
 * @brief Wrapper for SELU activation (TOFIX140 A2)
 */
class CYXWIZ_API SELUModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    SELUModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "SELU"; }

private:
    std::unique_ptr<SELUActivation> activation_;
};

/**
 * @brief Wrapper for GELU activation
 */
class CYXWIZ_API GELUModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    GELUModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "GELU"; }

private:
    std::unique_ptr<GELUActivation> activation_;
};

/**
 * @brief Wrapper for Swish activation (SiLU)
 */
class CYXWIZ_API SwishModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    SwishModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Swish"; }

private:
    std::unique_ptr<SwishActivation> activation_;
};

/**
 * @brief Wrapper for Mish activation
 */
class CYXWIZ_API MishModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    MishModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Mish"; }

private:
    std::unique_ptr<MishActivation> activation_;
};

/**
 * @brief Wrapper for Hardswish activation: x * relu6(x + 3) / 6 (torch.nn.Hardswish)
 */
class CYXWIZ_API HardswishModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    HardswishModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Hardswish"; }

private:
    std::unique_ptr<HardswishActivation> activation_;
};

/**
 * @brief Wrapper for Hardsigmoid activation: relu6(x + 3) / 6 (torch.nn.Hardsigmoid)
 */
class CYXWIZ_API HardsigmoidModule : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    HardsigmoidModule();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "Hardsigmoid"; }

private:
    std::unique_ptr<HardsigmoidActivation> activation_;
};

/**
 * @brief Wrapper for ReLU6 activation: min(max(x, 0), 6) (torch.nn.ReLU6)
 */
class CYXWIZ_API ReLU6Module : public Module {
public:
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    ReLU6Module();

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::string GetName() const override { return "ReLU6"; }

private:
    std::unique_ptr<ReLU6Activation> activation_;
};

/**
 * @brief BatchNorm1D module for normalizing activations in MLPs
 * Normalizes across the batch dimension for [batch, features] input
 */
class CYXWIZ_API BatchNormModule : public Module {
public:
    BatchNormModule(size_t num_features, float eps = 1e-5f, float momentum = 0.1f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    std::vector<std::string> GetStateNames() const override { return {"running_mean", "running_var"}; }

    // A frozen BatchNorm can also keep its running statistics: with this on,
    // a frozen module runs as in evaluation while the model trains (what
    // fine-tuning on small data wants). Off, the default, is PyTorch's
    // behaviour when only requires_grad is off: the weights stay and the
    // statistics keep following the data.
    // Applied at once (the builder freezes the module first), so the module
    // does not wait for the next SetTraining to take its frozen mode. After a
    // later Unfreeze the next SetTraining restores the mode it last asked for.
    void SetKeepStatisticsWhenFrozen(bool keep) {
        keep_statistics_when_frozen_ = keep;
        SetTraining(requested_training_);
    }
    bool KeepsStatisticsWhenFrozen() const { return keep_statistics_when_frozen_; }
    void SetTraining(bool training) override {
        requested_training_ = training;
        Module::SetTraining(training && !(keep_statistics_when_frozen_ && !IsTrainable()));
    }

private:
    bool keep_statistics_when_frozen_ = false;
    bool requested_training_ = true;
    size_t num_features_;
    float eps_;
    float momentum_;

    // Learnable parameters
    Tensor gamma_;   // Scale [num_features]
    Tensor beta_;    // Shift [num_features]

    // Running statistics for inference
    Tensor running_mean_;
    Tensor running_var_;

    // Cached for backward pass
    Tensor normalized_;
    Tensor std_inv_;
    bool forward_training_ = true;  // the mode of the forward they came from

    // Gradients
    Tensor grad_gamma_;
    Tensor grad_beta_;
};

/**
 * @brief LayerNorm module for transformer and sequence activations.
 * Normalizes over the last normalized_shape dimensions for each sample.
 */
class CYXWIZ_API LayerNormModule : public Module {
public:
    LayerNormModule(const std::vector<int>& normalized_shape,
                    float eps = 1e-5f,
                    bool elementwise_affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return elementwise_affine_; }
    const std::vector<int>& NormalizedShape() const { return normalized_shape_; }
    float Epsilon() const { return eps_; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Position-wise only when it normalizes over the feature axis alone.
    IncrementalDecoding GetIncrementalDecoding() const override {
        return normalized_shape_.size() == 1 ? IncrementalDecoding::PositionWise : IncrementalDecoding::Unsupported;
    }

private:
    std::unique_ptr<LayerNormLayer> layer_;
    std::vector<int> normalized_shape_;
    float eps_;
    bool elementwise_affine_;
};

/**
 * @brief RMSNorm over the trailing dimensions, as torch.nn.RMSNorm.
 *
 * LayerNorm without the mean and the shift: its only weight is `gamma`. Several
 * trailing dimensions are normalized together, as LayerNormModule does.
 */
class CYXWIZ_API RMSNormModule : public Module {
public:
    RMSNormModule(const std::vector<int>& normalized_shape,
                  float eps = 1e-5f,
                  bool elementwise_affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return elementwise_affine_; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    // Position-wise only when it normalizes over the feature axis alone.
    IncrementalDecoding GetIncrementalDecoding() const override {
        return normalized_shape_.size() == 1 ? IncrementalDecoding::PositionWise : IncrementalDecoding::Unsupported;
    }

private:
    // [rows, normalized size], the view RMSNormLayer reads.
    std::vector<size_t> RowsShape(const Tensor& tensor, const char* pass) const;

    std::vector<int> normalized_shape_;
    size_t normalized_size_ = 0;
    bool elementwise_affine_;
    std::unique_ptr<RMSNormLayer> layer_;
};

/**
 * @brief SequentialModel ownership adapter for native 4D GroupNormLayer.
 *
 * Preserves the existing `[H,W,C,N]` contract. Studio remains blocked until
 * the primitive is ArrayFire-first and has full numerical, residency,
 * fallback, ModelBuilder, and multi-batch training evidence.
 */
class CYXWIZ_API GroupNormModule : public Module {
public:
    GroupNormModule(int num_groups, int num_channels,
                    float eps = 1e-5f, bool affine = true);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return affine_; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;

private:
    std::unique_ptr<GroupNormLayer> layer_;
    int num_groups_;
    int num_channels_;
    float eps_;
    bool affine_;
};

/**
 * @brief SequentialModel ownership adapter for native 4D InstanceNorm2DLayer.
 *
 * Preserves the existing `[H,W,C,N]` contract. Studio remains blocked until
 * the primitive is ArrayFire-first and has full numerical, residency,
 * fallback, ModelBuilder, and multi-batch training evidence.
 */
class CYXWIZ_API InstanceNorm2DModule : public Module {
public:
    InstanceNorm2DModule(int num_features, float eps = 1e-5f,
                         bool affine = false);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return affine_; }
    std::string GetName() const override;

private:
    std::unique_ptr<InstanceNorm2DLayer> layer_;
    int num_features_;
    float eps_;
    bool affine_;
};

/**
 * @brief BatchNorm2D (torch.nn.BatchNorm2d) on `[H,W,C,N]`: per-channel batch
 * statistics while training, running statistics in eval. Wraps
 * BatchNorm2DLayer; parameters and gradients use BatchNormModule's keys.
 */
class CYXWIZ_API BatchNorm2DModule : public Module {
public:
    BatchNorm2DModule(int num_features, float eps = 1e-5f, float momentum = 0.1f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    std::vector<std::string> GetStateNames() const override { return {"running_mean", "running_var"}; }

    // A frozen BatchNorm can also keep its running statistics: with this on,
    // a frozen module runs as in evaluation while the model trains (what
    // fine-tuning on small data wants). Off, the default, is PyTorch's
    // behaviour when only requires_grad is off: the weights stay and the
    // statistics keep following the data.
    // Applied at once (the builder freezes the module first), so the module
    // does not wait for the next SetTraining to take its frozen mode. After a
    // later Unfreeze the next SetTraining restores the mode it last asked for.
    void SetKeepStatisticsWhenFrozen(bool keep) {
        keep_statistics_when_frozen_ = keep;
        SetTraining(requested_training_);
    }
    bool KeepsStatisticsWhenFrozen() const { return keep_statistics_when_frozen_; }
    void SetTraining(bool training) override {
        requested_training_ = training;
        Module::SetTraining(training && !(keep_statistics_when_frozen_ && !IsTrainable()));
    }

private:
    bool keep_statistics_when_frozen_ = false;
    bool requested_training_ = true;
    std::unique_ptr<BatchNorm2DLayer> layer_;
    int num_features_;
    float eps_;
    float momentum_;
};

/**
 * @brief Batch Norm inside a Conv1D section: SequenceBatchNormLayer on
 * `[L,C,N]` (torch.nn.BatchNorm1d on [N,C,L]), each channel's batch
 * statistics over the rows' real steps only (BatchFirst: on `[N,L,C]`). Reads
 * a padded batch's lengths as Conv1DModule does.
 * Parameters, gradients and running statistics use BatchNormModule's keys.
 */
class CYXWIZ_API SequenceBatchNormModule : public Module, public WindowedSequenceLengthReader {
public:
    SequenceBatchNormModule(int num_features, float eps = 1e-5f, float momentum = 0.1f,
                            SequenceTimeAxis axis = SequenceTimeAxis::TimeFirst);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    void ReleaseGradients() override;
    bool HasParameters() const override { return true; }
    std::string GetName() const override;
    size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const override;
    std::vector<std::string> GetStateNames() const override { return {"running_mean", "running_var"}; }

    // As BatchNormModule's: a frozen module that keeps its running statistics
    // runs as in evaluation while the model trains.
    void SetKeepStatisticsWhenFrozen(bool keep) {
        keep_statistics_when_frozen_ = keep;
        SetTraining(requested_training_);
    }
    bool KeepsStatisticsWhenFrozen() const { return keep_statistics_when_frozen_; }
    void SetTraining(bool training) override {
        requested_training_ = training;
        Module::SetTraining(training && !(keep_statistics_when_frozen_ && !IsTrainable()));
    }

private:
    bool keep_statistics_when_frozen_ = false;
    bool requested_training_ = true;
    std::unique_ptr<SequenceBatchNormLayer> layer_;
    int num_features_;
    float eps_;
    float momentum_;
};

/**
 * @brief Canonical ordered model container for backend training/inference.
 *
 * SequentialModel owns Module instances, not raw Layer instances. Use it for
 * model-facing training, inference, serialization, distributed wrappers, and
 * Python bindings. Lower-level Layer classes remain available as primitives
 * and implementation details behind modules.
 *
 * Example:
 *   SequentialModel model;
 *   model.Add<LinearModule>(784, 128);
 *   model.Add<ReLUModule>();
 *   model.Add<LinearModule>(128, 10);
 */
class CYXWIZ_API SequentialModel {
public:
    SequentialModel() = default;
    ~SequentialModel() = default;

    // Non-copyable
    SequentialModel(const SequentialModel&) = delete;
    SequentialModel& operator=(const SequentialModel&) = delete;

    // Movable
    SequentialModel(SequentialModel&&) = default;
    SequentialModel& operator=(SequentialModel&&) = default;

    /**
     * @brief Add a module to the sequence
     * @tparam T Module type (LinearModule, ReLUModule, etc.)
     * @tparam Args Constructor arguments for the module
     */
    template<typename T, typename... Args>
    void Add(Args&&... args) {
        modules_.push_back(std::make_unique<T>(std::forward<Args>(args)...));
    }

    /**
     * @brief Add a pre-created module
     */
    void AddModule(std::unique_ptr<Module> module) {
        modules_.push_back(std::move(module));
    }

    /**
     * @brief Forward pass through all layers
     * @param input Input tensor, read in place (not copied): a host batch is
     *        uploaded once and keeps that device copy
     * @return Output tensor
     */
    Tensor Forward(const Tensor& input);
    // KV-cached decoding (see Module::IncrementalDecoding). Supported when
    // every module is PositionWise or Stateful. ForwardIncremental(input, 0)
    // starts a new sequence; later calls continue at position_offset.
    bool SupportsIncrementalDecoding() const;
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset);
    void ResetIncrementalState();

    /** Execute a CSR input through a Linear first module, then continue dense
     *  (`end`: the modules before it only, as ForwardModules). */
    Tensor ForwardSparseCsr(const LinearSparseCsrBatchView& input, size_t end = static_cast<size_t>(-1));

    /**
     * @brief Backward pass through all layers (reverse order)
     * @param grad_output Gradient from loss function
     * @return Gradient w.r.t input (usually not needed)
     */
    Tensor Backward(const Tensor& grad_output);

    // Takes one module's gradients, under the names GetGradients gives them.
    using GradientReceiver = std::function<void(std::map<std::string, Tensor>&& gradients)>;
    // Backward with each module's gradients given to `receive` right after that
    // module's own backward and then released (Module::ReleaseGradients), last
    // module first: what GetGradients would give after Backward, one module at
    // a time. A frozen module's are released and not given. GetGradients has
    // nothing to give afterwards, except from a module that does not release.
    Tensor BackwardGivingGradients(const Tensor& grad_output, const GradientReceiver& receive);

    /** Backpropagate to, and through, the Linear first module without dX. */
    void BackwardSparseCsr(const LinearSparseCsrBatchView& input,
                           const Tensor& grad_output);

    // Modules [first, end) only, as Forward and Backward run every module
    // (the same per-layer trace and forward observer): a caller that runs
    // some modules another way (a chain of Dense layers on fused kernels)
    // runs the others with these. Forward(x) is ForwardModules(x, 0, Size()).
    Tensor ForwardModules(const Tensor& input, size_t first, size_t end);
    Tensor BackwardModules(const Tensor& grad_output, size_t first, size_t end);
    // Runs `work`, the forward (or, `backward`, the backward) of modules
    // [first, end) done another way, timed in the per-layer trace as Forward
    // and Backward time one module: one "ModelForward" ("ModelBackward")
    // event at module `first` while a trace listener is set
    // (BackendDebugHooks). Returns what `work` returns.
    Tensor TraceModules(bool backward, size_t first, size_t end, const Tensor& input,
                        const std::function<Tensor()>& work);

    bool SupportsSparseCsrInput() const;

    /**
     * @brief Get every parameter the model holds, frozen layers included
     *        (what a checkpoint or an export must keep)
     * @return Map of "layer_idx.param_name" -> tensor
     */
    std::map<std::string, Tensor> GetParameters();

    /**
     * @brief Get the parameters of the layers that are not frozen (what the
     *        optimizer steps). Running statistics (Module::GetStateNames) are
     *        not among them.
     * @return Map of "layer_idx.param_name" -> tensor
     */
    std::map<std::string, Tensor> GetTrainableParameters();

    /**
     * @brief Set parameters by name
     * @param params Map of "layer_idx.param_name" -> tensor
     */
    void SetParameters(const std::map<std::string, Tensor>& params);

    /**
     * @brief Every stored value of the model, as GetParameters, with its
     * role to training. In layer order, then parameter name.
     * SetParameters accepts all of these names.
     */
    std::vector<ModelStateEntry> GetState();

    /**
     * @brief Get all parameter gradients
     * @return Map of "layer_idx.param_name" -> gradient tensor
     */
    std::map<std::string, Tensor> GetGradients();

    // The "layerN.name" keys of GetParameters() that are state, not trained
    // (Module::GetStateNames).
    std::set<std::string> GetStateParameterNames() const;

    // The "layerN.name" keys of GetParameters() that belong to frozen layers:
    // kept and saved, never stepped, and no gradient is reported for them.
    std::set<std::string> GetFrozenParameterNames() const;

    /**
     * @brief Apply optimizer to all parameters
     * @param optimizer Optimizer to use
     */
    void UpdateParameters(Optimizer* optimizer);

    /**
     * @brief Set training mode for all modules
     */
    void SetTraining(bool training);

    /**
     * @brief Called after each module's forward pass with its index, the
     * module and its output (training-health statistics, interpretability).
     * Pass an empty function to stop.
     */
    using ForwardObserver = std::function<void(size_t, const Module&, const Tensor&)>;
    void SetForwardObserver(ForwardObserver observer) { forward_observer_ = std::move(observer); }
    bool HasForwardObserver() const { return static_cast<bool>(forward_observer_); }

    /**
     * @brief Get number of modules
     */
    size_t Size() const { return modules_.size(); }

    // A model that is one stage of a bigger one, cut between consecutive
    // modules (pipeline training): it holds that model's modules
    // [FirstModuleIndex(), FirstModuleIndex() + Size()), and its parameter
    // names keep that model's index ("layer<FirstModuleIndex() + i>"), so
    // the stages' states put together are the whole model's. GetModule and
    // Size count this model's own modules. 0 for a whole model.
    size_t FirstModuleIndex() const { return first_module_index_; }
    // Drops every module; the next one added is the bigger model's module
    // `next_module_index`. The builder of a stage builds each layer before the
    // stage (for its shapes and its random draws, in the whole model's order)
    // and drops it.
    void DropModules(size_t next_module_index) {
        modules_.clear();
        first_module_index_ = next_module_index;
    }

    /**
     * @brief Get module at index
     */
    Module* GetModule(size_t index) {
        return index < modules_.size() ? modules_[index].get() : nullptr;
    }

    /**
     * @brief Get module at index (const version)
     */
    const Module* GetModule(size_t index) const {
        return index < modules_.size() ? modules_[index].get() : nullptr;
    }

    /**
     * @brief Print model summary
     */
    void Summary() const;

    // ==================== Serialization ====================

    /**
     * @brief Save model to file
     * @param path Base path (will create .json and .bin files)
     * @return true if successful
     */
    bool Save(const std::string& path) const;

    /**
     * @brief Load model weights from file
     * @param path Base path (expects .json and .bin files)
     * @return true if successful
     * @note Model architecture must already be set up before loading
     */
    bool Load(const std::string& path);

    /**
     * @brief Set model name (for metadata)
     */
    void SetName(const std::string& name) { model_name_ = name; }

    /**
     * @brief Get model name
     */
    const std::string& GetName() const { return model_name_; }

    /**
     * @brief Set model description (for metadata)
     */
    void SetDescription(const std::string& desc) { model_description_ = desc; }

    /**
     * @brief Get model description
     */
    const std::string& GetDescription() const { return model_description_; }

    // ==================== Transfer Learning ====================

    /**
     * @brief Freeze a specific layer by index
     * @param layer_idx Index of the layer to freeze
     */
    void FreezeLayer(size_t layer_idx);

    /**
     * @brief Freeze all layers up to (but not including) the given index
     * @param layer_idx First layer that remains trainable
     */
    void FreezeUpTo(size_t layer_idx);

    /**
     * @brief Freeze all layers except the last N layers
     * @param n Number of layers to keep trainable at the end
     */
    void FreezeExceptLast(size_t n);

    /**
     * @brief Unfreeze all layers
     */
    void UnfreezeAll();

    /**
     * @brief Check if a layer is trainable
     * @param layer_idx Index of the layer
     * @return true if the layer is trainable, false if frozen
     */
    bool IsLayerTrainable(size_t layer_idx) const;

private:
    // The "layerN" of module i's parameters
    std::string ParameterPrefix(size_t i) const { return "layer" + std::to_string(first_module_index_ + i) + "."; }
    // Module i's part of GetGradients: nothing for a frozen module.
    std::map<std::string, Tensor> ModuleGradients(size_t i);
    // BackwardModules, and BackwardGivingGradients when `receive` is not null.
    Tensor RunBackward(const Tensor& grad_output, size_t first, size_t end, const GradientReceiver* receive);

    std::vector<std::unique_ptr<Module>> modules_;
    size_t first_module_index_ = 0;
    ForwardObserver forward_observer_;
    std::string model_name_;
    std::string model_description_;
};

/**
 * @brief Factory function to create a module from type enum
 */
CYXWIZ_API std::unique_ptr<Module> CreateModule(
    ModuleType type,
    const std::map<std::string, std::string>& params = {}
);

} // namespace cyxwiz
