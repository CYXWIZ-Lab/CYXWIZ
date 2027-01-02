#include <cyxwiz/sequential.h>

#include "../layers/sequence_steps_mask.h"

#include <arrayfire.h>

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace cyxwiz {
namespace {

void CopyIfPresent(std::map<std::string, Tensor>& destination,
                   const std::map<std::string, Tensor>& source,
                   const char* source_key,
                   const char* destination_key) {
    const auto it = source.find(source_key);
    if (it != source.end()) {
        destination.emplace(destination_key, it->second);
    }
}

// Time first, the default, is not named: a chain's module names stay.
const char* AxisName(SequenceTimeAxis axis) {
    return axis == SequenceTimeAxis::BatchFirst ? ", batch first" : "";
}

} // namespace

Conv1DModule::Conv1DModule(int in_channels, int out_channels, int kernel_size,
                           int stride, int padding, int dilation,
                           bool use_bias, int groups, SequenceTimeAxis axis)
    : layer_(std::make_unique<Conv1DLayer>(
          in_channels, out_channels, kernel_size, stride, padding, dilation,
          use_bias, groups, axis))
    , in_channels_(in_channels)
    , out_channels_(out_channels)
    , kernel_size_(kernel_size)
    , stride_(stride)
    , padding_(padding)
    , dilation_(dilation)
    , use_bias_(use_bias)
    , groups_(groups) {}

Tensor Conv1DModule::Forward(const Tensor& input) {
    // The lengths serve this forward only (and its backward).
    layer_->SetSequenceLengths(TakeSequenceLengths());
    return layer_->Forward(input);
}

Tensor Conv1DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> Conv1DModule::GetParameters() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> parameters;
    CopyIfPresent(parameters, legacy, "weights", "weights");
    CopyIfPresent(parameters, legacy, "bias", "bias");
    return parameters;
}

void Conv1DModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> Conv1DModule::GetGradients() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> gradients;
    CopyIfPresent(gradients, legacy, "grad_weights", "weights");
    CopyIfPresent(gradients, legacy, "grad_bias", "bias");
    return gradients;
}

void Conv1DModule::ReleaseGradients() { layer_->ReleaseGradients(); }

std::string Conv1DModule::GetName() const {
    return "Conv1D(" + std::to_string(in_channels_) + " -> " +
        std::to_string(out_channels_) + ", kernel=" +
        std::to_string(kernel_size_) + ", stride=" +
        std::to_string(stride_) + ", padding=" +
        std::to_string(padding_) + ", dilation=" +
        std::to_string(dilation_) + ", groups=" +
        std::to_string(groups_) + ", bias=" +
        (use_bias_ ? "true" : "false") + AxisName(layer_->Axis()) + ")";
}

Conv2DModule::Conv2DModule(int in_channels, int out_channels, int kernel_size,
                           int stride, int padding, bool use_bias)
    : layer_(std::make_unique<Conv2DLayer>(
          in_channels, out_channels, kernel_size, stride, padding, use_bias))
    , in_channels_(in_channels)
    , out_channels_(out_channels)
    , kernel_size_(kernel_size)
    , stride_(stride)
    , padding_(padding)
    , use_bias_(use_bias) {}

Tensor Conv2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor Conv2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> Conv2DModule::GetParameters() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> parameters;
    CopyIfPresent(parameters, legacy, "weights", "weights");
    CopyIfPresent(parameters, legacy, "bias", "bias");
    return parameters;
}

void Conv2DModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> Conv2DModule::GetGradients() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> gradients;
    CopyIfPresent(gradients, legacy, "grad_weights", "weights");
    CopyIfPresent(gradients, legacy, "grad_bias", "bias");
    return gradients;
}

void Conv2DModule::ReleaseGradients() { layer_->ReleaseGradients(); }

DepthwiseConv2DModule::DepthwiseConv2DModule(int channels, int depth_multiplier, int kernel_size,
                                             int stride, int padding, bool use_bias)
    : layer_(std::make_unique<DepthwiseConv2DLayer>(channels, depth_multiplier, kernel_size,
                                                    stride, padding, use_bias)),
      channels_(channels),
      multiplier_(depth_multiplier),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding) {}

Tensor DepthwiseConv2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor DepthwiseConv2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> DepthwiseConv2DModule::GetParameters() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> parameters;
    CopyIfPresent(parameters, legacy, "weights", "weights");
    CopyIfPresent(parameters, legacy, "bias", "bias");
    return parameters;
}

void DepthwiseConv2DModule::SetParameters(const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> DepthwiseConv2DModule::GetGradients() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> gradients;
    CopyIfPresent(gradients, legacy, "grad_weights", "weights");
    CopyIfPresent(gradients, legacy, "grad_bias", "bias");
    return gradients;
}

void DepthwiseConv2DModule::ReleaseGradients() { layer_->ReleaseGradients(); }

std::string DepthwiseConv2DModule::GetName() const {
    return "DepthwiseConv2D(" + std::to_string(channels_) + " x " + std::to_string(multiplier_) +
        ", kernel=" + std::to_string(kernel_size_) + ", stride=" + std::to_string(stride_) +
        ", padding=" + std::to_string(padding_) + ")";
}

std::string Conv2DModule::GetName() const {
    return "Conv2D(" + std::to_string(in_channels_) + " -> " +
        std::to_string(out_channels_) + ", kernel=" +
        std::to_string(kernel_size_) + ", stride=" +
        std::to_string(stride_) + ", padding=" +
        std::to_string(padding_) + ", bias=" +
        (use_bias_ ? "true" : "false") + ")";
}

ConvTranspose2DModule::ConvTranspose2DModule(
    int in_channels, int out_channels, int kernel_size, int stride,
    int padding, int output_padding, bool use_bias)
    : layer_(std::make_unique<ConvTranspose2DLayer>(
          in_channels, out_channels, kernel_size, stride, padding,
          output_padding, use_bias))
    , in_channels_(in_channels)
    , out_channels_(out_channels)
    , kernel_size_(kernel_size)
    , stride_(stride)
    , padding_(padding)
    , output_padding_(output_padding)
    , use_bias_(use_bias) {}

Tensor ConvTranspose2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor ConvTranspose2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> ConvTranspose2DModule::GetParameters() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> parameters;
    CopyIfPresent(parameters, legacy, "weights", "weights");
    CopyIfPresent(parameters, legacy, "bias", "bias");
    return parameters;
}

void ConvTranspose2DModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> ConvTranspose2DModule::GetGradients() {
    const auto legacy = layer_->GetParameters();
    std::map<std::string, Tensor> gradients;
    CopyIfPresent(gradients, legacy, "grad_weights", "weights");
    CopyIfPresent(gradients, legacy, "grad_bias", "bias");
    return gradients;
}

void ConvTranspose2DModule::ReleaseGradients() { layer_->ReleaseGradients(); }

std::string ConvTranspose2DModule::GetName() const {
    return "ConvTranspose2D(" + std::to_string(in_channels_) + " -> " +
        std::to_string(out_channels_) + ", kernel=" +
        std::to_string(kernel_size_) + ", stride=" +
        std::to_string(stride_) + ", padding=" +
        std::to_string(padding_) + ", output_padding=" +
        std::to_string(output_padding_) + ", bias=" +
        (use_bias_ ? "true" : "false") + ")";
}

Upsample2DModule::Upsample2DModule(int scale_factor, UpsampleMode mode)
    : layer_(std::make_unique<Upsample2DLayer>(scale_factor, mode))
    , scale_factor_(scale_factor)
    , mode_(mode) {}

Tensor Upsample2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor Upsample2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string Upsample2DModule::GetName() const {
    return "Upsample2D(scale=" + std::to_string(scale_factor_) +
        ", mode=" +
        (mode_ == UpsampleMode::Nearest ? "nearest" : "bilinear") + ")";
}

PixelShuffleModule::PixelShuffleModule(int upscale_factor)
    : layer_(std::make_unique<PixelShuffleLayer>(upscale_factor))
    , upscale_factor_(upscale_factor) {}

Tensor PixelShuffleModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor PixelShuffleModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string PixelShuffleModule::GetName() const {
    return "PixelShuffle(upscale=" + std::to_string(upscale_factor_) + ")";
}

MaxPool2DModule::MaxPool2DModule(int pool_size, int stride, int padding)
    : layer_(std::make_unique<MaxPool2DLayer>(pool_size, stride, padding))
    , pool_size_(pool_size)
    , stride_(stride > 0 ? stride : pool_size)
    , padding_(padding) {}

Tensor MaxPool2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor MaxPool2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string MaxPool2DModule::GetName() const {
    return "MaxPool2D(pool=" + std::to_string(pool_size_) +
        ", stride=" + std::to_string(stride_) +
        ", padding=" + std::to_string(padding_) + ")";
}

MaxPool1DModule::MaxPool1DModule(int pool_size, int stride, int padding, SequenceTimeAxis axis)
    : layer_(std::make_unique<MaxPool1DLayer>(pool_size, stride, padding, axis)) {}

Tensor MaxPool1DModule::Forward(const Tensor& input) {
    layer_->SetSequenceLengths(TakeSequenceLengths());
    return layer_->Forward(input);
}

Tensor MaxPool1DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string MaxPool1DModule::GetName() const {
    const SequenceWindow window = layer_->Window();
    return "MaxPool1D(pool=" + std::to_string(window.kernel) + ", stride=" + std::to_string(window.stride) +
           ", padding=" + std::to_string(window.padding) + AxisName(layer_->Axis()) + ")";
}

AvgPool1DModule::AvgPool1DModule(int pool_size, int stride, int padding, SequenceTimeAxis axis)
    : layer_(std::make_unique<AvgPool1DLayer>(pool_size, stride, padding, axis)) {}

Tensor AvgPool1DModule::Forward(const Tensor& input) {
    layer_->SetSequenceLengths(TakeSequenceLengths());
    return layer_->Forward(input);
}

Tensor AvgPool1DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string AvgPool1DModule::GetName() const {
    const SequenceWindow window = layer_->Window();
    return "AvgPool1D(pool=" + std::to_string(window.kernel) + ", stride=" + std::to_string(window.stride) +
           ", padding=" + std::to_string(window.padding) + AxisName(layer_->Axis()) + ")";
}

AvgPool2DModule::AvgPool2DModule(int pool_size, int stride, int padding)
    : layer_(std::make_unique<AvgPool2DLayer>(pool_size, stride, padding))
    , pool_size_(pool_size)
    , stride_(stride > 0 ? stride : pool_size)
    , padding_(padding) {}

Tensor AvgPool2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor AvgPool2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string AvgPool2DModule::GetName() const {
    return "AvgPool2D(pool=" + std::to_string(pool_size_) +
        ", stride=" + std::to_string(stride_) +
        ", padding=" + std::to_string(padding_) + ")";
}

GlobalAvgPool2DModule::GlobalAvgPool2DModule()
    : layer_(std::make_unique<GlobalAvgPool2DLayer>()) {}

// The layer gives [C,N]; the model's next layer (Dense) takes [N,C] rows, as
// torch's adaptive_avg_pool2d(x, 1).flatten(1).
Tensor GlobalAvgPool2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input).Transpose();
}

Tensor GlobalAvgPool2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output.Transpose());
}

std::string GlobalAvgPool2DModule::GetName() const {
    return "GlobalAvgPool2D";
}

SqueezeExcitationModule::SqueezeExcitationModule(size_t channels, size_t squeeze_channels,
                                                 SqueezeExcitationOptions options)
    : channels_(channels), squeeze_channels_(squeeze_channels), options_(options) {
    if (channels_ == 0 || squeeze_channels_ == 0) {
        throw std::invalid_argument("SqueezeExcitation requires at least one channel and one squeeze channel");
    }
    if (options_.activation != ActivationType::ReLU && options_.activation != ActivationType::Hardswish &&
        options_.activation != ActivationType::Swish) {
        throw std::invalid_argument("SqueezeExcitation activation must be ReLU, Hardswish or Swish");
    }
    if (options_.gate != ActivationType::Sigmoid && options_.gate != ActivationType::Hardsigmoid) {
        throw std::invalid_argument("SqueezeExcitation gate must be Sigmoid or Hardsigmoid");
    }
    pool_ = std::make_unique<GlobalAvgPool2DLayer>();
    reduce_ = std::make_unique<LinearModule>(channels_, squeeze_channels_, options_.use_bias);
    expand_ = std::make_unique<LinearModule>(squeeze_channels_, channels_, options_.use_bias);
    activation_ = CreateActivation(options_.activation);
    gate_activation_ = CreateActivation(options_.gate);
}

Tensor SqueezeExcitationModule::Over(const std::vector<size_t>& shape) const {
    return gate_.Transpose().Reshape({1, 1, shape[2], shape[3]}).BroadcastTo(shape);
}

Tensor SqueezeExcitationModule::Forward(const Tensor& input) {
    const auto& shape = input.Shape();
    if (shape.size() != 4 || shape[2] != channels_) {
        throw std::invalid_argument("SqueezeExcitation expects [H,W,C,N] with C = " + std::to_string(channels_));
    }
    input_cache_ = input;
    // Squeeze: each channel's mean [C,N] as rows [N,C]; excite: one value per channel in (0, 1).
    MakeGate(pool_->Forward(input).Transpose());
    return input * Over(shape);
}

void SqueezeExcitationModule::MakeGate(const Tensor& squeezed) {
    reduce_out_ = reduce_->Forward(squeezed);
    expand_out_ = expand_->Forward(activation_->Forward(reduce_out_));
    gate_ = gate_activation_->Forward(expand_out_);
}

Tensor SqueezeExcitationModule::GateBackward(const Tensor& to_gate) {
    const Tensor to_reduced = expand_->Backward(gate_activation_->Backward(to_gate, expand_out_));
    return reduce_->Backward(activation_->Backward(to_reduced, reduce_out_));
}

Tensor SqueezeExcitationModule::Backward(const Tensor& grad_output) {
    if (grad_output.Shape() != input_cache_.Shape() || gate_.Shape().size() != 2) {
        throw std::invalid_argument("SqueezeExcitation: backward requires a matching forward pass");
    }
    // The map reaches the output directly (times the gate) and through the gate.
    const Tensor direct = grad_output * Over(grad_output.Shape());
    const Tensor to_gate = (grad_output * input_cache_).Sum(0, false).Sum(0, false).Transpose();  // [N,C]
    return direct + pool_->Backward(GateBackward(to_gate).Transpose());
}

std::map<std::string, Tensor> SqueezeExcitationModule::GetParameters() {
    std::map<std::string, Tensor> parameters;
    for (auto& [name, tensor] : reduce_->GetParameters()) parameters.emplace("reduce_" + name, tensor);
    for (auto& [name, tensor] : expand_->GetParameters()) parameters.emplace("expand_" + name, tensor);
    return parameters;
}

void SqueezeExcitationModule::SetParameters(const std::map<std::string, Tensor>& params) {
    std::map<std::string, Tensor> reduce, expand;
    for (const auto& [name, tensor] : params) {
        if (name.rfind("reduce_", 0) == 0) reduce.emplace(name.substr(7), tensor);
        if (name.rfind("expand_", 0) == 0) expand.emplace(name.substr(7), tensor);
    }
    if (!reduce.empty()) reduce_->SetParameters(reduce);
    if (!expand.empty()) expand_->SetParameters(expand);
}

std::map<std::string, Tensor> SqueezeExcitationModule::GetGradients() {
    std::map<std::string, Tensor> gradients;
    for (auto& [name, tensor] : reduce_->GetGradients()) gradients.emplace("reduce_" + name, tensor);
    for (auto& [name, tensor] : expand_->GetGradients()) gradients.emplace("expand_" + name, tensor);
    return gradients;
}

void SqueezeExcitationModule::ReleaseGradients() {
    reduce_->ReleaseGradients();
    expand_->ReleaseGradients();
}

size_t SqueezeExcitationModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    if (std::find(sample_input_shape.begin(), sample_input_shape.end(), 0) != sample_input_shape.end()) return 0;
    size_t elements = 3;
    for (const size_t dim : sample_input_shape) {
        if (elements > (std::numeric_limits<size_t>::max)() / dim)
            throw std::overflow_error("Module memory estimate out of range");
        elements *= dim;
    }
    return elements;
}

std::string SqueezeExcitationModule::GetName() const {
    // The paper's block keeps its short name; other choices are named.
    std::string name = "SqueezeExcitation(channels=" + std::to_string(channels_) +
        ", squeeze=" + std::to_string(squeeze_channels_);
    if (options_.activation != ActivationType::ReLU) name += ", activation=" + activation_->GetName();
    if (options_.gate != ActivationType::Sigmoid) name += ", gate=" + gate_activation_->GetName();
    if (!options_.use_bias) name += ", bias=off";
    return name + ")";
}

namespace {

// One value per row and channel [N,C] at every step of the sequence.
af::array OverSteps(const af::array& rows, const std::vector<size_t>& shape, SequenceTimeAxis axis) {
    if (axis == SequenceTimeAxis::BatchFirst) {
        return af::tile(af::moddims(rows, rows.dims(0), 1, rows.dims(1)), 1, static_cast<unsigned>(shape[1]));
    }
    return af::tile(af::moddims(af::transpose(rows), 1, rows.dims(1), rows.dims(0)), static_cast<unsigned>(shape[0]));
}

// The sum of a sequence over its steps, [N,C].
af::array SumOverSteps(const af::array& sequence, SequenceTimeAxis axis) {
    if (axis == SequenceTimeAxis::BatchFirst) {
        return af::moddims(af::sum(sequence, 1), sequence.dims(0), sequence.dims(2));
    }
    return af::transpose(af::moddims(af::sum(sequence, 0), sequence.dims(1), sequence.dims(2)));
}

// True at the row's own steps, for a sequence of `shape`.
af::array RealSteps(const SequenceLengths& lengths, const std::vector<size_t>& shape, SequenceTimeAxis axis) {
    const auto dim = [&](size_t i) { return static_cast<dim_t>(shape[i]); };
    return axis == SequenceTimeAxis::BatchFirst
               ? BatchFirstRealSteps(lengths, dim(0), dim(1), dim(2), "SequenceSqueezeExcitation")
               : TimeFirstRealSteps(lengths, dim(0), dim(1), dim(2), "SequenceSqueezeExcitation");
}

}  // namespace

SequenceSqueezeExcitationModule::SequenceSqueezeExcitationModule(size_t channels, size_t squeeze_channels,
                                                                 SqueezeExcitationOptions options,
                                                                 SequenceTimeAxis axis)
    : SqueezeExcitationModule(channels, squeeze_channels, options),
      mean_(std::make_unique<SequencePoolLayer>(SequencePoolStatistic::Mean, axis)) {}

std::string SequenceSqueezeExcitationModule::GetName() const {
    std::string name = "Sequence" + SqueezeExcitationModule::GetName();
    if (mean_->Axis() == SequenceTimeAxis::TimeFirst) name.insert(name.size() - 1, ", time first");
    return name;
}

Tensor SequenceSqueezeExcitationModule::Forward(const Tensor& input) {
    // The lengths serve this forward only (and its backward).
    forward_lengths_ = TakeSequenceLengths();
    const auto& shape = input.Shape();
    const bool time_first = mean_->Axis() == SequenceTimeAxis::TimeFirst;
    if (shape.size() != 3 || shape[time_first ? 1 : 2] != Channels()) {
        throw std::invalid_argument(std::string("SequenceSqueezeExcitation expects ") +
                                    (time_first ? "[T,C,N]" : "[N,T,C]") + " with C = " + std::to_string(Channels()));
    }
    mean_->SetSequenceLengths(forward_lengths_);
    MakeGate(mean_->Forward(input));
    try {
        af::array output = input.GetSemanticArray() * OverSteps(gate_.GetSemanticArray(), shape, mean_->Axis());
        if (forward_lengths_) {
            output = af::select(RealSteps(*forward_lengths_, shape, mean_->Axis()), output, 0.0);
        }
        output.eval();
        input_cache_ = input;
        return Tensor::FromSemanticArray(output, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(
            std::string("SequenceSqueezeExcitationModule::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor SequenceSqueezeExcitationModule::Backward(const Tensor& grad_output) {
    if (grad_output.Shape() != input_cache_.Shape() || gate_.Shape().size() != 2) {
        throw std::invalid_argument("SequenceSqueezeExcitation: backward requires a matching forward pass");
    }
    const auto& shape = input_cache_.Shape();
    try {
        const af::array g = grad_output.GetSemanticArray();
        // The sequence reaches the output directly (times the gate) and through the gate.
        af::array product = g * input_cache_.GetSemanticArray();
        af::array real;
        if (forward_lengths_) {
            real = RealSteps(*forward_lengths_, shape, mean_->Axis());
            product = af::select(real, product, 0.0);  // whatever the padded steps hold
        }
        af::array to_gate = SumOverSteps(product, mean_->Axis());
        to_gate.eval();
        const Tensor to_mean = GateBackward(Tensor::FromSemanticArray(to_gate, gate_.Shape()));
        af::array grad_input = g * OverSteps(gate_.GetSemanticArray(), shape, mean_->Axis()) +
                               mean_->Backward(to_mean).GetSemanticArray();
        if (forward_lengths_) grad_input = af::select(real, grad_input, 0.0);
        grad_input.eval();
        return Tensor::FromSemanticArray(grad_input, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(
            std::string("SequenceSqueezeExcitationModule::Backward failed on the ArrayFire device: ") + e.what());
    }
}

GlobalMaxPool2DModule::GlobalMaxPool2DModule()
    : layer_(std::make_unique<GlobalMaxPool2DLayer>()) {}

// As GlobalAvgPool2DModule: [C,N] from the layer, [N,C] rows for Dense.
Tensor GlobalMaxPool2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input).Transpose();
}

Tensor GlobalMaxPool2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output.Transpose());
}

std::string GlobalMaxPool2DModule::GetName() const {
    return "GlobalMaxPool2D";
}

SequencePoolModule::SequencePoolModule(SequencePoolStatistic statistic, SequenceTimeAxis axis, float std_epsilon)
    : layer_(std::make_unique<SequencePoolLayer>(statistic, axis, std_epsilon)) {}

// The lengths given for this Forward (none: every step is real); the layer
// keeps them for the Backward.
Tensor SequencePoolModule::Forward(const Tensor& input) {
    layer_->SetSequenceLengths(TakeSequenceLengths());
    return layer_->Forward(input);
}

Tensor SequencePoolModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

AttentivePoolModule::AttentivePoolModule(size_t channels, size_t attention_size, bool context, SequenceTimeAxis axis,
                                         float std_epsilon)
    : layer_(std::make_unique<AttentivePoolLayer>(channels, attention_size, context, axis, std_epsilon)) {}

// The lengths as SequencePoolModule's.
Tensor AttentivePoolModule::Forward(const Tensor& input) {
    layer_->SetSequenceLengths(TakeSequenceLengths());
    return layer_->Forward(input);
}

Tensor AttentivePoolModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

AdaptiveAvgPool2DModule::AdaptiveAvgPool2DModule(int out_h, int out_w)
    : layer_(std::make_unique<AdaptiveAvgPool2DLayer>(out_h, out_w)),
      out_h_(out_h),
      out_w_(out_w) {}

Tensor AdaptiveAvgPool2DModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor AdaptiveAvgPool2DModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

std::string AdaptiveAvgPool2DModule::GetName() const {
    return "AdaptiveAvgPool2D(" + std::to_string(out_h_) + "x" + std::to_string(out_w_) + ")";
}

} // namespace cyxwiz
