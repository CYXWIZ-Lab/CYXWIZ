#include "cyxwiz/layers/gradient_values.h"

#include "cyxwiz/sequential.h"

#include <arrayfire.h>

namespace cyxwiz {
namespace {

thread_local int weights_from_file = 0;

template <typename... Kinds>
bool ReleaseAsOneOf(Module& module) {
    const auto release = [&](auto* kind) {
        if (kind) kind->ReleaseGradients();
        return kind != nullptr;
    };
    return (release(dynamic_cast<Kinds*>(&module)) || ...);
}

}  // namespace

Tensor ZerosOnDemand(const std::vector<size_t>& shape) {
    dim_t count = 1;
    for (const size_t dim : shape) count *= static_cast<dim_t>(dim);
    if (shape.empty() || count == 0) return Tensor(shape, DataType::Float32);
    // Not evaluated: ArrayFire keeps the number and the size only
    return Tensor::FromRowMajorFlatArray(af::constant(0.0f, af::dim4(count), f32), shape);
}

void ReleaseGradientValues(std::initializer_list<Tensor*> gradients) {
    for (Tensor* gradient : gradients)
        if (!gradient->Shape().empty()) *gradient = ZerosOnDemand(gradient->Shape());
}

void ReleaseGradientValues(std::vector<Tensor>& gradients) {
    for (Tensor& gradient : gradients) ReleaseGradientValues({&gradient});
}

WeightsFromFileScope::WeightsFromFileScope() { ++weights_from_file; }
WeightsFromFileScope::~WeightsFromFileScope() { --weights_from_file; }
bool WeightsFromFileScope::Active() { return weights_from_file > 0; }

// Not a virtual function of Module: that would change the shape of a class
// plugins derive from, and every built plugin would have to be built again.
bool ReleaseModuleGradients(Module& module) {
    return ReleaseAsOneOf<Conv1DModule, Conv2DModule, DepthwiseConv2DModule, ConvTranspose2DModule, Conv3DModule,
                          AttentivePoolModule, LinearModule, CosineDenseModule, SqueezeExcitationModule,
                          TimeDistributedDenseModule, EmbeddingModule, TiedOutputProjectionModule,
                          SequenceFeatureFusionModule, LearnedPositionalEmbeddingModule, LSTMModule, GRUModule, RNNModule,
                          TransformerEncoderModule, TransformerDecoderModule, MultiHeadAttentionModule,
                          CrossAttentionModule, LinearAttentionModule, PReLUModule, BatchNormModule, LayerNormModule,
                          RMSNormModule, GroupNormModule, InstanceNorm2DModule, BatchNorm2DModule,
                          SequenceBatchNormModule>(module);
}

}  // namespace cyxwiz
