#include "model_input_normalization.h"

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>

namespace cyxwiz {

std::string ModelInputNormalizationRefusal(const GraphPreprocessingConfig& trained) {
    if (trained.NormalizeMeasuresAtRunStart())
        return "This model keeps no Normalize values measured on its training rows, so rows cannot be scaled as it "
               "saw them: train it again";
    return {};
}

Tensor NormalizeModelInput(const Tensor& raw, const GraphPreprocessingConfig& trained,
                           const std::vector<size_t>& input_shape) {
    if (const std::string refusal = ModelInputNormalizationRefusal(trained); !refusal.empty())
        throw std::invalid_argument(refusal);
    if (!trained.has_normalization) return raw;
    const std::vector<size_t>& shape = raw.Shape();
    if (shape.empty() || raw.NumElements() == 0) return raw;
    const size_t rows = shape.front();
    const size_t features = raw.NumElements() / std::max<size_t>(1, rows);
    const size_t channels = input_shape.size() == 3 ? input_shape[2] : 0;
    const bool per_channel = channels > 0 && !trained.norm_channel_mean.empty() && !trained.norm_channel_std.empty();
    if (!per_channel) {
        if (trained.norm_std == 0.0f) return raw;
        af::array flat = raw.GetRowMajorFlatArray();
        flat = (flat - trained.norm_mean) / trained.norm_std;
        return Tensor::FromRowMajorFlatArray(flat, shape);
    }
    // One mean and std per feature from its channel (the channel is last), a
    // channel without values taking the one pair; a std of 0 leaves it as it is.
    std::vector<float> mean(features, 0.0f), scale(features, 1.0f);
    for (size_t f = 0; f < features; ++f) {
        const size_t c = f % channels;
        const bool own = c < trained.norm_channel_mean.size() && c < trained.norm_channel_std.size();
        const float m = own ? trained.norm_channel_mean[c] : trained.norm_mean;
        const float sd = own ? trained.norm_channel_std[c] : trained.norm_std;
        if (sd == 0.0f) continue;
        mean[f] = m;
        scale[f] = sd;
    }
    const af::array m(static_cast<dim_t>(features), mean.data());
    const af::array s(static_cast<dim_t>(features), scale.data());
    af::array flat = raw.GetRowMajorFlatArray();
    flat = (flat - af::tile(m, static_cast<unsigned>(rows))) / af::tile(s, static_cast<unsigned>(rows));
    return Tensor::FromRowMajorFlatArray(flat, shape);
}

}  // namespace cyxwiz
