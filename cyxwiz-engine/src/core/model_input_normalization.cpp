#include "model_input_normalization.h"
#include "normalize_divisor.h"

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
                           const std::vector<size_t>& input_shape, const std::vector<std::string>& feature_names) {
    if (const std::string refusal = ModelInputNormalizationRefusal(trained); !refusal.empty())
        throw std::invalid_argument(refusal);
    if (!trained.has_normalization) return raw;
    const std::vector<size_t>& shape = raw.Shape();
    if (shape.empty() || raw.NumElements() == 0) return raw;
    const size_t rows = shape.front();
    const size_t features = raw.NumElements() / std::max<size_t>(1, rows);
    // One mean and std per feature: its own column's (Each column, a table's),
    // or its channel's (the channel is last, a channel without values taking
    // the one pair); else the one pair for every value.
    std::vector<float> mean, scale;
    if (trained.norm_per_column) {
        if (trained.norm_channel_mean.size() != features || trained.norm_channel_std.size() != features)
            throw std::invalid_argument("This model's Normalize keeps values for " +
                                        std::to_string(trained.norm_channel_mean.size()) + " columns, but the rows "
                                        "have " + std::to_string(features) + " features");
        if (const std::string change = ColumnNamesChange(trained.norm_channel_names, feature_names); !change.empty())
            throw std::invalid_argument(change);
        mean = trained.norm_channel_mean;
        for (const float sd : trained.norm_channel_std) scale.push_back(NormalizeDivisor(sd));
    } else {
        const size_t channels = input_shape.size() == 3 ? input_shape[2] : 0;
        const bool per_channel =
            channels > 0 && !trained.norm_channel_mean.empty() && !trained.norm_channel_std.empty();
        if (!per_channel) {
            af::array flat = raw.GetRowMajorFlatArray();
            flat = (flat - trained.norm_mean) / NormalizeDivisor(trained.norm_std);
            return Tensor::FromRowMajorFlatArray(flat, shape);
        }
        mean.assign(features, 0.0f);
        scale.assign(features, 1.0f);
        for (size_t f = 0; f < features; ++f) {
            const size_t c = f % channels;
            const bool own = c < trained.norm_channel_mean.size() && c < trained.norm_channel_std.size();
            mean[f] = own ? trained.norm_channel_mean[c] : trained.norm_mean;
            scale[f] = NormalizeDivisor(own ? trained.norm_channel_std[c] : trained.norm_std);
        }
    }
    const af::array m(static_cast<dim_t>(features), mean.data());
    const af::array s(static_cast<dim_t>(features), scale.data());
    af::array flat = raw.GetRowMajorFlatArray();
    flat = (flat - af::tile(m, static_cast<unsigned>(rows))) / af::tile(s, static_cast<unsigned>(rows));
    return Tensor::FromRowMajorFlatArray(flat, shape);
}

}  // namespace cyxwiz
