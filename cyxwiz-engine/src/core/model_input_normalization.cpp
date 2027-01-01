#include "model_input_normalization.h"
#include "normalize_divisor.h"

#include <arrayfire.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz {

std::string ModelInputNormalizationRefusal(const GraphPreprocessingConfig& trained) {
    if (trained.NormalizeMeasuresAtRunStart())
        return "This model keeps no Normalize values measured on its training rows, so rows cannot be scaled as it "
               "saw them: train it again";
    if (trained.has_normalization && trained.norm_per_channel && trained.norm_per_column)
        return "Normalize cannot use both image channels and table columns";
    return {};
}

Tensor NormalizeModelInput(const Tensor& raw, const GraphPreprocessingConfig& trained,
                           const std::vector<size_t>& input_shape, const std::vector<std::string>& feature_names) {
    if (const std::string refusal = ModelInputNormalizationRefusal(trained); !refusal.empty())
        throw std::invalid_argument(refusal);
    if (!trained.has_normalization) return raw;
    const std::vector<size_t>& shape = raw.Shape();
    const size_t elements = raw.NumElements();
    if (raw.GetDataType() != DataType::Float32)
        throw std::invalid_argument("Normalize needs Float32 features");
    if (shape.empty() || elements == 0) return raw;
    if (elements > static_cast<size_t>((std::numeric_limits<dim_t>::max)()))
        throw std::overflow_error("Normalize input exceeds the ArrayFire element limit");
    const size_t rows = shape.front();
    const size_t features = elements / rows;
    const size_t channels = input_shape.size() == 3 ? input_shape[2] : 0;
    if (trained.norm_per_column && shape.size() != 2)
        throw std::invalid_argument("Each column requires table rows [rows, features]");
    if (!feature_names.empty() && feature_names.size() != features)
        throw std::invalid_argument("Normalize needs one name per feature column when names are supplied");
    // Measured and compiled channel pairs describe a specific HWC layout.
    // Legacy callers supplying only vectors may provide a partial final group.
    if ((trained.norm_per_channel || trained.norm_statistics == "per_channel" || trained.norm_statistics == "imagenet") &&
        (!channels || trained.norm_channel_mean.size() != channels || trained.norm_channel_std.size() != channels ||
         features % channels != 0 || (shape.size() > 2 && shape.back() != channels)))
        throw std::invalid_argument("Normalize channel statistics require matching channels in an HWC input");
    const bool per_channel = !trained.norm_per_column && channels > 0 &&
                             !trained.norm_channel_mean.empty() && !trained.norm_channel_std.empty();
    if (!trained.norm_per_column && !per_channel) {
        if (!std::isfinite(trained.norm_mean)) throw std::invalid_argument("Normalize needs a finite mean");
        const af::array flat = (raw.GetRowMajorFlatArray() - trained.norm_mean) / NormalizeDivisor(trained.norm_std);
        return Tensor::FromRowMajorFlatArray(flat, shape);
    }

    // In flat HWC rows the same channel values repeat for each pixel.
    // A partial channel group must restart at channel zero on the next row.
    const size_t width = per_channel && features % channels == 0 ? channels : features;
    const size_t groups = features / width;
    if (rows > (std::numeric_limits<unsigned>::max)() || groups > (std::numeric_limits<unsigned>::max)())
        throw std::overflow_error("Normalize row or channel repeats exceed the ArrayFire tile limit");
    std::vector<float> channel_mean, scale;
    const float* mean = trained.norm_channel_mean.data();
    if (trained.norm_per_column) {
        if (trained.norm_channel_mean.size() != features || trained.norm_channel_std.size() != features)
            throw std::invalid_argument("This model's Normalize keeps values for " +
                                        std::to_string(trained.norm_channel_mean.size()) + " columns, but the rows "
                                        "have " + std::to_string(features) + " features");
        if (!trained.norm_channel_names.empty() && trained.norm_channel_names.size() != features)
            throw std::invalid_argument("Normalize needs one name per feature column when names are supplied");
        if (const std::string change = ColumnNamesChange(trained.norm_channel_names, feature_names); !change.empty())
            throw std::invalid_argument(change);
    }
    const bool direct = trained.norm_per_column ||
                        (width <= channels && width <= trained.norm_channel_mean.size() &&
                         width <= trained.norm_channel_std.size());
    const float* divisor = trained.norm_channel_std.data();
    if (direct) {
        // Fitted scales are already valid. Copy only if a legacy std needs
        // NormalizeDivisor's fallback, never once per row.
        for (size_t c = 0; c < width; ++c) {
            if (!std::isfinite(mean[c])) throw std::invalid_argument("Normalize needs a finite mean");
            const float sd = NormalizeDivisor(divisor[c]);
            if (sd != divisor[c]) {
                if (scale.empty()) scale.assign(divisor, divisor + width);
                scale[c] = sd;
            }
        }
        if (!scale.empty()) divisor = scale.data();
    } else {
        channel_mean.reserve(width);
        scale.reserve(width);
        for (size_t f = 0; f < width; ++f) {
            const size_t c = f % channels;
            const bool own = c < trained.norm_channel_mean.size() && c < trained.norm_channel_std.size();
            const float value = own ? trained.norm_channel_mean[c] : trained.norm_mean;
            if (!std::isfinite(value)) throw std::invalid_argument("Normalize needs a finite mean");
            channel_mean.push_back(value);
            scale.push_back(NormalizeDivisor(own ? trained.norm_channel_std[c] : trained.norm_std));
        }
        mean = channel_mean.data();
        divisor = scale.data();
    }
    const af::array m(static_cast<dim_t>(width), mean);
    const af::array s(static_cast<dim_t>(width), divisor);
    const af::array values = af::moddims(raw.GetRowMajorFlatArray(), static_cast<dim_t>(width),
                                         static_cast<dim_t>(groups), static_cast<dim_t>(rows));
    const auto repeat = [&](const af::array& a) {
        return af::tile(a, 1U, static_cast<unsigned>(groups), static_cast<unsigned>(rows));
    };
    return Tensor::FromRowMajorFlatArray((values - repeat(m)) / repeat(s), shape);
}

}  // namespace cyxwiz
