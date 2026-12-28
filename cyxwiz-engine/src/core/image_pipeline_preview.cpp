#include "image_pipeline_preview.h"

#include <cyxwiz/tensor.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace cyxwiz {

PreviewPicture ReadSourceThumbnail(const std::string& path, int longest) {
    PreviewPicture d;
    try {
        // 8-bit BGR, as the Engine shows colour. EXIF orientation is ignored, as
        // training, the index and the viewer read the pixels as stored: a phone
        // photo shows here the way the model gets it.
        cv::Mat image = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (image.empty()) return {};
        const double scale = std::min(1.0, static_cast<double>(longest) / std::max(image.cols, image.rows));
        d.width = std::max(1, static_cast<int>(image.cols * scale + 0.5));
        d.height = std::max(1, static_cast<int>(image.rows * scale + 0.5));
        if (image.cols != d.width || image.rows != d.height)
            cv::resize(image, image, cv::Size(d.width, d.height), 0, 0, cv::INTER_AREA);
        d.rgba.resize(static_cast<size_t>(d.width) * d.height * 4);
        cv::Mat rgba(d.height, d.width, CV_8UC4, d.rgba.data());
        cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    } catch (const cv::Exception&) {
        return {};
    }
    return d;
}

namespace {

const char* kTimes = " \xC3\x97 ";

std::string Number(float v) {
    char out[32];
    std::snprintf(out, sizeof(out), "%g", v);
    return out;
}

const char* ModeName(ResizeMode mode) {
    switch (mode) {
        case ResizeMode::AspectFit: return "fit";
        case ResizeMode::AspectFill: return "fill";
        case ResizeMode::Center: return "center";
        default: return "exact";
    }
}

// Rows [1, shape.Size()] in 0..1 -> RGBA bytes: one picture, or a sheet's tiles.
PreviewPicture Picture(const Tensor& rows, const image::ImageShape& shape, const ImageChannelLayout& channels) {
    PreviewPicture p;
    p.width = static_cast<int>(shape.width);
    p.height = static_cast<int>(shape.height);
    ImageSheet sheet =
        BuildImageSheet(rows.ReadData<float>(), shape.height, shape.width, shape.channels, channels, SheetRange::Unit);
    if (sheet.tiles.empty()) return p;
    p.rgba = std::move(sheet.tiles.front().rgba);
    p.first_name = std::move(sheet.tiles.front().name);
    p.more.assign(std::make_move_iterator(sheet.tiles.begin() + 1), std::make_move_iterator(sheet.tiles.end()));
    return p;
}

// "12 x 8", or "12 x 8 x 4 (R, G, B, edges)" for a sheet.
std::string SizeText(const image::ImageShape& shape, const ImageChannelLayout& channels) {
    std::string text = std::to_string(shape.width) + kTimes + std::to_string(shape.height);
    if (shape.channels != 1 && shape.channels != 3)
        text += kTimes + std::to_string(shape.channels) + " (" + JoinedChannelNames(channels.names) + ")";
    return text;
}

// What one draw did, in words.
std::string DrawText(const image::ImageOp& op, const image::ImageOpDraws& d) {
    using K = image::ImageOpKind;
    switch (op.kind) {
        case K::HorizontalFlip: return !d.apply.empty() && d.apply[0] ? "flipped" : "not flipped";
        case K::VerticalFlip: return !d.apply.empty() && d.apply[0] ? "flipped upside down" : "not flipped upside down";
        case K::Rotate:
            return d.angle.empty() || d.angle[0] == 0.0f ? "not rotated" : "rotated " + Number(std::round(d.angle[0] * 10.0f) / 10.0f) + " degrees";
        case K::RandomCrop:
            return d.top.empty() ? "cropped" : "cropped at " + std::to_string(d.top[0]) + ", " + std::to_string(d.left[0]);
        case K::ColorJitter: {
            if (d.factors.empty() || d.factors[0].size() < 4) return "colours changed";
            const auto& f = d.factors[0];
            return "brightness " + Number(std::round(f[0] * 100.0f) / 100.0f) + ", contrast " +
                   Number(std::round(f[1] * 100.0f) / 100.0f);
        }
        case K::Erase:
            return d.box_height.empty() || d.box_height[0] == 0 ? "nothing erased"
                                                                 : "erased " + std::to_string(d.box_height[0]) + kTimes +
                                                                       std::to_string(d.box_width[0]);
        case K::RandAugment:
        case K::AutoAugment:
        case K::TrivialAugment: {
            // The ops this draw picked.
            static const char* kOps[] = {"Identity", "Shear X", "Shear Y", "Translate X", "Translate Y", "Rotate",
                                         "Brightness", "Color", "Contrast", "Sharpness", "Posterize", "Solarize",
                                         "Autocontrast", "Equalize", "Invert"};
            std::string picks;
            if (!d.order.empty())
                for (int id : d.order[0])
                    if (id > 0 && id < image::kAugmentOps) picks += (picks.empty() ? "" : ", ") + std::string(kOps[id]);
            return picks.empty() ? "unchanged" : picks;
        }
        case K::AugMix:
            return d.weights.empty() ? "mixed" : "image weight " + Number(std::round(d.weights[0][0] * 100.0f) / 100.0f);
        case K::RandomResizedCrop:
            return d.box_height.empty() ? "cropped" : "box " + std::to_string(d.box_height[0]) + kTimes +
                                                          std::to_string(d.box_width[0]);
        case K::RandomAffine: {
            if (d.factors.empty() || d.factors[0].size() < 4) return "unchanged";
            const auto& f = d.factors[0];
            return "rotated " + Number(std::round(f[0] * 10.0f) / 10.0f) + " degrees, scale " +
                   Number(std::round(f[3] * 100.0f) / 100.0f);
        }
        case K::RandomPerspective: return !d.apply.empty() && d.apply[0] ? "tilted" : "not tilted";
        case K::GaussianNoise: return "noise added";
        case K::RandomGrayscale: return !d.apply.empty() && d.apply[0] ? "gray" : "in colour";
        default: return "";
    }
}

}  // namespace

uint32_t PreviewSeedOf(const std::string& path) {
    uint32_t hash = 2166136261u;
    for (const unsigned char c : path) hash = (hash ^ c) * 16777619u;
    return hash;
}

PreparedImageSpec OwnSizePreviewSpec(int width, int height, int longest) {
    PreparedImageSpec spec;
    if (width <= 0 || height <= 0 || longest <= 0) return spec;
    const double scale = std::min(1.0, static_cast<double>(longest) / std::max(width, height));
    spec.width = std::max(1, static_cast<int>(std::lround(width * scale)));
    spec.height = std::max(1, static_cast<int>(std::lround(height * scale)));
    spec.mode = ResizeMode::Exact;
    return spec;
}

std::string ImageStepsKey(const PreparedImageSpec& spec, const image::ImageAugmentation& augmentation,
                          const std::vector<CvImageStep>& cv_steps) {
    std::string key = std::to_string(spec.width) + "x" + std::to_string(spec.height) + ModeName(spec.mode);
    for (const auto& op : augmentation.ops) {
        key += "|" + std::to_string(static_cast<int>(op.kind));
        for (float v : {static_cast<float>(op.height), static_cast<float>(op.width), static_cast<float>(op.padding),
                        op.probability, op.max_angle, static_cast<float>(op.interpolation), op.brightness, op.contrast,
                        op.saturation, op.hue, static_cast<float>(op.kernel_size), op.sigma,
                        static_cast<float>(op.morphology), static_cast<float>(op.erase_method),
                        static_cast<float>(op.cutout_size), op.scale_min, op.scale_max, op.ratio_min, op.ratio_max,
                        op.value, static_cast<float>(op.num_ops), static_cast<float>(op.magnitude), op.translate_x,
                        op.translate_y, op.zoom_min, op.zoom_max, op.shear_x_min, op.shear_x_max, op.shear_y_min,
                        op.shear_y_max, op.fill, op.distortion, op.noise_mean, op.clip ? 1.0f : 0.0f,
                        static_cast<float>(op.policy), static_cast<float>(op.magnitude_bins),
                        static_cast<float>(op.severity), static_cast<float>(op.mixture_width),
                        static_cast<float>(op.chain_depth), op.alpha})
            key += "," + Number(v);
    }
    for (const auto& step : cv_steps)
        key += "|cv" + std::to_string(step.position) + CvImageStepIdentity(step).dump();
    return key;
}

ImagePipelinePreview PreviewImagePipeline(const std::string& path, const PreparedImageSpec& spec,
                                          const image::ImageAugmentation& augmentation,
                                          const std::vector<CvImageStep>& cv_steps, int draws, uint32_t seed) {
    ImagePipelinePreview out;
    if (spec.width <= 0 || spec.height <= 0) {
        out.error = "The graph has no Resize node.";
        return out;
    }
    image::ImageShape shape{static_cast<size_t>(spec.height), static_cast<size_t>(spec.width), 3};
    std::vector<uint8_t> decoded(shape.Size());
    if (!DecodePreparedImage(path, spec, decoded.data())) {
        out.error = "This file cannot be read as an image.";
        return out;
    }
    try {
        std::vector<float> rows(decoded.size());
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = decoded[i] / 255.0f;
        Tensor x({1, shape.Size()}, rows.data());
        ImageChannelLayout channels = DecodedChannelLayout(shape.channels);
        out.decoded = Picture(x, shape, channels);
        out.decoded.title = "Resize " + std::to_string(spec.width) + kTimes + std::to_string(spec.height);
        out.decoded.detail = std::string(ModeName(spec.mode)) + ", once";

        const ImageTransformSplit split = SplitFixedImageTransforms(augmentation, cv_steps);
        std::mt19937 rng(seed);
        for (const auto& step : split.fixed) {
            const auto* cv_step = std::get_if<CvImageStep>(&step);
            const std::string why = cv_step ? ValidateCvImageStep(*cv_step, shape)
                                            : image::ValidateImageOp(std::get<image::ImageOp>(step), shape);
            if (!why.empty()) {
                out.error = FixedImageStepText(step) + ": " + why;
                return out;
            }
            if (cv_step) {
                // On uint8, as the prepared set stores it.
                const float* values = x.ReadData<float>();
                std::vector<uint8_t> in(shape.Size());
                for (size_t i = 0; i < in.size(); ++i)
                    in[i] = static_cast<uint8_t>(std::lround(std::clamp(values[i], 0.0f, 1.0f) * 255.0f));
                const image::ImageShape after = CvImageShapeAfter(*cv_step, shape);
                std::vector<uint8_t> result(after.Size());
                std::string failed;
                if (!ApplyCvImageStep(*cv_step, shape, in.data(), result.data(), &failed)) {
                    out.error = failed;
                    return out;
                }
                std::vector<float> pixels(result.size());
                for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = result[i] / 255.0f;
                x = Tensor({1, after.Size()}, pixels.data());
                shape = after;
            } else {
                const auto& op = std::get<image::ImageOp>(step);
                const auto none = image::DrawImageOp(op, shape, 1, false, rng);
                x = image::ApplyImageOp(op, none, shape, x);
                shape = image::ImageShapeAfter(op, shape);
            }
            channels = ChannelLayoutAfter(step, channels, shape.channels);
            PreviewPicture p = Picture(x, shape, channels);
            p.title = FixedImageStepText(step);
            p.detail = SizeText(shape, channels) + (cv_step ? ", once on the CPU" : ", once");
            out.fixed.push_back(std::move(p));
        }
        for (const auto& op : split.per_batch.ops) out.random_ops.push_back(ImageOpText(op));
        if (split.per_batch.ops.empty()) return out;
        for (int d = 0; d < draws; ++d) {
            std::mt19937 draw_rng(seed + 1 + static_cast<uint32_t>(d));
            Tensor y = x;
            image::ImageShape s = shape;
            ImageChannelLayout drawn_channels = channels;
            std::string detail;
            for (const auto& op : split.per_batch.ops) {
                const std::string why = image::ValidateImageOp(op, s);
                if (!why.empty()) {
                    out.error = ImageOpText(op) + ": " + why;
                    return out;
                }
                const auto drawn = image::DrawImageOp(op, s, 1, true, draw_rng);
                y = image::ApplyImageOp(op, drawn, s, y);
                s = image::ImageShapeAfter(op, s);
                drawn_channels = ChannelLayoutAfter(FixedImageStep{op}, drawn_channels, s.channels);
                const std::string text = DrawText(op, drawn);
                if (!text.empty()) detail += (detail.empty() ? "" : ", ") + text;
            }
            PreviewPicture p = Picture(y, s, drawn_channels);
            p.title = "Draw " + std::to_string(d + 1);
            p.detail = detail;
            out.draws.push_back(std::move(p));
        }
    } catch (const std::exception& e) {
        out.error = e.what();
    }
    return out;
}

}  // namespace cyxwiz
