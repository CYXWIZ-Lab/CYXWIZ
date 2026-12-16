#include "image_pixels.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace cyxwiz {

namespace {

bool HasPixels(const ImagePixels& pixels) {
    return pixels.width > 0 && pixels.height > 0 &&
           static_cast<uint64_t>(pixels.width) * pixels.height <= pixels.rgba.size() / 4;
}

uint8_t Luminance(const uint8_t* p) {
    const float y = 0.2989f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    return static_cast<uint8_t>(std::clamp(std::lround(y), 0L, 255L));
}

void Finish(ChannelHistogram& h, double sum, double sum_sq, uint64_t n) {
    if (n == 0) return;
    h.mean = sum / static_cast<double>(n);
    h.std_dev = std::sqrt(std::max(0.0, sum_sq / static_cast<double>(n) - h.mean * h.mean));
}

}  // namespace

ImagePixels DecodeImagePixels(const std::string& path) {
    ImagePixels out;
    try {
        cv::Mat image = cv::imread(path, cv::IMREAD_UNCHANGED);
        if (image.empty()) {
            out.error = "This file cannot be read as an image.";
            return out;
        }
        // More than 4 channels (a multi-band TIFF): its first three as colour.
        if (image.channels() > 4) {
            cv::Mat three(image.rows, image.cols, CV_MAKETYPE(image.depth(), 3));
            const int pairs[] = {0, 0, 1, 1, 2, 2};
            cv::mixChannels(&image, 1, &three, 1, pairs, 3);
            image = three;
        }
        out.channels = image.channels();
        out.bits = image.depth() == CV_16U ? 16 : (image.depth() == CV_32F || image.depth() == CV_64F) ? 32 : 8;
        if (image.depth() == CV_16U) image.convertTo(image, CV_8U, 1.0 / 257.0);
        else if (image.depth() == CV_32F || image.depth() == CV_64F) image.convertTo(image, CV_8U, 255.0);
        else if (image.depth() != CV_8U) image.convertTo(image, CV_8U);
        out.width = image.cols;
        out.height = image.rows;
        out.rgba.resize(image.total() * 4);
        cv::Mat rgba(image.rows, image.cols, CV_8UC4, out.rgba.data());
        switch (image.channels()) {
            case 1: cv::cvtColor(image, rgba, cv::COLOR_GRAY2RGBA); break;
            case 2: {  // grey + alpha
                const int pairs[] = {0, 0, 0, 1, 0, 2, 1, 3};
                cv::mixChannels(&image, 1, &rgba, 1, pairs, 4);
                break;
            }
            case 4: cv::cvtColor(image, rgba, cv::COLOR_BGRA2RGBA); break;
            default: cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA); break;
        }
    } catch (const cv::Exception& e) {
        out = {};
        out.error = std::string("This file cannot be read as an image: ") + e.what();
    }
    return out;
}

ImageDisplay MakeImageDisplay(const ImagePixels& pixels, int max_side) {
    ImageDisplay out;
    if (!HasPixels(pixels)) return out;
    const int side = std::max(pixels.width, pixels.height);
    const bool shrink = max_side > 0 && side > max_side;
    // Integer scaling avoids dropping a pixel when the long side rounds
    // just below the exact texture limit.
    const auto scaled = [&](int length) {
        return shrink ? std::max(1, static_cast<int>(static_cast<int64_t>(length) * max_side / side)) : length;
    };
    out.width = scaled(pixels.width);
    out.height = scaled(pixels.height);
    ImagePixels shown;
    if (shrink) {
        const cv::Mat full(pixels.height, pixels.width, CV_8UC4, const_cast<uint8_t*>(pixels.rgba.data()));
        shown.width = out.width;
        shown.height = out.height;
        shown.channels = pixels.channels;
        shown.rgba.resize(static_cast<size_t>(out.width) * out.height * 4);
        cv::Mat small(out.height, out.width, CV_8UC4, shown.rgba.data());
        cv::resize(full, small, small.size(), 0, 0, cv::INTER_AREA);
    }
    const ImagePixels& source = shrink ? shown : pixels;
    out.luminance = PlaneRgba(source, ImagePlane::Luminance);
    if (pixels.HasAlpha()) out.alpha = PlaneRgba(source, ImagePlane::Alpha);
    if (shrink) out.colour = std::move(shown.rgba);
    else out.colour = pixels.rgba;
    return out;
}

ImageHistograms ComputeHistograms(const ImagePixels& pixels) {
    ImageHistograms h;
    if (!HasPixels(pixels)) return h;
    const uint64_t n = static_cast<uint64_t>(pixels.width) * static_cast<uint64_t>(pixels.height);
    ChannelHistogram* channel[5] = {&h.red, &h.green, &h.blue, &h.luminance, &h.alpha};
    double sum[5] = {}, sum_sq[5] = {};
    const int count = pixels.HasAlpha() ? 5 : 4;
    for (uint64_t i = 0; i < n; ++i) {
        const uint8_t* p = pixels.rgba.data() + i * 4;
        const uint8_t value[5] = {p[0], p[1], p[2], Luminance(p), p[3]};
        for (int c = 0; c < count; ++c) {
            ++channel[c]->bins[value[c] / (256 / kHistogramBins)];
            sum[c] += value[c];
            sum_sq[c] += static_cast<double>(value[c]) * value[c];
        }
    }
    for (int c = 0; c < count; ++c) Finish(*channel[c], sum[c], sum_sq[c], n);
    return h;
}

std::vector<uint8_t> PlaneRgba(const ImagePixels& pixels, ImagePlane plane) {
    if (!HasPixels(pixels)) return {};
    const size_t n = static_cast<size_t>(pixels.width) * static_cast<size_t>(pixels.height);
    std::vector<uint8_t> out(n * 4, 255);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = pixels.rgba.data() + i * 4;
        const uint8_t v = plane == ImagePlane::Luminance ? Luminance(p) : p[3];
        out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = v;
    }
    return out;
}

}  // namespace cyxwiz
