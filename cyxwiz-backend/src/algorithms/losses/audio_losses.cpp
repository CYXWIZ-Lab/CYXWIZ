// The losses that compare sounds (TOFIX251 251.21d): SI-SDR and the
// multi-resolution STFT loss. Both work on ArrayFire's (samples, clips) layout,
// give one value per clip, and share how a batch and its lengths are read.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/losses/audio.h"

#include "../audio_dsp_internal.h"
#include "loss_utils.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

constexpr const char* kSISDRName = "SI-SDR Loss";
constexpr const char* kStftName = "Multi-Resolution STFT Loss";
constexpr double kDecibels = 4.3429448190325182765;  // 10 / ln 10

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

bool IsClips(const std::vector<size_t>& shape) {
    return (shape.size() == 2 || (shape.size() == 3 && shape[2] == 1)) && shape[0] > 0 && shape[1] > 0;
}

af::array ToClips(const Tensor& tensor) {
    const auto& shape = tensor.Shape();
    return af::moddims(tensor.GetRowMajorFlatArray(), static_cast<dim_t>(shape[1]), static_cast<dim_t>(shape[0]));
}

// What both losses read: the two sounds, (samples, clips), and each clip's own
// samples, (1, clips) s32.
struct ClipPair {
    af::array prediction, target, own;
};

ClipPair ReadClips(const Tensor& predictions, const Tensor& targets, const SequenceLengths* lengths,
                   const std::string& name) {
    const auto& p = predictions.Shape();
    const auto& t = targets.Shape();
    if (predictions.GetDataType() != DataType::Float32 || targets.GetDataType() != DataType::Float32) {
        throw std::runtime_error(name + " only supports Float32 tensors");
    }
    if (!IsClips(p) || !IsClips(t)) {
        throw std::invalid_argument(name + ": predictions and targets must be sounds, [batch, samples] or [batch, "
                                           "samples, 1]; the predictions are " +
                                    ShapeText(p) + " and the targets " + ShapeText(t));
    }
    if (p[0] != t[0] || p[1] != t[1]) {
        throw std::invalid_argument(name + " compares sample by sample: the predictions " + ShapeText(p) +
                                    " and the targets " + ShapeText(t) + " must have the same batch and samples");
    }
    if (lengths && (lengths->Batch() != p[0] || lengths->MaxLength() != p[1])) {
        throw std::invalid_argument(name + ": the lengths are for " + std::to_string(lengths->Batch()) + " clips of " +
                                    std::to_string(lengths->MaxLength()) + " samples, and the predictions are " +
                                    ShapeText(p));
    }
    const auto clips = static_cast<dim_t>(p[0]);
    ClipPair pair;
    pair.own = lengths ? af::moddims(af::flat(lengths->Lengths().GetArray()).as(s32), 1, clips)
                       : af::constant(static_cast<int>(p[1]), 1, clips, s32);
    pair.prediction = audio::detail::KeepOwn(ToClips(predictions), pair.own);
    pair.target = audio::detail::KeepOwn(ToClips(targets), pair.own);
    return pair;
}

// The clips' losses, (1, clips), reduced.
Tensor Reduced(const af::array& per_clip, Reduction reduction) {
    af::array loss = loss_detail::ApplyReduction(af::flat(per_clip), reduction);
    loss.eval();
    return Tensor::FromSemanticArray(
        loss, {reduction == Reduction::None ? static_cast<size_t>(per_clip.elements()) : size_t{1}});
}

// What a clip's own gradient counts in the reduced loss's.
float ClipShare(Reduction reduction, dim_t clips) {
    return reduction == Reduction::Mean ? 1.0f / static_cast<float>(clips) : 1.0f;
}

Tensor GradientLike(const af::array& gradient, const Tensor& predictions) {
    return Tensor::FromRowMajorFlatArray(af::flat(gradient), predictions.Shape());
}

// ---- SI-SDR ----

// A value per clip on each of its samples.
af::array Across(const af::array& per_clip, dim_t samples) {
    return af::tile(per_clip, static_cast<unsigned>(samples));
}

// The clips less their own means, 0 after their own samples.
af::array LessMean(const af::array& clips, const af::array& own) {
    const af::array count = own.as(f32) + (own == 0).as(f32);
    return audio::detail::KeepOwn(clips - Across(af::sum(clips, 0) / count, clips.dims(0)), own);
}

// The sums the loss and its gradient are made of, one value per clip.
struct Projection {
    af::array power;     // |s|^2
    af::array heard;     // whether the target holds sound at all, b8
    af::array target;    // |s|^2 + eps
    af::array scale;     // a = <e, s> / (|s|^2 + eps)
    af::array matched;   // |a s|^2 + eps
    af::array residual;  // e - a s, (samples, clips)
    af::array error;     // |e - a s|^2 + eps
};

Projection Project(const ClipPair& pair, float eps) {
    const af::array& e = pair.prediction;
    const af::array& s = pair.target;
    Projection out;
    out.power = af::sum(s * s, 0);
    out.heard = out.power > eps;
    out.target = out.power + eps;
    out.scale = af::sum(e * s, 0) / out.target;
    out.matched = out.scale * out.scale * out.power + eps;
    out.residual = e - Across(out.scale, e.dims(0)) * s;
    out.residual.eval();
    out.error = af::sum(out.residual * out.residual, 0) + eps;
    return out;
}

ClipPair ReadForSISDR(const Tensor& predictions, const Tensor& targets, const SequenceLengths* lengths,
                      bool zero_mean) {
    ClipPair pair = ReadClips(predictions, targets, lengths, kSISDRName);
    if (zero_mean) {
        pair.prediction = LessMean(pair.prediction, pair.own);
        pair.target = LessMean(pair.target, pair.own);
    }
    return pair;
}

// ---- Multi-resolution STFT ----

audio::AudioFeatureSpec SpecOf(const StftResolution& resolution) {
    audio::AudioFeatureSpec spec;
    spec.n_fft = resolution.n_fft;
    spec.win_length = resolution.win_length;
    spec.hop_length = resolution.hop_length;
    spec.window = audio::WindowType::Hann;
    spec.center = true;
    spec.pad_mode = audio::PadMode::Reflect;
    return spec;
}

std::string ResolutionText(const StftResolution& r) {
    return "(n_fft " + std::to_string(r.n_fft) + ", win_length " + std::to_string(r.win_length) + ", hop_length " +
           std::to_string(r.hop_length) + ")";
}

// The sums over the bins and frames of each clip: (1, clips).
af::array PerClipSum(const af::array& values) {
    return af::sum(af::moddims(values, values.dims(0) * values.dims(1), values.dims(2)), 0);
}

// One resolution's loss of each clip, (1, clips), 0 for a clip without a frame.
// With `gradient`, that loss's gradient with respect to the prediction too.
af::array ResolutionLoss(const ClipPair& pair, const audio::AudioFeatureSpec& spec,
                         const MultiResolutionStftOptions& options, af::array* gradient) {
    const af::array spectrum = audio::Stft(pair.prediction, pair.own, spec);
    const af::array target = audio::Stft(pair.target, pair.own, spec);
    const dim_t bins = spectrum.dims(0), frames = spectrum.dims(1), clips = spectrum.dims(2);
    const auto magnitude = [&](const af::array& z) -> af::array {
        const af::array re = af::real(z), im = af::imag(z);
        const af::array m = af::sqrt(re * re + im * im + options.power_floor);
        m.eval();
        return m;
    };
    // After a clip's own frames both are the floor's root: no difference there.
    const af::array e = magnitude(spectrum), s = magnitude(target);
    const af::array own_frames = audio::detail::OwnFrames(pair.own, spec);
    const af::array own = audio::detail::OwnFrameMask(own_frames, bins, frames).as(f32);
    const af::array any = own_frames > 0;
    const af::array values = af::select(any, own_frames.as(f32) * static_cast<float>(bins), 1.0);
    // A target no louder than the floor has no size to compare with: the floor
    // alone would make the convergence hundreds of times any other clip's.
    const af::array target_power = PerClipSum(s * s * own);
    const af::array heard = any && target_power > 2.0f * options.power_floor * values;
    const af::array target_norm = af::select(heard, af::sqrt(target_power), 1.0);
    const af::array difference = e - s;
    const af::array distance = af::sqrt(PerClipSum(difference * difference));
    const af::array log_difference = af::log(e) - af::log(s);
    const af::array loss = af::select(heard, options.convergence_weight * distance / target_norm, 0.0) +
                           options.magnitude_weight * PerClipSum(af::abs(log_difference)) / values;
    loss.eval();
    if (!gradient) return loss;
    const auto everywhere = [&](const af::array& per_clip) {
        return af::tile(af::moddims(per_clip, 1, 1, clips), static_cast<unsigned>(bins), static_cast<unsigned>(frames));
    };
    // |S - E| has no slope where the two are equal; 0 there, as torch takes it.
    const af::array apart = heard && distance > 0.0f;
    const af::array convergence =
        af::select(apart, options.convergence_weight / (af::select(apart, distance, 1.0) * target_norm), 0.0);
    // dL/dE times dE/dX = X / E.
    const af::array slope = difference * everywhere(convergence) + loss_detail::SignLike(log_difference) *
                                                                       everywhere(options.magnitude_weight / values) / e;
    *gradient = audio::StftAdjoint(spectrum * (slope * own / e), pair.own, spec, pair.prediction.dims(0));
    return loss;
}

// `run` for every resolution, on groups of clips: what the spectra need does
// not grow with the batch.
template <typename Run>
void ForResolutions(const ClipPair& pair, const std::vector<StftResolution>& resolutions, const Run& run) {
    const dim_t samples = pair.prediction.dims(0);
    for (const StftResolution& resolution : resolutions) {
        const audio::AudioFeatureSpec spec = SpecOf(resolution);
        const int64_t frames = audio::FrameCount(spec, samples);
        if (frames < 1) {
            throw std::invalid_argument(std::string(kStftName) + ": clips of " + std::to_string(samples) +
                                        " samples are too short for the resolution " + ResolutionText(resolution) +
                                        ", which needs more than n_fft / 2; use longer clips or smaller resolutions");
        }
        audio::detail::InClipBlocks(pair.prediction.dims(1), frames * spec.n_fft, [&](const af::seq& group) {
            const ClipPair part{pair.prediction(af::span, group), pair.target(af::span, group),
                                pair.own(af::span, group)};
            run(part, spec, group);
        });
    }
}

}  // namespace

SISDRLoss::SISDRLoss(bool zero_mean, float eps, Reduction reduction)
    : Loss(reduction), zero_mean_(zero_mean), eps_(eps) {
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument(std::string(kSISDRName) + ": eps must be a number above 0, got " +
                                    std::to_string(eps));
    }
}

Tensor SISDRLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    try {
        const Projection p = Project(ReadForSISDR(predictions, targets, lengths_.get(), zero_mean_), eps_);
        const af::array decibels = static_cast<float>(kDecibels) * (af::log(p.error) - af::log(p.matched));
        return Reduced(af::select(p.heard, decibels, 0.0), reduction_);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("SISDRLoss::Forward", e);
    }
}

Tensor SISDRLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    try {
        const ClipPair pair = ReadForSISDR(predictions, targets, lengths_.get(), zero_mean_);
        const Projection p = Project(pair, eps_);
        const dim_t samples = pair.prediction.dims(0), clips = pair.prediction.dims(1);
        // d |e - a s|^2 = 2 (r - <r, s> / t s) de with r = e - a s and t = |s|^2 +
        // eps; d |a s|^2 = 2 a |s|^2 / t s de. <r, s> is a eps, but summed from
        // the r there is it also takes out what rounding a left in r, which is
        // all of r where the prediction is the target.
        const af::array of_error = af::sum(p.residual * pair.target, 0) / p.target / p.error;
        const af::array of_matched = p.scale * p.power / p.target / p.matched;
        const af::array gradient =
            af::select(Across(p.heard, samples),
                       p.residual / Across(p.error, samples) - pair.target * Across(of_error + of_matched, samples), 0.0);
        const float factor = static_cast<float>(2.0 * kDecibels) * ClipShare(reduction_, clips);
        // The mean taken off the prediction takes the gradient's own mean off.
        return GradientLike(factor * (zero_mean_ ? LessMean(gradient, pair.own) : gradient), predictions);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("SISDRLoss::Backward", e);
    }
}

std::vector<StftResolution> DefaultStftResolutions(int sample_rate) {
    if (sample_rate < 1000) {
        throw std::invalid_argument(std::string(kStftName) + ": the default resolutions need a sample rate of at least "
                                                             "1000 Hz, got " +
                                    std::to_string(sample_rate));
    }
    const auto samples = [&](int64_t ms) { return static_cast<int>((sample_rate * ms + 500) / 1000); };
    constexpr int64_t kWindowAndHop[][2] = {{25, 5}, {50, 10}, {10, 2}};  // ms
    std::vector<StftResolution> out;
    for (const auto& ms : kWindowAndHop) {
        StftResolution resolution{1, samples(ms[0]), samples(ms[1])};
        while (resolution.n_fft < resolution.win_length) resolution.n_fft *= 2;
        out.push_back(resolution);
    }
    return out;
}

MultiResolutionStftLoss::MultiResolutionStftLoss(std::vector<StftResolution> resolutions,
                                                 const MultiResolutionStftOptions& options, Reduction reduction)
    : Loss(reduction), resolutions_(std::move(resolutions)), options_(options) {
    const auto refuse = [](const std::string& why) {
        throw std::invalid_argument(std::string(kStftName) + ": " + why);
    };
    if (resolutions_.empty()) refuse("give at least one resolution (n_fft, win_length, hop_length)");
    for (const StftResolution& resolution : resolutions_) {
        const std::string error = audio::ValidateSpec(SpecOf(resolution));
        if (!error.empty()) refuse("the resolution " + ResolutionText(resolution) + " cannot be used: " + error);
    }
    const auto weight = [&](float value, const char* what) {
        if (!std::isfinite(value) || value < 0.0f)
            refuse(std::string(what) + " must be a number of 0 or more, got " + std::to_string(value));
    };
    weight(options_.convergence_weight, "convergence_weight");
    weight(options_.magnitude_weight, "magnitude_weight");
    if (options_.convergence_weight == 0.0f && options_.magnitude_weight == 0.0f)
        refuse("convergence_weight and magnitude_weight are both 0, so there is nothing to learn from");
    if (!std::isfinite(options_.power_floor) || options_.power_floor <= 0.0f)
        refuse("power_floor must be a number above 0, got " + std::to_string(options_.power_floor));
}

Tensor MultiResolutionStftLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    try {
        const ClipPair pair = ReadClips(predictions, targets, lengths_.get(), kStftName);
        af::array per_clip = af::constant(0.0f, 1, pair.prediction.dims(1), f32);
        ForResolutions(pair, resolutions_,
                       [&](const ClipPair& part, const audio::AudioFeatureSpec& spec, const af::seq& group) {
                           per_clip(af::span, group) += ResolutionLoss(part, spec, options_, nullptr);
                           per_clip.eval();
                       });
        return Reduced(per_clip / static_cast<float>(resolutions_.size()), reduction_);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("MultiResolutionStftLoss::Forward", e);
    }
}

Tensor MultiResolutionStftLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    try {
        const ClipPair pair = ReadClips(predictions, targets, lengths_.get(), kStftName);
        af::array total = af::constant(0.0f, pair.prediction.dims(), f32);
        ForResolutions(pair, resolutions_,
                       [&](const ClipPair& part, const audio::AudioFeatureSpec& spec, const af::seq& group) {
                           af::array gradient;
                           ResolutionLoss(part, spec, options_, &gradient);
                           total(af::span, group) += gradient;
                           total.eval();
                       });
        const float factor =
            ClipShare(reduction_, pair.prediction.dims(1)) / static_cast<float>(resolutions_.size());
        return GradientLike(total * factor, predictions);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("MultiResolutionStftLoss::Backward", e);
    }
}

}  // namespace cyxwiz
