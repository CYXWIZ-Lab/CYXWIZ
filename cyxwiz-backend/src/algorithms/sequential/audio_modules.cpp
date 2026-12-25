// Apply Mask (TOFIX251 251.21d): the mask a network makes for a sound's
// spectrum, multiplied in and transformed back to sound, with the exact
// gradients of both inputs. Complex values stay inside: the mask and its
// gradient are real tensors, a complex one as real parts, then imaginary parts.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <cyxwiz/audio_layers.h>

#include "../audio_dsp_internal.h"

#include <arrayfire.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

[[noreturn]] void RefuseInput(const std::string& why) { throw std::invalid_argument("Apply Mask's " + why); }

[[noreturn]] void ThrowDeviceError(const char* what, const af::exception& e) {
    throw std::runtime_error(std::string("Apply Mask: ") + what + " failed on the ArrayFire device: " + e.what());
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

// A [batch, samples, 1] tensor as (samples, clips).
af::array Clips(const Tensor& sound) {
    const auto& shape = sound.Shape();
    return af::moddims(sound.GetRowMajorFlatArray(), static_cast<dim_t>(shape[1]), static_cast<dim_t>(shape[0]));
}

Tensor FromClips(const af::array& clips, const std::vector<size_t>& shape) {
    return Tensor::FromRowMajorFlatArray(af::flat(clips), shape);
}

// A [batch, frames, columns] tensor as (columns, frames, clips).
af::array Columns(const Tensor& mask) {
    const auto& shape = mask.Shape();
    return af::moddims(mask.GetRowMajorFlatArray(), static_cast<dim_t>(shape[2]), static_cast<dim_t>(shape[1]),
                       static_cast<dim_t>(shape[0]));
}

// Each clip's own samples, s32.
af::array OwnSamples(const SequenceLengths* lengths, dim_t samples, dim_t clips) {
    if (!lengths) return af::constant(static_cast<int>(samples), clips, s32);
    return af::flat(lengths->Lengths().GetArray()).as(s32);
}

// The mask as one factor per bin: real, or complex from its two halves.
af::array Factors(const af::array& mask, ApplyMaskModule::MaskKind kind) {
    if (kind == ApplyMaskModule::MaskKind::Magnitude) return mask;
    const double bins = static_cast<double>(mask.dims(0) / 2);
    return af::complex(mask(af::seq(0.0, bins - 1.0), af::span, af::span),
                       mask(af::seq(bins, 2.0 * bins - 1.0), af::span, af::span));
}

}  // namespace

ApplyMaskModule::ApplyMaskModule(const audio::AudioFeatureSpec& spec, MaskKind kind) : spec_(spec), kind_(kind) {
    const std::string error = audio::ValidateInverseStft(spec);
    if (!error.empty()) throw std::invalid_argument("Apply Mask: " + error);
}

size_t ApplyMaskModule::MaskColumns() const {
    return static_cast<size_t>(spec_.Bins()) * (kind_ == MaskKind::Complex ? 2 : 1);
}

Tensor ApplyMaskModule::Forward(const Tensor& /*input*/) {
    throw std::invalid_argument("Apply Mask needs its Mask and Sound inputs (ForwardInputs)");
}

Tensor ApplyMaskModule::Backward(const Tensor& /*grad_output*/) {
    throw std::invalid_argument("Apply Mask returns one gradient per input (BackwardInputs)");
}

void ApplyMaskModule::SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) {
    if (slot != kSoundLengthsSlot) {
        throw std::out_of_range("Apply Mask reads 1 lengths (the sound's samples), not slot " + std::to_string(slot));
    }
    sound_lengths_ = std::move(lengths);
}

Tensor ApplyMaskModule::ForwardInputs(const std::vector<Tensor>& inputs) {
    // For this forward only, also when it refuses its inputs.
    const std::shared_ptr<const SequenceLengths> lengths = std::exchange(sound_lengths_, nullptr);
    if (inputs.size() != 2) {
        throw std::invalid_argument("Apply Mask takes 2 inputs (Mask, Sound), got " + std::to_string(inputs.size()));
    }
    const Tensor& mask = inputs[0];
    const Tensor& sound = inputs[1];
    const auto& mask_shape = mask.Shape();
    const auto& shape = sound.Shape();
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] != 1 ||
        sound.GetDataType() != DataType::Float32) {
        RefuseInput("Sound must be float32 [batch, samples, 1], got " + ShapeText(shape));
    }
    if (mask_shape.size() != 3 || mask.GetDataType() != DataType::Float32) {
        RefuseInput("Mask must be float32 [batch, frames, " + std::to_string(MaskColumns()) + "], got " +
                    ShapeText(mask_shape));
    }
    const auto samples = static_cast<dim_t>(shape[1]), clips = static_cast<dim_t>(shape[0]);
    const int64_t frames = audio::FrameCount(spec_, samples);
    const std::string settings = "n_fft " + std::to_string(spec_.n_fft) + ", win_length " +
                                 std::to_string(spec_.WinLength()) + ", hop_length " +
                                 std::to_string(spec_.HopLength()) + (spec_.center ? ", center" : ", no center");
    if (frames < 1) {
        RefuseInput("Sound of " + std::to_string(samples) + " samples is too short for one frame (" + settings + ")");
    }
    if (mask_shape[0] != shape[0]) {
        RefuseInput("Mask " + ShapeText(mask_shape) + " and Sound " + ShapeText(shape) + " need the same batch");
    }
    if (mask_shape[1] != static_cast<size_t>(frames)) {
        RefuseInput("Mask has " + std::to_string(mask_shape[1]) + " frames, and a Sound of " +
                    std::to_string(samples) + " samples has " + std::to_string(frames) + " (" + settings +
                    "): make the mask from a spectrogram with the same settings");
    }
    if (mask_shape[2] != MaskColumns()) {
        RefuseInput("Mask has " + std::to_string(mask_shape[2]) + " columns, and n_fft " +
                    std::to_string(spec_.n_fft) + " needs " + std::to_string(MaskColumns()) +
                    (kind_ == MaskKind::Complex ? " (a complex mask: each bin's real part, then each imaginary part)"
                                                : " (a magnitude mask: one factor per bin)"));
    }
    if (lengths && (lengths->Batch() != shape[0] || lengths->MaxLength() != shape[1])) {
        RefuseInput("sound lengths are for [" + std::to_string(lengths->Batch()) + " clips, " +
                    std::to_string(lengths->MaxLength()) + " samples], its Sound is " + ShapeText(shape));
    }
    try {
        const af::array waves = Clips(sound), columns = Columns(mask);
        const af::array own = OwnSamples(lengths.get(), samples, clips);
        af::array out(samples, clips, f32);
        audio::detail::InClipBlocks(clips, frames * spec_.n_fft, [&](const af::seq& group) {
            const af::array of = own(group);
            const af::array spectra =
                audio::Stft(waves(af::span, group), of, spec_) * Factors(columns(af::span, af::span, group), kind_);
            out(af::span, group) = audio::InverseStft(spectra, of, spec_, samples);
            out.eval();
        });
        mask_ = mask;
        sound_ = sound;
        used_lengths_ = lengths;
        return FromClips(out, shape);
    } catch (const af::exception& e) {
        ThrowDeviceError("the masked sound", e);
    }
}

std::vector<Tensor> ApplyMaskModule::BackwardInputs(const Tensor& grad_output) {
    if (sound_.Shape().size() != 3) throw std::runtime_error("Apply Mask's backward needs a forward first");
    const auto& shape = sound_.Shape();
    if (grad_output.Shape() != shape || grad_output.GetDataType() != DataType::Float32) {
        RefuseInput("output gradient must be float32 " + ShapeText(shape) + ", got " + ShapeText(grad_output.Shape()));
    }
    const auto samples = static_cast<dim_t>(shape[1]), clips = static_cast<dim_t>(shape[0]);
    try {
        const af::array waves = Clips(sound_), columns = Columns(mask_), gradient = Clips(grad_output);
        const af::array own = OwnSamples(used_lengths_.get(), samples, clips);
        af::array of_mask(columns.dims(), f32), of_sound;
        if (sound_gradient_) of_sound = af::array(samples, clips, f32);
        audio::detail::InClipBlocks(clips, columns.dims(1) * spec_.n_fft, [&](const af::seq& group) {
            const af::array of = own(group);
            // Y = M X: with G the gradient of Y, conj(X) G is the mask's (its
            // real part alone for a real mask) and conj(M) G the spectrum's.
            const af::array g = audio::InverseStftAdjoint(gradient(af::span, group), of, spec_);
            g.eval();
            const af::array d = af::conjg(audio::Stft(waves(af::span, group), of, spec_)) * g;
            of_mask(af::span, af::span, group) =
                kind_ == MaskKind::Complex ? af::join(0, af::real(d), af::imag(d)) : af::real(d);
            of_mask.eval();
            if (!sound_gradient_) return;
            const af::array m = Factors(columns(af::span, af::span, group), kind_);
            const af::array of_spectrum = g * (kind_ == MaskKind::Complex ? af::conjg(m) : m);
            of_sound(af::span, group) = audio::StftAdjoint(of_spectrum, of, spec_, samples);
            of_sound.eval();
        });
        return {Tensor::FromRowMajorFlatArray(af::flat(of_mask), mask_.Shape()),
                sound_gradient_ ? FromClips(of_sound, shape) : Tensor()};
    } catch (const af::exception& e) {
        ThrowDeviceError("the gradient", e);
    }
}

std::string ApplyMaskModule::GetName() const { return "ApplyMask"; }

}  // namespace cyxwiz
