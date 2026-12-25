// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Layers that work on sound inside a network, on the DSP core
// (cyxwiz/audio_dsp.h).

#include "api_export.h"
#include "audio_dsp.h"
#include "sequence_lengths.h"
#include "sequential.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

/**
 * @brief Apply Mask: a sound's spectrum times a mask, back to sound. What a
 * network that removes noise ends with: it makes the mask, and learns through
 * the sound that comes out.
 *
 * Two inputs, in pin order, both float32: Mask [batch, frames, columns], Sound
 * [batch, samples, 1]. Returns [batch, samples, 1]: audio::InverseStft(mask x
 * audio::Stft(sound)) with the spec's n_fft, win_length, hop_length, window,
 * center and pad_mode (nothing else of the spec is read). `frames` is
 * audio::FrameCount(spec, samples). The columns are, with bins = n_fft / 2 + 1:
 *   Magnitude: bins, one real factor per bin; the sound keeps its phase.
 *   Complex:   2 x bins, the factor's real parts, then its imaginary parts.
 * A mask of ones (Complex: real parts 1, imaginary parts 0) gives the sound
 * back, up to the end of its last frame; the samples after that are 0, as
 * torch.istft's. The mask is used as it is: the layer before it bounds it (a
 * Sigmoid, a Tanh). With a hop of half the window a clip's last samples can be
 * divided by a window close to 0, so an error there in the mask grows; a hop of
 * a quarter of the window or less avoids it.
 *
 * Settings that cannot bring sound back (audio::ValidateInverseStft) are
 * refused by the constructor with std::invalid_argument.
 *
 * BackwardInputs returns the gradients of the mask and of the sound. A graph
 * runtime cannot tell a layer that an input needs no gradient, so
 * SetSoundGradient(false) does: the sound's is then an empty tensor and is not
 * computed, for a sound that comes straight from the data.
 *
 * Only the two inputs are kept for the backward, which transforms the sound
 * again. Both passes go through the batch in groups of clips, so what they need
 * beside their inputs and results does not grow with the batch.
 *
 * Lengths (SequenceLengthsBySlotReader, one forward): slot kSoundLengthsSlot,
 * the sound's samples; the mask's frames follow from them. Each clip then gives
 * what it gives alone, and 0 after its own samples; what the mask holds after a
 * clip's own frames is not read. Without them every sample is real. A clip too
 * short for a frame gives 0.
 */
class CYXWIZ_API ApplyMaskModule : public Module, public SequenceLengthsBySlotReader {
public:
    enum class MaskKind { Magnitude, Complex };
    static constexpr size_t kSoundLengthsSlot = 0;

    explicit ApplyMaskModule(const audio::AudioFeatureSpec& spec, MaskKind kind = MaskKind::Magnitude);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    size_t InputCount() const override { return 2; }
    Tensor ForwardInputs(const std::vector<Tensor>& inputs) override;
    std::vector<Tensor> BackwardInputs(const Tensor& grad_output) override;
    std::string GetName() const override;

    size_t SequenceLengthSlots() const override { return 1; }
    void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) override;

    // Whether BackwardInputs computes the sound's gradient; true until set.
    void SetSoundGradient(bool wanted) { sound_gradient_ = wanted; }
    bool SoundGradient() const { return sound_gradient_; }

    const audio::AudioFeatureSpec& Spec() const { return spec_; }
    MaskKind Kind() const { return kind_; }
    // The mask's columns: bins, or 2 x bins for a Complex mask.
    size_t MaskColumns() const;

private:
    audio::AudioFeatureSpec spec_;
    MaskKind kind_;
    bool sound_gradient_ = true;
    std::shared_ptr<const SequenceLengths> sound_lengths_;  // for the next forward only
    // The last forward's, for its backward.
    Tensor mask_;
    Tensor sound_;
    std::shared_ptr<const SequenceLengths> used_lengths_;
};

}  // namespace cyxwiz
