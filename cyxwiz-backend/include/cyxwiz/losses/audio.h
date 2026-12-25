// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Losses that compare a sound with the sound it should be. Predictions and
// targets are float32 clips, [batch, samples] or [batch, samples, 1] each; the
// gradient has the predictions' shape.
//
// Each clip gives one loss from its own samples, so a clip's loss is the one it
// gives alone, whatever its batch and its padding. Reduction: Mean is the mean
// over the clips, each counting once whatever its length; Sum their sum; None
// the loss of each clip, [batch]. Given the clips' lengths (SequenceLengthReader,
// kept until the next SetSequenceLengths; null clears them), what a clip holds
// after its own samples is not read and gets a gradient of 0. A clip of no
// samples counts 0.

#include "cyxwiz/losses/loss_base.h"
#include "cyxwiz/sequence_lengths.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

/**
 * @brief SI-SDR loss (scale-invariant signal to distortion ratio, Le Roux et al.
 * 2019), in dB and negative, so that lower is better: with e the prediction, s
 * the target and a = <e, s> / (|s|^2 + eps),
 *
 *   loss = -10 log10((|a s|^2 + eps) / (|e - a s|^2 + eps)).
 *
 * The prediction's level does not matter (a s is the part of e that is the
 * target), so nothing holds the output to the target's level. zero_mean takes
 * each clip's mean off both first, as the paper does for recordings with a
 * constant offset; off by default.
 *
 * Finite everywhere, as is its gradient: a prediction equal to the target gives
 * -10 log10((|s|^2 + eps) / eps), the lowest loss it can have; a silent
 * prediction gives 0 with gradient 0. A silent target, |s|^2 <= eps, has no
 * level to compare with: that clip counts 0 with gradient 0, whatever the
 * prediction (the formula alone would give up to 110 dB there and outweigh the
 * other clips). A loss that sees the level teaches silence; the multi-resolution
 * STFT loss does.
 */
class CYXWIZ_API SISDRLoss : public Loss, public SequenceLengthReader {
public:
    // Throws std::invalid_argument for an eps that is not a number above 0.
    explicit SISDRLoss(bool zero_mean = false, float eps = 1e-8f, Reduction reduction = Reduction::Mean);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "SISDR"; }

    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) override { lengths_ = std::move(lengths); }

    bool ZeroMean() const { return zero_mean_; }
    float Eps() const { return eps_; }

private:
    bool zero_mean_;
    float eps_;
    std::shared_ptr<const SequenceLengths> lengths_;
};

// One STFT of the multi-resolution loss, in samples.
struct StftResolution {
    int n_fft = 1024;
    int win_length = 400;
    int hop_length = 80;
};

// The three resolutions of Parallel WaveGAN (Yamamoto et al. 2020) as times,
// at a sample rate: windows of 25, 50 and 10 ms every 5, 10 and 2 ms, rounded to
// whole samples, with n_fft the next power of two at or above the window. Throws
// std::invalid_argument for a rate below 1000 Hz.
CYXWIZ_API std::vector<StftResolution> DefaultStftResolutions(int sample_rate);

struct MultiResolutionStftOptions {
    float convergence_weight = 1.0f;  // of the spectral convergence
    float magnitude_weight = 1.0f;    // of the log magnitude difference
    float power_floor = 1e-7f;        // added to re^2 + im^2, on a sound's scale of -1 .. 1
};

/**
 * @brief Multi-resolution STFT loss (Parallel WaveGAN, Yamamoto et al. 2020):
 * how far the spectrograms of prediction and target are apart, at several
 * window lengths at once, so that no single trade of time against frequency is
 * learned.
 *
 * At each resolution, with S and E the magnitudes of target and prediction,
 * sqrt(re^2 + im^2 + power_floor), over a clip's own frames:
 *
 *   convergence_weight x |S - E| / |S|          (|.| the root of the sum of squares)
 *   + magnitude_weight x mean |log S - log E|,
 *
 * and a clip's loss is the mean over the resolutions. The floor keeps both terms
 * and the gradient finite where a sound is silent; where S = E the gradient is
 * 0. A target whose mean power at a resolution is not above the floor has no
 * size to compare with: its convergence counts 0 there, and the log magnitudes
 * alone teach the prediction to be silent. The STFT is
 * torch.stft's with a periodic Hann window, center and reflect padding, each clip
 * at its own end.
 *
 * A resolution needs clips longer than n_fft / 2 samples. A batch shorter than
 * that is refused; a shorter clip in a longer batch has no frame there, and that
 * resolution counts 0 in its mean.
 */
class CYXWIZ_API MultiResolutionStftLoss : public Loss, public SequenceLengthReader {
public:
    // Throws std::invalid_argument for no resolution, a resolution that
    // audio::ValidateSpec refuses, a weight below 0, two weights of 0, or a floor
    // that is not above 0.
    explicit MultiResolutionStftLoss(std::vector<StftResolution> resolutions,
                                     const MultiResolutionStftOptions& options = {},
                                     Reduction reduction = Reduction::Mean);

    Tensor Forward(const Tensor& predictions, const Tensor& targets) override;
    Tensor Backward(const Tensor& predictions, const Tensor& targets) override;
    std::string GetName() const override { return "MultiResolutionStft"; }

    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) override { lengths_ = std::move(lengths); }

    const std::vector<StftResolution>& Resolutions() const { return resolutions_; }
    const MultiResolutionStftOptions& Options() const { return options_; }

private:
    std::vector<StftResolution> resolutions_;
    MultiResolutionStftOptions options_;
    std::shared_ptr<const SequenceLengths> lengths_;
};

}  // namespace cyxwiz
