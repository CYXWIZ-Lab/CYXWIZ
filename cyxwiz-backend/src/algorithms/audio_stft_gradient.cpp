// The short-time Fourier transform and its inverse inside a network
// (cyxwiz/audio_dsp.h): each clip on its own samples, as if it were alone, and
// the gradients of both, which are their adjoints.
//
// The four are made of the same steps: a clip padded at its own ends, frames cut
// out of it or added up into it, the window, the real FFT. An adjoint takes them
// back to front, each turned round: PadOwn and UnpadOwn, InFrameBlocks and
// AddFrameBlocks, DeviceRfft and DeviceIrfft with BinWeights.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "audio_dsp_internal.h"
#include "device_fft.h"

#include <arrayfire.h>

#include <algorithm>
#include <functional>
#include <string>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::KeepOwn;
using detail::OwnFrameMask;
using detail::Refuse;

namespace {

af::seq Rows(dim_t first, dim_t count) {
    return af::seq(static_cast<double>(first), static_cast<double>(first + count - 1));
}

// A row (1, clips) for each of `rows` rows.
af::array Across(const af::array& row, dim_t rows) { return af::tile(row, static_cast<unsigned>(rows)); }

// A batch of clips, and what of it is each clip's own.
struct Batch {
    dim_t samples = 0, clips = 0, frames = 0;
    dim_t pad = 0;              // samples put before a clip and after its end
    af::array own, own_frames;  // (1, clips) s32
};

Batch BatchOf(const AudioFeatureSpec& spec, int64_t samples, dim_t clips, const af::array& lengths) {
    Batch batch;
    batch.samples = static_cast<dim_t>(samples);
    batch.clips = clips;
    batch.frames = detail::FramesOf(spec, batch.samples);
    batch.pad = spec.center ? spec.n_fft / 2 : 0;
    batch.own = detail::WithinRow(detail::PerClip(lengths, clips, "lengths", s32), 0, samples);
    batch.own_frames = detail::OwnFrames(batch.own, spec);
    return batch;
}

void RequireSpectra(const af::array& spectra, const AudioFeatureSpec& spec, const Batch& batch,
                    const std::string& what) {
    if (!spectra.iscomplex()) Refuse(what + " must hold complex values, as Stft gives");
    if (spectra.dims(0) != spec.Bins() || spectra.dims(1) != batch.frames || spectra.dims(3) != 1)
        Refuse(what + " is " + std::to_string(spectra.dims(0)) + " x " + std::to_string(spectra.dims(1)) + " x " +
               std::to_string(spectra.dims(2)) + " (bins, frames, clips); clips of " + std::to_string(batch.samples) +
               " samples have " + std::to_string(spec.Bins()) + " bins and " + std::to_string(batch.frames) +
               " frames with these settings");
}

// The clips with `pad` samples more before them and after their own ends, as
// pad_mode says: (samples + 2 pad, clips). No own frame reads what comes after.
af::array PadOwn(const af::array& clips, const Batch& batch, PadMode mode) {
    if (batch.pad == 0) return KeepOwn(clips, batch.own);
    const dim_t rows = batch.samples + 2 * batch.pad;
    if (mode == PadMode::Reflect) return detail::MirrorOwn(clips, batch.own, batch.pad, rows, false);
    const af::array kept = KeepOwn(clips, batch.own);
    const af::array zeros = af::constant(0.0f, batch.pad, batch.clips, f32);
    const af::array padded = af::join(0, zeros, kept, zeros);
    if (mode == PadMode::Constant) return padded;
    detail::RequireIndexable(kept.elements(), "a waveform batch");
    const af::array last = detail::WithinRow(batch.own - 1, 0, batch.samples - 1) +
                           af::range(af::dim4(1, batch.clips), 1, s32) * static_cast<int>(batch.samples);
    const af::array end = af::moddims(af::lookup(af::flat(kept), af::flat(last)), 1, batch.clips);
    const af::array at = af::range(af::dim4(rows, batch.clips), 0, s32) - static_cast<int>(batch.pad);
    return af::select(at < 0, Across(kept(0, af::span), rows),
                      af::select(at < Across(batch.own, rows), padded, Across(end, rows)));
}

// PadOwn's adjoint: the gradient of the padded clips (samples + 2 pad, clips),
// each value added to the sample it was copied from: (samples, clips).
af::array UnpadOwn(const af::array& padded, const Batch& batch, PadMode mode) {
    if (batch.pad == 0) return KeepOwn(padded, batch.own);
    const dim_t rows = padded.dims(0);
    const int pad = static_cast<int>(batch.pad);
    const af::dim4 shape(batch.samples, batch.clips);
    af::array out = padded(Rows(batch.pad, batch.samples), af::span);
    const af::array before_end = Across(batch.own, batch.samples) - 1 - af::range(shape, 0, s32);
    if (mode == PadMode::Reflect) {
        // Sample i also stands i places before the clip (i = 1 .. pad), and
        // sample own - 1 - k also k places after its last one (k = 1 .. pad).
        out(Rows(1, batch.pad), af::span) += af::flip(padded(Rows(0, batch.pad), af::span), 0);
        detail::RequireIndexable(padded.elements(), "a padded waveform batch");
        const af::array mirrored = before_end >= 1 && before_end <= pad;
        const af::array from = (Across(batch.own, batch.samples) + (pad - 1) + before_end) * mirrored.as(s32) +
                               af::range(shape, 1, s32) * static_cast<int>(rows);
        out += af::select(mirrored, af::moddims(af::lookup(af::flat(padded), af::flat(from)), shape), 0.0);
    } else if (mode == PadMode::Replicate) {
        const af::array at = af::range(padded.dims(), 0, s32) - pad;
        const af::array after = af::sum(af::select(at >= Across(batch.own, rows), padded, 0.0), 0);
        out(0, af::span) += af::sum(padded(Rows(0, batch.pad), af::span), 0);
        out += af::select(before_end == 0, Across(after, batch.samples), 0.0);
    }
    return KeepOwn(out, batch.own);
}

af::array Windowed(const af::array& framed, const AudioFeatureSpec& spec) {
    return framed *
           af::tile(FftWindow(spec), 1, static_cast<unsigned>(framed.dims(1)), static_cast<unsigned>(framed.dims(2)));
}

// InFrameBlocks turned round: `make` gives the frames first .. first + n - 1,
// (n_fft, n, clips), and they are added up a hop apart into (samples + 2 pad,
// clips), 0 where no frame reaches. In the same blocks.
af::array AddFrameBlocks(const Batch& batch, const AudioFeatureSpec& spec,
                         const std::function<af::array(dim_t first, dim_t n)>& make) {
    const dim_t hop = spec.HopLength();
    const dim_t at_once = std::max<dim_t>(1, detail::kBlockValues / (spec.n_fft * batch.clips));
    af::array out = af::constant(0.0f, batch.samples + 2 * batch.pad, batch.clips, f32);
    for (dim_t first = 0; first < batch.frames; first += at_once) {
        const af::array added = detail::OverlapAdd(make(first, std::min(at_once, batch.frames - first)), hop);
        out(Rows(first * hop, added.dims(0)), af::span) += added;
        out.eval();
    }
    return out;
}

// The own frames of `spectra` as sound, windowed and added up.
af::array AddSpectra(const af::array& spectra, const Batch& batch, const AudioFeatureSpec& spec) {
    return AddFrameBlocks(batch, spec, [&](dim_t first, dim_t n) -> af::array {
        const af::array framed = DeviceIrfft(spectra(af::span, Rows(first, n), af::span), spec.n_fft);
        // Selected, not multiplied by 0: a frame after a clip's own may hold NaN.
        return Windowed(af::select(OwnFrameMask(batch.own_frames, spec.n_fft, n, first), framed, 0.0), spec);
    });
}

// The own frames of `padded` (PadOwn's shape), windowed and transformed; 0 after them.
af::array SpectraOf(const af::array& padded, const Batch& batch, const AudioFeatureSpec& spec) {
    const af::array spectra =
        detail::InFrameBlocks(padded, batch.frames, spec.n_fft, spec.HopLength(),
                              [&](const af::array& framed) -> af::array { return DeviceRfft(Windowed(framed, spec)); });
    return spectra * OwnFrameMask(batch.own_frames, spec.Bins(), batch.frames).as(f32);
}

// 1 over the squared windows of a clip's own frames added up, at its own
// samples; 0 after them, and where no frame reaches (InverseStft gives 0 there).
af::array OverEnvelope(const Batch& batch, const AudioFeatureSpec& spec) {
    const af::array window = FftWindow(spec);
    const af::array squares = window * window;
    const af::array sums = AddFrameBlocks(batch, spec, [&](dim_t first, dim_t n) -> af::array {
        return af::tile(squares, 1, static_cast<unsigned>(n), static_cast<unsigned>(batch.clips)) *
               OwnFrameMask(batch.own_frames, spec.n_fft, n, first).as(f32);
    });
    const af::array envelope = sums(Rows(batch.pad, batch.samples), af::span);
    const af::array reached = envelope >= detail::kSmallestEnvelope &&
                              af::range(envelope.dims(), 0, s32) < Across(batch.own, batch.samples);
    return af::select(reached, 1.0f / envelope, 0.0);
}

// Weights for every bin of (bins, frames, clips): `once` for the bins that a
// real signal's whole transform holds once (0, and the last of an even n_fft),
// `twice` for the others, whose conjugates are its other half.
af::array BinWeights(const AudioFeatureSpec& spec, const Batch& batch, double once, double twice) {
    const af::array bin = af::range(af::dim4(spec.Bins()), 0, s32);
    const af::array alone = spec.n_fft % 2 == 0 ? bin == 0 || bin == spec.n_fft / 2 : bin == 0;
    const af::array weights = alone.as(f32) * static_cast<float>(once - twice) + static_cast<float>(twice);
    return af::tile(weights, 1, static_cast<unsigned>(batch.frames), static_cast<unsigned>(batch.clips));
}

void RequireInvertible(const AudioFeatureSpec& spec) {
    const std::string error = ValidateInverseStft(spec);
    if (!error.empty()) Refuse(error);
}

}  // namespace

af::array Stft(const af::array& waveforms, const af::array& lengths, const AudioFeatureSpec& spec) {
    detail::RequireValid(spec);
    const af::array clips = AsClips(waveforms);
    const Batch batch = BatchOf(spec, clips.dims(0), clips.dims(1), lengths);
    return SpectraOf(PadOwn(clips, batch, spec.pad_mode), batch, spec);
}

af::array StftAdjoint(const af::array& gradient, const af::array& lengths, const AudioFeatureSpec& spec,
                      int64_t samples) {
    detail::RequireValid(spec);
    const Batch batch = BatchOf(spec, samples, gradient.dims(2), lengths);
    RequireSpectra(gradient, spec, batch, "the spectrum's gradient");
    // A frame's gradient is the sum over the bins k <= n_fft / 2 of
    // Re(G_k exp(2 pi i k n / n_fft)); DeviceIrfft counts the bins between the
    // ends twice and divides by n_fft.
    const af::array weighted =
        gradient.as(c32) * BinWeights(spec, batch, static_cast<double>(spec.n_fft), 0.5 * spec.n_fft);
    return UnpadOwn(AddSpectra(weighted, batch, spec), batch, spec.pad_mode);
}

af::array InverseStft(const af::array& spectra, const af::array& lengths, const AudioFeatureSpec& spec,
                      int64_t samples) {
    RequireInvertible(spec);
    const Batch batch = BatchOf(spec, samples, spectra.dims(2), lengths);
    RequireSpectra(spectra, spec, batch, "the spectrum");
    const af::array added = AddSpectra(spectra.as(c32), batch, spec);
    return added(Rows(batch.pad, batch.samples), af::span) * OverEnvelope(batch, spec);
}

af::array InverseStftAdjoint(const af::array& gradient, const af::array& lengths, const AudioFeatureSpec& spec) {
    RequireInvertible(spec);
    const af::array clips = AsClips(gradient);
    const Batch batch = BatchOf(spec, clips.dims(0), clips.dims(1), lengths);
    const af::array over = OverEnvelope(batch, spec);
    af::array padded = af::select(over > 0.0f, clips * over, 0.0);
    if (batch.pad > 0) {
        const af::array zeros = af::constant(0.0f, batch.pad, batch.clips, f32);
        padded = af::join(0, zeros, padded, zeros);
    }
    return SpectraOf(padded, batch, spec) * BinWeights(spec, batch, 1.0 / spec.n_fft, 2.0 / spec.n_fft);
}

}  // namespace cyxwiz::audio
