// Recorded noise and rooms for training clips (cyxwiz/audio_dsp.h): the
// convolution with an impulse response, room echo that keeps the direct sound,
// made room responses, and pieces of noise recordings.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_indexed.h"
#include "audio_dsp_internal.h"
#include "device_fft.h"

#include <arrayfire.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace cyxwiz::audio {

using detail::AsClips;
using detail::kBlockValues;
using detail::KeepOwn;
using detail::PerClip;
using detail::Refuse;

namespace {

constexpr dim_t kMaxTaps = dim_t{1} << 20;             // 22 s at 48 kHz: longer than any room rings
constexpr dim_t kShortestTransform = 256;              // below this a transform costs more than it saves
constexpr dim_t kMaxRecordedSamples = dim_t{1} << 30;  // two positions add up inside s32

dim_t PowerOfTwoAtLeast(dim_t n) { return static_cast<dim_t>(std::bit_ceil(static_cast<uint64_t>(n))); }

af::seq Rows(dim_t first, dim_t count) {
    return af::seq(static_cast<double>(first), static_cast<double>(first + count - 1));
}

// float32 (taps, 1 or clips).
af::array AsKernels(const af::array& kernels, dim_t clips, const std::string& what) {
    if (kernels.isempty()) Refuse("the " + what + " are empty");
    if (!kernels.isfloating() || kernels.iscomplex()) Refuse("the " + what + " must be real floating-point samples");
    if (kernels.numdims() > 2 || (kernels.dims(1) != 1 && kernels.dims(1) != clips))
        Refuse("the " + what + " must be (taps, 1), one for all clips, or (taps, " + std::to_string(clips) +
               "), one per clip");
    if (kernels.dims(0) > kMaxTaps)
        Refuse("the " + what + " hold " + std::to_string(kernels.dims(0)) + " taps; at most " +
               std::to_string(kMaxTaps) + " are taken");
    return kernels.type() == f32 ? kernels : kernels.as(f32);
}

// The first `wanted` samples (at most samples + taps - 1) of each clip
// convolved with its kernel. Overlap-save: pieces of `size` samples that
// overlap by taps - 1, each piece's first taps - 1 results thrown away, so the
// transform's size follows the kernel, not the clip. Each clip is transformed
// on its own (DeviceRfft), in groups of clips of at most kBlockValues.
af::array FirstOfConvolution(const af::array& clips, const af::array& kernels, dim_t wanted) {
    const dim_t samples = clips.dims(0), count = clips.dims(1), taps = kernels.dims(0);
    const bool one_kernel = kernels.dims(1) == 1;
    const dim_t size = std::min(std::max(kShortestTransform, PowerOfTwoAtLeast(4 * taps)),
                                std::max<dim_t>(2, PowerOfTwoAtLeast(wanted + taps - 1)));
    const dim_t step = size - (taps - 1), bins = size / 2 + 1;
    const dim_t pieces = (wanted + step - 1) / step;
    const dim_t total = (pieces - 1) * step + size;  // taps - 1 zeros, then pieces * step samples
    const dim_t read = std::min(samples, pieces * step);
    const dim_t at_once = std::max<dim_t>(1, kBlockValues / size);
    af::array out;
    for (dim_t first = 0; first < count; first += at_once) {
        const dim_t n = std::min(at_once, count - first);
        af::array padded = af::constant(0.0f, total, n, f32);
        padded(Rows(taps - 1, read), af::span) = clips(Rows(0, read), Rows(first, n));
        const af::array own_kernels = one_kernel ? kernels : af::array(kernels(af::span, Rows(first, n)));
        af::array table = af::constant(0.0f, size, own_kernels.dims(1), f32);
        table(Rows(0, taps), af::span) = own_kernels;
        const af::array response = af::moddims(DeviceRfft(table), bins, 1, own_kernels.dims(1));
        response.eval();
        const af::array convolved =
            detail::InFrameBlocks(padded, pieces, size, step, [&](const af::array& framed) -> af::array {
                const af::array spectra = DeviceRfft(framed);
                const af::array product =
                    spectra * af::tile(response, 1, static_cast<unsigned>(framed.dims(1)),
                                       static_cast<unsigned>(one_kernel ? framed.dims(2) : 1));
                return DeviceIrfft(product, size)(Rows(taps - 1, step), af::span, af::span);
            });
        const af::array part = af::moddims(convolved, step * pieces, n)(Rows(0, wanted), af::span);
        if (n == count) return part;
        part.eval();
        if (out.isempty()) out = af::array(wanted, count, f32);
        out(af::span, Rows(first, n)) = part;
    }
    return out;
}

}  // namespace

af::array Convolve(const af::array& waveforms, const af::array& kernels) {
    const af::array clips = AsClips(waveforms);
    const af::array taps = AsKernels(kernels, clips.dims(1), "kernels");
    return FirstOfConvolution(clips, taps, clips.dims(0) + taps.dims(0) - 1);
}

af::array AddRoomEcho(const af::array& waveforms, const af::array& responses, const af::array& lengths) {
    const af::array clips = AsClips(waveforms);
    const dim_t samples = clips.dims(0), count = clips.dims(1);
    const af::array rooms = AsKernels(responses, count, "room responses");
    const af::array own = PerClip(lengths, count, "lengths", s32);
    const dim_t taps = rooms.dims(0), kinds = rooms.dims(1);
    if (taps == 1) return clips;  // a direct sound and nothing after it
    detail::RequireIndexable(rooms.elements(), "a batch of room responses");

    // The direct sound: the largest value by size, the first of equal ones.
    af::array loudest, where;
    MaxWithIndex(loudest, where, af::abs(rooms), 0);  // (1, kinds)
    const af::array flat = af::flat(rooms);
    const af::array start = where.as(s32) + af::range(af::dim4(1, kinds), 1, s32) * static_cast<int>(taps);
    const af::array direct = af::moddims(af::lookup(flat, af::flat(start)), 1, kinds);

    // The rest of the response over the direct sound: value i is
    // h[where + i] / h[where], 0 for i = 0 (the direct sound is the clip itself),
    // past the response's end, and for a response of zeros.
    const af::dim4 shape(taps, kinds);
    const auto across = [taps](const af::array& row) { return af::tile(row, static_cast<unsigned>(taps)); };
    const af::array i = af::range(shape, 0, s32);
    const af::array inside = i > 0 && i + across(where.as(s32)) < static_cast<int>(taps) && across(loudest > 0.0f);
    const af::array from = af::select(inside, i + across(start), af::constant(0, shape, s32));
    const af::array rest =
        af::select(inside, af::moddims(af::lookup(flat, af::flat(from)), shape) / across(direct), 0.0);
    rest.eval();

    return clips + KeepOwn(FirstOfConvolution(KeepOwn(clips, own), rest, samples), own);
}

af::array MakeRoomResponses(int64_t taps, int sample_rate, const std::vector<MadeRoom>& rooms) {
    if (taps < 1 || taps > kMaxTaps)
        Refuse("a room response must have 1 .. " + std::to_string(kMaxTaps) + " taps, not " + std::to_string(taps));
    if (sample_rate < 1) Refuse("sample_rate must be at least 1 Hz (" + std::to_string(sample_rate) + ")");
    if (rooms.empty()) Refuse("no room was given");
    const auto count = static_cast<dim_t>(rooms.size());
    std::vector<float> decay(rooms.size()), energy(rooms.size());
    std::vector<unsigned long long> keys(rooms.size());
    for (size_t r = 0; r < rooms.size(); ++r) {
        const MadeRoom& room = rooms[r];
        const std::string name = "room " + std::to_string(r) + ": ";
        if (!(std::isfinite(room.rt60_seconds) && room.rt60_seconds > 0.0f))
            Refuse(name + "rt60_seconds must be above 0 (" + std::to_string(room.rt60_seconds) + ")");
        if (!(room.direct_to_echo_db >= kMinDirectToEchoDb))
            Refuse(name + "direct_to_echo_db must be " + std::to_string(static_cast<int>(kMinDirectToEchoDb)) +
                   " decibels or more, or infinity for no echo");
        // 60 dB down after rt60 seconds: 10^(-3 t / rt60).
        decay[r] = static_cast<float>(-3.0 / (static_cast<double>(sample_rate) * room.rt60_seconds));
        energy[r] = static_cast<float>(std::pow(10.0, -room.direct_to_echo_db / 10.0));  // 0 for infinity
        keys[r] = room.key;
    }
    const auto across = [&](const std::vector<float>& values) {
        return af::tile(af::array(1, count, values.data()), static_cast<unsigned>(taps));
    };
    const af::dim4 shape(static_cast<dim_t>(taps), count);
    const af::array noise = CounterNormal(taps, af::array(count, keys.data()));
    const af::array at = af::range(shape, 0, f32);  // exact: below 2^24
    const af::array tail = af::select(at > 0.0f, noise * af::pow(10.0f, at * across(decay)), 0.0);
    const af::array power = af::tile(af::sum(tail * tail, 0), static_cast<unsigned>(taps));
    const af::array echo = af::select(power > 0.0f, tail * af::sqrt(across(energy) / power), 0.0);
    af::array responses = af::select(at > 0.0f, echo, 1.0);
    responses.eval();
    return responses;
}

af::array RecordingPieces(const af::array& recordings, const std::vector<RecordingPiece>& pieces, int64_t samples) {
    if (recordings.isempty()) Refuse("there are no recordings to take pieces from");
    if (!recordings.isfloating() || recordings.iscomplex()) Refuse("recordings must be real floating-point samples");
    if (recordings.numdims() > 1) Refuse("the recordings must be one vector, one recording after another");
    const int64_t held = recordings.elements();
    if (held > kMaxRecordedSamples)
        Refuse("the recordings hold " + std::to_string(held) + " samples; at most " +
               std::to_string(kMaxRecordedSamples) + " are taken");
    if (pieces.empty()) Refuse("no piece of a recording was asked for");
    if (samples < 1 || samples > kMaxRecordedSamples)
        Refuse("a piece must have 1 .. " + std::to_string(kMaxRecordedSamples) + " samples, not " +
               std::to_string(samples));
    const auto count = static_cast<dim_t>(pieces.size());
    std::vector<int> firsts(pieces.size()), lengths(pieces.size()), starts(pieces.size());
    for (size_t p = 0; p < pieces.size(); ++p) {
        const RecordingPiece& piece = pieces[p];
        const std::string name = "piece " + std::to_string(p) + ": ";
        if (piece.first < 0 || piece.length < 1 || piece.length > held || piece.first > held - piece.length)
            Refuse(name + "the recording of " + std::to_string(piece.length) + " samples from " +
                   std::to_string(piece.first) + " does not lie in the " + std::to_string(held) + " samples given");
        if (piece.start < 0 || piece.start >= piece.length)
            Refuse(name + "it must start inside its recording, 0 .. " + std::to_string(piece.length - 1) + ", not at " +
                   std::to_string(piece.start));
        firsts[p] = static_cast<int>(piece.first);
        lengths[p] = static_cast<int>(piece.length);
        starts[p] = static_cast<int>(piece.start);
    }
    const af::array flat = recordings.type() == f32 ? recordings : recordings.as(f32);
    const af::array first_row(1, count, firsts.data());
    const af::array length_row(1, count, lengths.data());
    const af::array start_row(1, count, starts.data());
    const auto wanted = static_cast<dim_t>(samples);
    const dim_t run = detail::RunSamples(wanted, count);
    af::array out;
    for (dim_t first = 0; first < wanted; first += run) {
        const dim_t n = std::min(run, wanted - first);
        const af::dim4 shape(n, count);
        const auto across = [n](const af::array& row) { return af::tile(row, static_cast<unsigned>(n)); };
        const af::array length = across(length_row);
        // Round the recording's end: each remainder is below its length, so
        // the sum of two stays inside s32.
        const af::array at = ((af::range(shape, 0, s32) + static_cast<int>(first)) % length + across(start_row)) % length;
        const af::array block = af::moddims(af::lookup(flat, af::flat(across(first_row) + at)), shape);
        block.eval();
        if (run >= wanted) return block;
        if (out.isempty()) out = af::array(wanted, count, f32);
        out(Rows(first, n), af::span) = block;
    }
    return out;
}

}  // namespace cyxwiz::audio
