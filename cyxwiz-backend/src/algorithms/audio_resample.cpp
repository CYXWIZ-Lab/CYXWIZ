// Band-limited resampling on the ArrayFire device (cyxwiz/audio_dsp.h):
// torchaudio.functional.resample with its defaults, sinc_interp_hann,
// lowpass_filter_width 6, rolloff 0.99.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_dsp.h"

#include "arrayfire_matmul.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>

namespace cyxwiz::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kZeroCrossings = 6;        // torchaudio's lowpass_filter_width
constexpr double kRolloff = 0.99;        // torchaudio's rolloff
constexpr int64_t kMaxKernel = 1 << 24;  // filter values (64 MB); rates with a small common divisor need more
// Framed input values one product reads (64 MB). Framing copies each input
// sample taps / orig times (15 times from 8 to 16 kHz), so a long clip, or a
// large batch, is resampled in blocks of frames: the memory it needs beside
// its input and output stays at one or two blocks' frames whatever its length.
constexpr int64_t kMaxFramedValues = 1 << 24;

void Refuse(const std::string& why) { throw std::invalid_argument("audio DSP: " + why); }

// The two rates divided by their greatest common divisor.
struct Ratio {
    int orig = 1;
    int next = 1;
};

Ratio Reduced(int orig_rate, int new_rate) {
    const int g = std::gcd(orig_rate, new_rate);
    return {orig_rate / g, new_rate / g};
}

// A rate pair can be invalid even before the filter size is checked.
// Keep the width wide until ValidateResample has bounded the product.
int64_t KernelWidth(const Ratio& r) {
    const double base = std::min(r.orig, r.next) * kRolloff;
    return static_cast<int64_t>(std::ceil(static_cast<double>(kZeroCrossings) * r.orig / base));
}

int64_t CheckedLength(int64_t blocks, int stride, int64_t tail) {
    if (blocks > (std::numeric_limits<int64_t>::max() - tail) / stride)
        Refuse("resampling exceeds the sample index range");
    return blocks * stride + tail;
}

// torchaudio's _get_sinc_resample_kernel in float32: (new, 2 width + orig),
// row j the filter of output phase j. Made once per ratio and device; never
// destroyed (ArrayFire may be gone before a static destructor at exit).
af::array Kernel(const Ratio& r) {
    static std::mutex* const mutex = new std::mutex;
    static auto* const kernels = new std::map<std::string, af::array>;
    const std::string key = std::to_string(r.orig) + "/" + std::to_string(r.next) + " backend " +
                            std::to_string(static_cast<int>(af::getActiveBackend())) + " device " +
                            std::to_string(af::getDevice());
    {
        const std::lock_guard<std::mutex> lock(*mutex);
        const auto found = kernels->find(key);
        if (found != kernels->end()) return found->second;
    }
    const int width = static_cast<int>(KernelWidth(r));
    const int taps = 2 * width + r.orig;
    const float base = static_cast<float>(std::min(r.orig, r.next) * kRolloff);
    const float scale = static_cast<float>(std::min(r.orig, r.next) * kRolloff / r.orig);
    // idx = arange(-width, width + orig) / orig; t = arange(0, -new, -1)[:, None] / new + idx
    const af::array idx = (af::range(af::dim4(taps), 0, f32) - static_cast<float>(width)) / static_cast<float>(r.orig);
    const af::array phase = -af::range(af::dim4(r.next), 0, f32) / static_cast<float>(r.next);
    af::array t = af::tile(phase, 1, static_cast<unsigned>(taps)) +
                  af::tile(af::transpose(idx), static_cast<unsigned>(r.next), 1);
    t = af::clamp(t * base, -static_cast<double>(kZeroCrossings), static_cast<double>(kZeroCrossings));
    const af::array cosine = af::cos(t * static_cast<float>(kPi) / static_cast<float>(kZeroCrossings) / 2.0f);
    const af::array window = cosine * cosine;
    t = t * static_cast<float>(kPi);
    const af::array sinc = af::select(t == 0.0f, af::constant(1.0f, t.dims(), f32), af::sin(t) / t);
    af::array kernel = sinc * (window * scale);
    kernel.eval();
    const std::lock_guard<std::mutex> lock(*mutex);
    if (kernels->size() >= 64) kernels->clear();
    return kernels->emplace(key, kernel).first->second;
}

}  // namespace

int64_t ResampledLength(int64_t samples, int orig_rate, int new_rate) {
    if (samples < 0 || orig_rate < 1 || new_rate < 1) return 0;
    if (orig_rate == new_rate) return samples;
    const Ratio r = Reduced(orig_rate, new_rate);
    const int64_t tail = (samples % r.orig * r.next + r.orig - 1) / r.orig;
    return CheckedLength(samples / r.orig, r.next, tail);
}

int64_t ResampleInputLength(int64_t out_samples, int orig_rate, int new_rate) {
    if (out_samples < 1 || orig_rate < 1 || new_rate < 1) return 0;
    if (orig_rate == new_rate) return out_samples;
    const Ratio r = Reduced(orig_rate, new_rate);
    // Output block b (new samples) reads the inputs b orig - width .. (b + 1) orig + width - 1.
    const int64_t blocks = out_samples / r.next + (out_samples % r.next != 0);
    return CheckedLength(blocks, r.orig, KernelWidth(r));
}

ResampleWindow ResampleWindowOf(int64_t first, int orig_rate, int new_rate) {
    first = std::max<int64_t>(first, 0);
    if (first == 0 || orig_rate < 1 || new_rate < 1 || orig_rate == new_rate) return {first, 0};
    const Ratio r = Reduced(orig_rate, new_rate);
    // Output block b (new samples) reads the inputs b orig - width .. (b + 1)
    // orig + width - 1: start `reach` blocks before first's, so its block
    // reads no input before the start (or at the recording's own start).
    const int64_t block = first / r.next;
    const int64_t reach = (static_cast<int64_t>(KernelWidth(r)) + r.orig - 1) / r.orig;
    const int64_t from = std::max<int64_t>(0, block - reach);
    return {CheckedLength(from, r.orig, 0), first - from * r.next};
}

std::string ValidateResample(int orig_rate, int new_rate) {
    if (orig_rate < 1 || new_rate < 1)
        return "sample rates must be at least 1 Hz (" + std::to_string(orig_rate) + " to " + std::to_string(new_rate) + ")";
    if (orig_rate == new_rate) return {};
    const Ratio r = Reduced(orig_rate, new_rate);
    const int64_t values = static_cast<int64_t>(r.next) * (2 * static_cast<int64_t>(KernelWidth(r)) + r.orig);
    if (values > kMaxKernel)
        return "resampling " + std::to_string(orig_rate) + " Hz to " + std::to_string(new_rate) +
               " Hz needs a filter of " + std::to_string(values) +
               " values (the rates share only a small divisor); resample to a rate with a larger common divisor";
    return {};
}

af::array Resample(const af::array& waveforms, int orig_rate, int new_rate) {
    if (const std::string why = ValidateResample(orig_rate, new_rate); !why.empty()) Refuse(why);
    if (waveforms.isempty()) Refuse("the waveform batch is empty");
    if (!waveforms.isfloating() || waveforms.iscomplex()) Refuse("waveforms must be real floating-point samples");
    if (waveforms.numdims() > 2) Refuse("waveforms must be (samples, clips): one clip per column");
    const af::array clips = waveforms.type() == f32 ? waveforms : waveforms.as(f32);
    if (orig_rate == new_rate) return clips;

    const Ratio r = Reduced(orig_rate, new_rate);
    const int64_t width = KernelWidth(r);
    const int64_t taps = 2 * width + r.orig;
    const af::array kernel = Kernel(r);
    const int64_t samples = clips.dims(0);
    const int64_t count = clips.dims(1);
    const int64_t length = ResampledLength(samples, orig_rate, new_rate);
    const int64_t blocks = (samples + r.orig - 1) / r.orig;  // of orig inputs, next outputs each

    // The output blocks [first, last): every phase of every block in one
    // product, frames (taps, blocks, clips) by kernel (next, taps). Their
    // inputs overlap the neighbouring blocks' by the filter's width, with
    // zeros beyond the clip's ends, so the split changes no value.
    const auto resample_blocks = [&](int64_t first, int64_t last) {
        const int64_t from = first * r.orig - width, to = last * r.orig + width;
        const int64_t left = std::max<int64_t>(0, -from), right = std::max<int64_t>(0, to - samples);
        af::array input = clips;
        if (from > 0 || to < samples)
            input = clips(af::seq(static_cast<double>(std::max<int64_t>(0, from)),
                                  static_cast<double>(std::min(samples, to) - 1)), af::span).copy();
        if (left || right)
            input = af::pad(input, af::dim4(left, 0, 0, 0), af::dim4(right, 0, 0, 0), AF_PAD_ZERO);
        const af::array frames = af::unwrap(af::moddims(input, to - from, 1, count), taps, 1, r.orig, 1, 0, 0, true);
        const af::array phases = DeviceMatMul(kernel, af::moddims(frames, taps, (last - first) * count));
        const int64_t made = std::min(length, last * r.next) - first * r.next;
        const af::array out = af::moddims(phases, r.next * (last - first), count);  // phase fastest
        return made == out.dims(0) ? out : af::array(out(af::seq(0, static_cast<double>(made - 1)), af::span));
    };

    const int64_t step = std::max<int64_t>(1, kMaxFramedValues / (taps * count));
    if (step >= blocks) return resample_blocks(0, blocks);
    af::array out(length, count, f32);
    for (int64_t first = 0; first < blocks; first += step) {
        const int64_t last = std::min(blocks, first + step);
        out(af::seq(static_cast<double>(first * r.next), static_cast<double>(std::min(length, last * r.next) - 1)),
            af::span) = resample_blocks(first, last);
        out.eval();  // this block's frames are freed before the next one's
    }
    return out;
}

}  // namespace cyxwiz::audio
