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

int KernelWidth(const Ratio& r) {
    const double base = std::min(r.orig, r.next) * kRolloff;
    return static_cast<int>(std::ceil(kZeroCrossings * r.orig / base));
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
    const int width = KernelWidth(r);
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
    return (static_cast<int64_t>(r.next) * samples + r.orig - 1) / r.orig;
}

af::array Resample(const af::array& waveforms, int orig_rate, int new_rate) {
    if (orig_rate < 1 || new_rate < 1)
        Refuse("sample rates must be at least 1 Hz (" + std::to_string(orig_rate) + " to " + std::to_string(new_rate) + ")");
    if (waveforms.isempty()) Refuse("the waveform batch is empty");
    if (!waveforms.isfloating() || waveforms.iscomplex()) Refuse("waveforms must be real floating-point samples");
    if (waveforms.numdims() > 2) Refuse("waveforms must be (samples, clips): one clip per column");
    const af::array clips = waveforms.type() == f32 ? waveforms : waveforms.as(f32);
    if (orig_rate == new_rate) return clips;

    const Ratio r = Reduced(orig_rate, new_rate);
    const int width = KernelWidth(r);
    const int64_t taps = 2 * static_cast<int64_t>(width) + r.orig;
    if (static_cast<int64_t>(r.next) * taps > kMaxKernel)
        Refuse("resampling " + std::to_string(orig_rate) + " Hz to " + std::to_string(new_rate) +
               " Hz needs a filter of " + std::to_string(static_cast<int64_t>(r.next) * taps) +
               " values (the rates share only a small divisor); resample to a rate with a larger common divisor");
    const af::array kernel = Kernel(r);

    // Zero padding (width, width + orig), then every output phase of every
    // block of orig input samples in one product: frames (taps, blocks,
    // clips), kernel (new, taps).
    const dim_t samples = clips.dims(0);
    const dim_t count = clips.dims(1);
    const af::array padded = af::join(0, af::constant(0.0f, width, count, f32), clips,
                                      af::constant(0.0f, width + r.orig, count, f32));
    const af::array frames = af::unwrap(af::moddims(padded, padded.dims(0), 1, count), static_cast<dim_t>(taps), 1,
                                        r.orig, 1, 0, 0, true);
    const dim_t blocks = frames.dims(1);
    const af::array phases = DeviceMatMul(kernel, af::moddims(frames, static_cast<dim_t>(taps), blocks * count));
    const af::array out = af::moddims(phases, static_cast<dim_t>(r.next) * blocks, count);  // phase fastest
    const int64_t length = ResampledLength(samples, orig_rate, new_rate);
    return out(af::seq(0, static_cast<double>(length - 1)), af::span);
}

}  // namespace cyxwiz::audio
