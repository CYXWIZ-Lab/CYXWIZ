// Apply Mask (cyxwiz/audio_layers.h) and what it is made of (cyxwiz/audio_dsp.h:
// Stft, StftAdjoint, InverseStft and InverseStftAdjoint by own lengths,
// ValidateInverseStft) against PyTorch: fixtures/apply_mask_pytorch.json from
// computation_truth/reference/generate_apply_mask_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference is torch.stft and torch.istft on each clip alone, in float64, with
// autograd's gradients. The Engine gets the clips as one padded batch with NaN
// behind each, in the inputs and in the gradient, and must give every clip its own
// numbers and 0 behind them: six STFT settings, both kinds of mask, the output and
// the gradients of the mask and of the sound.
//
// Then what must hold whatever the oracle: a clip alone gives its reference too, a
// mask of ones gives the sound back, each gradient is the adjoint of its transform
// (also for a prime n_fft), clips long enough for several blocks, the lengths serve
// one forward, a sound that needs no gradient gets none. ValidateInverseStft
// against what InverseStft refuses, setting by setting. Then every refusal.
//
// Tolerance: ten times torch's own float32 rounding on the case (the fixture's
// float32_noise, 1e-7 to 6e-7), and at least 2e-6. The same steps in NumPy's float32
// stay within 1.1 times that rounding.

#include "sound_tensors.h"

#include <cyxwiz/audio_layers.h>

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;
using cyxwiz::ApplyMaskModule;
using cyxwiz::Tensor;
using MaskKind = cyxwiz::ApplyMaskModule::MaskKind;

namespace {

constexpr double kLeastTolerance = 2e-6;

// A case's clips as one batch.
struct Batch {
    std::vector<int> lengths;
    size_t clips = 0, samples = 0, frames = 0, bins = 0;
    std::vector<std::vector<float>> sound, mask, given;  // each clip's own values

    // The mask's columns `first` .. `first` + `count` - 1.
    std::vector<std::vector<float>> Columns(size_t count) const {
        std::vector<std::vector<float>> out;
        for (const auto& clip : mask) {
            std::vector<float> part;
            for (size_t at = 0; at < clip.size(); at += 2 * bins)
                part.insert(part.end(), clip.begin() + static_cast<std::ptrdiff_t>(at),
                            clip.begin() + static_cast<std::ptrdiff_t>(at + count));
            out.push_back(std::move(part));
        }
        return out;
    }
};

Batch BatchOf(const json& c) {
    Batch b;
    b.bins = c.at("bins");
    for (const json& clip : c.at("clips")) {
        b.lengths.push_back(clip.at("samples"));
        b.samples = std::max(b.samples, clip.at("samples").get<size_t>());
        b.frames = std::max(b.frames, clip.at("frames").get<size_t>());
        b.sound.push_back(Floats(clip.at("sound")));
        b.mask.push_back(Floats(clip.at("mask")));
        b.given.push_back(Floats(clip.at("given")));
    }
    b.clips = b.lengths.size();
    return b;
}

// A result of each clip; `size` zeros for a clip without a frame.
std::vector<std::vector<float>> Expected(const json& c, const std::string& key, size_t columns) {
    std::vector<std::vector<float>> out;
    for (const json& clip : c.at("clips")) {
        const size_t size = columns == 0 ? clip.at("samples").get<size_t>() : clip.at("frames").get<size_t>() * columns;
        out.push_back(clip.contains(key) ? Floats(clip.at(key)) : std::vector<float>(size, 0.0f));
        if (out.back().size() != size) throw std::runtime_error("the fixture's " + key + " has another size");
    }
    return out;
}

double Tolerance(const json& c, const std::string& key) {
    return std::max(kLeastTolerance, 10.0 * c.at("float32_noise").at(key).get<double>());
}

af::array OnDevice(const std::vector<float>& v, size_t d0, size_t d1, size_t d2 = 1) {
    return af::array(static_cast<dim_t>(d0), static_cast<dim_t>(d1), static_cast<dim_t>(d2), v.data());
}

// Rows of 2 x bins real values, real parts first, as complex (bins, frames, clips).
af::array Complex(const std::vector<float>& columns, size_t bins, size_t frames, size_t clips) {
    const af::array both = OnDevice(columns, 2 * bins, frames, clips);
    const double n = static_cast<double>(bins);
    return af::complex(both(af::seq(0.0, n - 1.0), af::span, af::span),
                       both(af::seq(n, 2.0 * n - 1.0), af::span, af::span));
}

std::vector<float> Parts(const af::array& z) { return Host(af::join(0, af::real(z), af::imag(z))); }

// ---- The four functions ----

void CheckTransforms(const json& c) {
    const std::string name = c.at("name");
    const audio::AudioFeatureSpec spec = SpecOf(c);
    const Batch b = BatchOf(c);
    const af::array lengths = Lengths(b.lengths);
    const af::array sound = OnDevice(Padded(b.sound, b.samples), b.samples, b.clips);
    const af::array spectra = Complex(Padded(b.mask, b.frames * 2 * b.bins), b.bins, b.frames, b.clips);
    const auto samples = static_cast<int64_t>(b.samples);

    // Stft: the one without lengths (test_oracle_audio_dsp's) on each clip alone.
    std::vector<std::vector<float>> alone;
    for (const auto& clip : b.sound) {
        const bool any = audio::FrameCount(spec, static_cast<int64_t>(clip.size())) > 0;
        alone.push_back({});
        if (!any) continue;
        const af::array z = audio::Stft(OnDevice(clip, clip.size(), 1), spec);
        alone.back() = Host(af::moddims(af::join(0, af::real(z), af::imag(z)), 2 * z.elements()));
    }
    CompareClips(name + ": Stft", Parts(audio::Stft(sound, lengths, spec)), alone, kLeastTolerance);
    CompareClips(name + ": StftAdjoint", Host(audio::StftAdjoint(spectra, lengths, spec, samples)),
                 Expected(c, "stft_adjoint", 0), Tolerance(c, "stft_adjoint"));
    CompareClips(name + ": InverseStft", Host(audio::InverseStft(spectra, lengths, spec, samples)),
                 Expected(c, "istft", 0), Tolerance(c, "istft"));
}

// <T(x), G> = <x, adjoint(G)>, both ways, for settings the fixture does not have.
void CheckAdjoints() {
    std::cout << "Each gradient is the adjoint of its transform\n";
    struct Setting {
        int n_fft, win_length, hop_length;
        bool center;
        audio::PadMode pad;
    };
    const std::vector<int> own = {900, 611, 777};
    const af::array lengths = Lengths(own);
    std::vector<std::vector<float>> x, g;
    for (size_t i = 0; i < own.size(); ++i) {
        x.push_back(Drawn(static_cast<size_t>(own[i]), static_cast<uint32_t>(i) + 1));
        g.push_back(Drawn(static_cast<size_t>(own[i]), static_cast<uint32_t>(i) + 11));
    }
    const std::vector<float> sound = Padded(x, 900, 0.0f), given = Padded(g, 900, 0.0f);
    for (const Setting& s : {Setting{257, 257, 64, true, audio::PadMode::Reflect},
                             Setting{262, 200, 50, true, audio::PadMode::Replicate},
                             Setting{256, 256, 128, true, audio::PadMode::Constant},
                             Setting{128, 128, 100, false, audio::PadMode::Reflect}}) {
        audio::AudioFeatureSpec spec;
        spec.n_fft = s.n_fft;
        spec.win_length = s.win_length;
        spec.hop_length = s.hop_length;
        spec.window = audio::WindowType::Hamming;
        spec.center = s.center;
        spec.pad_mode = s.pad;
        const std::string name = "n_fft " + std::to_string(s.n_fft) + ", hop " + std::to_string(s.hop_length);
        const size_t bins = static_cast<size_t>(spec.Bins());
        const auto frames = static_cast<size_t>(audio::FrameCount(spec, 900));
        const std::vector<float> columns = Drawn(2 * bins * frames * own.size(), 5);
        const af::array z = Complex(columns, bins, frames, own.size());
        const std::vector<float> spectrum = Parts(audio::Stft(OnDevice(sound, 900, own.size()), lengths, spec));
        const std::vector<float> back = Host(audio::StftAdjoint(z, lengths, spec, 900));
        const double forward = Dot(spectrum, columns);
        Within(name + ": Stft", std::fabs(forward - Dot(sound, back)) / std::sqrt(Dot(sound, sound) * Dot(back, back)),
               kLeastTolerance);
        const std::vector<float> made = Host(audio::InverseStft(z, lengths, spec, 900));
        const std::vector<float> of_spectrum =
            Parts(audio::InverseStftAdjoint(OnDevice(given, 900, own.size()), lengths, spec));
        Within(name + ": InverseStft",
               std::fabs(Dot(made, given) - Dot(columns, of_spectrum)) / std::sqrt(Dot(made, made) * Dot(given, given)),
               kLeastTolerance);
    }
}

// ValidateInverseStft must refuse the settings InverseStft refuses for some
// clip length, no more and no fewer, in the same words.
void CheckValidation() {
    int settings = 0, refused = 0;
    std::string wrong;
    for (const int n_fft : {8, 15})
        for (const int win_length : {n_fft, n_fft / 2 + 1})
            for (int hop = 1; hop <= win_length + 1; ++hop)
                for (const auto window :
                     {audio::WindowType::Hann, audio::WindowType::Hamming, audio::WindowType::Rectangular})
                    for (const bool center : {true, false}) {
                        audio::AudioFeatureSpec spec;
                        spec.n_fft = n_fft;
                        spec.win_length = win_length;
                        spec.hop_length = hop;
                        spec.window = window;
                        spec.center = center;
                        spec.pad_mode = audio::PadMode::Constant;
                        const std::string said = audio::ValidateInverseStft(spec);
                        // Every place a clip can end after its last frame, for
                        // clips of few frames and of many.
                        std::string why;
                        for (const int least : {center ? 1 : n_fft, 3 * n_fft})
                            for (int length = least; length < least + hop && why.empty(); ++length) {
                                const dim_t frames = audio::FrameCount(spec, length);
                                if (frames < 1) continue;
                                try {
                                    audio::InverseStft(af::constant(af::cfloat(0.0f, 0.0f), spec.Bins(), frames), spec,
                                                       length)
                                        .eval();
                                } catch (const std::invalid_argument& e) {
                                    why = e.what();
                                }
                            }
                        ++settings;
                        refused += why.empty() ? 0 : 1;
                        const bool same = said.empty() ? why.empty() : why == "audio DSP: " + said;
                        if (!same && wrong.empty())
                            wrong = "n_fft " + std::to_string(n_fft) + ", win_length " + std::to_string(win_length) +
                                    ", hop_length " + std::to_string(hop) + (center ? "" : ", no center") + ": '" +
                                    said + "' against '" + why + "'";
                    }
    std::cout << "ValidateInverseStft on " << settings << " settings, " << refused << " of them refused\n";
    Expect(wrong.empty(), "ValidateInverseStft and InverseStft disagree at " + wrong);
    Expect(refused > 20 && refused < settings - 20, "the settings should hold both kinds");
}

// ---- The layer ----

struct Passed {
    std::vector<float> out, of_mask, of_sound;
};

Passed Pass(ApplyMaskModule& layer, const Tensor& mask, const Tensor& sound, const Tensor& given) {
    Passed p;
    const Tensor out = layer.ForwardInputs({mask, sound});
    Expect(out.Shape() == sound.Shape(), "the output has the sound's shape");
    const std::vector<Tensor> gradients = layer.BackwardInputs(given);
    if (gradients.size() != 2) throw std::runtime_error("Apply Mask returns 2 gradients");
    Expect(gradients[0].Shape() == mask.Shape(), "the mask's gradient has the mask's shape");
    p.out = HostOf(out);
    p.of_mask = HostOf(gradients[0]);
    if (!gradients[1].Shape().empty()) p.of_sound = HostOf(gradients[1]);
    return p;
}

void CheckLayer(const json& c) {
    const audio::AudioFeatureSpec spec = SpecOf(c);
    const Batch b = BatchOf(c);
    const Shape shape = {b.clips, b.samples, 1};
    const Tensor sound = FloatTensor(shape, Padded(b.sound, b.samples));
    const Tensor given = FloatTensor(shape, Padded(b.given, b.samples));
    for (const MaskKind kind : {MaskKind::Complex, MaskKind::Magnitude}) {
        if (kind == MaskKind::Magnitude && !c.at("magnitude").get<bool>()) continue;
        const std::string key = kind == MaskKind::Complex ? "complex" : "magnitude";
        const std::string name = c.at("name").get<std::string>() + ", " + key;
        ApplyMaskModule layer(spec, kind);
        const size_t columns = layer.MaskColumns();
        Expect(columns == (kind == MaskKind::Complex ? 2 : 1) * b.bins, name + ": MaskColumns");
        const std::vector<std::vector<float>> masks = b.Columns(columns);
        layer.SetSequenceLengthsAt(ApplyMaskModule::kSoundLengthsSlot, LengthsOf(b.lengths, b.samples));
        const Passed p =
            Pass(layer, FloatTensor({b.clips, b.frames, columns}, Padded(masks, b.frames * columns)), sound, given);
        CompareClips(name + ": out", p.out, Expected(c, key + "_out", 0), Tolerance(c, key + "_out"));
        CompareClips(name + ": d mask", p.of_mask, Expected(c, key + "_mask_gradient", columns),
                     Tolerance(c, key + "_mask_gradient"));
        CompareClips(name + ": d sound", p.of_sound, Expected(c, key + "_sound_gradient", 0),
                     Tolerance(c, key + "_sound_gradient"));

        // The first clip that is shorter than the batch, alone, without lengths.
        const size_t samples = b.sound[1].size(), frames = masks[1].size() / columns;
        if (frames == 0) continue;
        ApplyMaskModule again(spec, kind);
        const Passed alone = Pass(again, FloatTensor({1, frames, columns}, masks[1]),
                                  FloatTensor({1, samples, 1}, b.sound[1]), FloatTensor({1, samples, 1}, b.given[1]));
        CompareClips(name + ": a clip alone", alone.out, {Expected(c, key + "_out", 0)[1]}, Tolerance(c, key + "_out"));
        CompareClips(name + ": its d mask", alone.of_mask, {Expected(c, key + "_mask_gradient", columns)[1]},
                     Tolerance(c, key + "_mask_gradient"));
    }
}

audio::AudioFeatureSpec Usual(int n_fft, int hop) {
    audio::AudioFeatureSpec spec;
    spec.n_fft = n_fft;
    spec.win_length = n_fft;
    spec.hop_length = hop;
    return spec;
}

// The layer is linear in the mask and in the sound, so both gradients times
// their inputs add up to the output times the gradient given.
void CheckLongClips() {
    std::cout << "Clips of several blocks\n";
    const audio::AudioFeatureSpec spec = Usual(512, 128);
    // 8594 frames of 512 samples: more than one block for one clip. The last clip
    // ends one frame into the second block, so frames after its own would count in
    // what its last samples are divided by.
    const std::vector<int> own = {1100000, 700000, 1048626};
    const size_t samples = 1100000, clips = own.size();
    const auto frames = static_cast<size_t>(audio::FrameCount(spec, static_cast<int64_t>(samples)));
    ApplyMaskModule layer(spec);
    const size_t columns = layer.MaskColumns();
    std::vector<std::vector<float>> x, g;
    for (size_t i = 0; i < clips; ++i) {
        x.push_back(Drawn(static_cast<size_t>(own[i]), static_cast<uint32_t>(i) + 1));
        g.push_back(Drawn(static_cast<size_t>(own[i]), static_cast<uint32_t>(i) + 21));
    }
    const Tensor sound = FloatTensor({clips, samples, 1}, Padded(x, samples, 0.0f));
    const Tensor given = FloatTensor({clips, samples, 1}, Padded(g, samples, 0.0f));
    layer.SetSequenceLengthsAt(0, LengthsOf(own, samples));
    CompareClips("a mask of ones gives the sound back",
                 HostOf(layer.ForwardInputs(
                     {FloatTensor({clips, frames, columns}, std::vector<float>(clips * frames * columns, 1.0f)), sound})),
                 x, kLeastTolerance);
    const std::vector<float> mask = Drawn(clips * frames * columns, 7);
    layer.SetSequenceLengthsAt(0, LengthsOf(own, samples));
    const Passed p = Pass(layer, FloatTensor({clips, frames, columns}, mask), sound, given);
    const std::vector<float> s = HostOf(sound), d = HostOf(given);
    const double whole = Dot(p.out, d), scale = std::sqrt(Dot(p.out, p.out) * Dot(d, d));
    Within("the mask's gradient", std::fabs(whole - Dot(mask, p.of_mask)) / scale, kLeastTolerance);
    Within("the sound's gradient", std::fabs(whole - Dot(s, p.of_sound)) / scale, kLeastTolerance);
}

void CheckRules() {
    std::cout << "What the layer promises\n";
    const audio::AudioFeatureSpec spec = Usual(64, 16);
    const size_t samples = 300, frames = 19, bins = 33;
    const Tensor sound = FloatTensor({2, samples, 1}, Drawn(2 * samples, 3));
    const Tensor mask = FloatTensor({2, frames, bins}, Drawn(2 * frames * bins, 4));
    const Tensor given = FloatTensor({2, samples, 1}, Drawn(2 * samples, 5));

    // Complex ones: real parts 1, imaginary parts 0.
    std::vector<float> ones(2 * frames * 2 * bins, 0.0f);
    for (size_t row = 0; row < 2 * frames; ++row)
        std::fill_n(ones.begin() + static_cast<std::ptrdiff_t>(row * 2 * bins), bins, 1.0f);
    ApplyMaskModule complex(spec, MaskKind::Complex);
    Within("a complex mask of ones gives the sound back",
           Worst(HostOf(complex.ForwardInputs({FloatTensor({2, frames, 2 * bins}, ones), sound})), HostOf(sound)),
           kLeastTolerance);

    // The lengths serve one forward: the next one reads every sample again.
    ApplyMaskModule layer(spec), fresh(spec);
    layer.SetSequenceLengthsAt(0, LengthsOf({300, 170}, samples));
    const std::vector<float> with = HostOf(layer.ForwardInputs({mask, sound}));
    const std::vector<float> without = HostOf(layer.ForwardInputs({mask, sound}));
    Expect(with != without, "the lengths change what a short clip gives");
    Expect(without == HostOf(fresh.ForwardInputs({mask, sound})), "the lengths must serve one forward only");

    // No gradient for the sound when none is wanted, and the mask's as before.
    const std::vector<Tensor> both = fresh.BackwardInputs(given);
    fresh.SetSoundGradient(false);
    Expect(!fresh.SoundGradient(), "SetSoundGradient");
    const std::vector<Tensor> one = fresh.BackwardInputs(given);
    Expect(one.size() == 2 && one[1].Shape().empty(), "no gradient of the sound when none is wanted");
    Expect(HostOf(one.at(0)) == HostOf(both.at(0)), "the mask's gradient does not depend on that");
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto with = [](auto change) {
        audio::AudioFeatureSpec spec = Usual(64, 16);
        change(spec);
        return spec;
    };
    // At construction, not at the first batch.
    Refused("a Hann window without center", "the windows add up to 0 at some samples", [&] {
        ApplyMaskModule layer(with([](auto& s) { s.center = false; }));
        return af::array();
    });
    Refused("a hop above the window", "hop_length (40) must not be larger than win_length (32)", [&] {
        ApplyMaskModule layer(with([](auto& s) { s.win_length = 32, s.hop_length = 40; }));
        return af::array();
    });
    Refused("a window above n_fft", "win_length", [&] {
        ApplyMaskModule layer(with([](auto& s) { s.win_length = 65; }));
        return af::array();
    });
    const auto run = [&](const Shape& mask, const Shape& sound, const std::vector<int>& lengths = {},
                         size_t longest = 0) {
        return [=]() -> af::array {
            ApplyMaskModule layer(Usual(64, 16));
            if (!lengths.empty()) layer.SetSequenceLengthsAt(0, LengthsOf(lengths, longest));
            const auto count = [](const Shape& s) {
                size_t n = 1;
                for (const size_t d : s) n *= d;
                return n;
            };
            layer.ForwardInputs({FloatTensor(mask, std::vector<float>(count(mask))),
                                 FloatTensor(sound, std::vector<float>(count(sound)))});
            return af::array();
        };
    };
    Refused("a sound without its last axis", "Sound must be float32 [batch, samples, 1]", run({2, 19, 33}, {2, 300}));
    Refused("a sound shorter than half the FFT", "too short for one frame", run({2, 3, 33}, {2, 32, 1}));
    Refused("a mask of two axes", "Mask must be float32 [batch, frames, 33]", run({19, 33}, {1, 300, 1}));
    Refused("a mask of another batch", "need the same batch", run({1, 19, 33}, {2, 300, 1}));
    Refused("a mask of too few frames", "Mask has 18 frames, and a Sound of 300 samples has 19",
            run({2, 18, 33}, {2, 300, 1}));
    Refused("a complex mask where a magnitude is set", "Mask has 66 columns, and n_fft 64 needs 33",
            run({2, 19, 66}, {2, 300, 1}));
    Refused("lengths of another batch", "sound lengths are for", run({2, 19, 33}, {2, 300, 1}, {300}, 300));
    const af::array z = af::constant(af::cfloat(1.0f, 0.0f), 33, 18, 2);
    Refused("InverseStft of too few frames", "bins and 19 frames",
            [&] { return audio::InverseStft(z, Lengths({300, 200}), Usual(64, 16), 300); });
    Refused("StftAdjoint of real values", "must hold complex values",
            [&] { return audio::StftAdjoint(af::real(z), Lengths({300, 200}), Usual(64, 16), 300); });
    Refused("InverseStftAdjoint with a hole", "the windows add up to 0", [&] {
        return audio::InverseStftAdjoint(af::constant(1.0f, 300, 2), Lengths({300, 200}),
                                         with([](auto& s) { s.center = false; }));
    });
}

}  // namespace

int main() {
    return Main("test_oracle_apply_mask", CYXWIZ_APPLY_MASK_FIXTURE, [](const json& fixture) {
        std::cout << "Against torch.stft, torch.istft and autograd\n";
        for (const json& c : fixture.at("cases")) {
            CheckTransforms(c);
            CheckLayer(c);
        }
        CheckAdjoints();
        CheckLongClips();
        CheckRules();
        CheckValidation();
        CheckRefusals();
    });
}
