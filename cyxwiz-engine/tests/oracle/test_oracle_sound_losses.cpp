// The losses that compare sounds (cyxwiz/losses/audio.h: SISDRLoss,
// MultiResolutionStftLoss, DefaultStftResolutions), alone and behind Apply Mask,
// against PyTorch: fixtures/sound_losses_pytorch.json from
// computation_truth/reference/generate_sound_loss_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference is each loss's formula in torch, on each clip alone, in float64,
// with autograd's gradient. The Engine gets the clips as one padded batch with NaN
// behind each; every clip's loss, their mean and sum, and the gradient must be the
// reference's, 0 behind a clip. A silent target, a silent prediction and a
// prediction equal to the target; the three default resolutions at 8000 Hz; the
// gradient of a mask through Apply Mask into the mean of each loss.
//
// Then what must hold whatever the oracle: a prediction at another level has the
// same SI-SDR, a clip in a batch of several groups gives what it gives in the first,
// the lengths stay until others are set. Then every refusal.
//
// Tolerances: ten times torch's own float32 rounding on the case (the fixture's
// loss_noise and gradient_noise), and at least 2e-5 or 5e-6 of the loss, whichever
// is more, and 1e-5 of a gradient. The same steps in NumPy's float32 are off by at
// most 1e-5 or 2.1e-6 of the loss, and 2.5e-6 of a gradient where that floor counts.

#include "sound_tensors.h"

#include <cyxwiz/audio_layers.h>
#include <cyxwiz/losses/audio.h>

using namespace cyxwiz::test::audio_oracle;
using cyxwiz::MultiResolutionStftLoss;
using cyxwiz::MultiResolutionStftOptions;
using cyxwiz::Reduction;
using cyxwiz::SISDRLoss;
using cyxwiz::StftResolution;
using cyxwiz::Tensor;

namespace {

double LossTolerance(double noise, double expected) {
    return std::max({10.0 * noise, 2e-5, 5e-6 * std::fabs(expected)});
}

double GradientTolerance(const json& r) { return std::max(1e-5, 10.0 * r.at("gradient_noise").get<double>()); }

std::vector<StftResolution> Resolutions(const json& list) {
    std::vector<StftResolution> out;
    for (const json& r : list) out.push_back({r.at(0), r.at(1), r.at(2)});
    return out;
}

// The clips of a case, and as one batch.
struct Sounds {
    std::vector<int> lengths;
    size_t samples = 0;
    std::vector<size_t> sizes;
    std::vector<std::vector<float>> prediction, target;

    explicit Sounds(const json& c) : lengths(c.at("lengths").get<std::vector<int>>()) {
        for (const int n : lengths) {
            sizes.push_back(static_cast<size_t>(n));
            samples = std::max(samples, sizes.back());
        }
        prediction = Cut(Floats(c.at("prediction")), sizes);
        target = Cut(Floats(c.at("target")), sizes);
    }
    size_t Clips() const { return sizes.size(); }
    Tensor Prediction() const { return FloatTensor({Clips(), samples, 1}, Padded(prediction, samples)); }
    Tensor Target() const { return FloatTensor({Clips(), samples}, Padded(target, samples)); }
};

void CheckLosses(const std::string& name, const std::vector<float>& actual, const std::vector<double>& expected,
                 double noise) {
    if (actual.size() != expected.size()) return Expect(false, name + ": another number of losses");
    double worst = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double error = std::fabs(actual[i] - expected[i]) / LossTolerance(noise, expected[i]);
        worst = std::isfinite(error) ? std::max(worst, error) : std::numeric_limits<double>::infinity();
    }
    Within(name + ": loss, in tolerances", worst, 1.0);
}

// A loss on the batch: each clip's, their mean and their sum, with the
// gradients. `L` is SISDRLoss or MultiResolutionStftLoss.
template <typename L>
void CheckLoss(const std::string& name, L loss, const Sounds& s, const json& r) {
    const std::vector<double> each = r.at("loss").get<std::vector<double>>();
    const std::vector<std::vector<float>> gradient = Cut(Floats(r.at("gradient")), s.sizes);
    const double noise = r.at("loss_noise");
    const Tensor prediction = s.Prediction(), target = s.Target();
    double sum = 0.0;
    for (const double v : each) sum += v;
    const double clips = static_cast<double>(s.Clips());
    loss.SetSequenceLengths(LengthsOf(s.lengths, s.samples));

    loss.SetReduction(Reduction::None);
    const Tensor of_clips = loss.Forward(prediction, target);
    Expect(of_clips.Shape() == Shape{s.Clips()}, name + ": without reduction one loss per clip");
    CheckLosses(name, HostOf(of_clips), each, noise);
    const Tensor back = loss.Backward(prediction, target);
    Expect(back.Shape() == prediction.Shape(), name + ": the gradient has the prediction's shape");
    CompareClips(name + ": gradient", HostOf(back), gradient, GradientTolerance(r));

    loss.SetReduction(Reduction::Sum);
    const Tensor total = loss.Forward(prediction, target);
    Expect(total.Shape() == Shape{1}, name + ": the sum is one value");
    CheckLosses(name + ", sum", HostOf(total), {sum}, noise * clips);

    loss.SetReduction(Reduction::Mean);
    CheckLosses(name + ", mean", HostOf(loss.Forward(prediction, target)), {sum / clips}, noise);
    Expect(loss.GetLastMeanReductionDenominator() == nullptr, name + ": a mean over the clips, not over samples");
    std::vector<std::vector<float>> shared = gradient;
    for (auto& clip : shared)
        for (float& v : clip) v = static_cast<float>(v / clips);
    CompareClips(name + ", mean: gradient", HostOf(loss.Backward(prediction, target)), shared, GradientTolerance(r));

    // The second clip alone, without lengths and with the target's last axis.
    loss.SetSequenceLengths(nullptr);
    const Tensor one = FloatTensor({1, s.sizes[1]}, s.prediction[1]), its = FloatTensor({1, s.sizes[1], 1}, s.target[1]);
    CheckLosses(name + ", a clip alone", HostOf(loss.Forward(one, its)), {each[1]}, noise);
    CompareClips(name + ", a clip alone: gradient", HostOf(loss.Backward(one, its)), {gradient[1]},
                 GradientTolerance(r));
}

void CheckClips(const json& c) {
    std::cout << "A padded batch, each clip its own\n";
    const Sounds s(c);
    const std::vector<StftResolution> resolutions = Resolutions(c.at("resolutions"));
    CheckLoss("SI-SDR", SISDRLoss(), s, c.at("si_sdr"));
    CheckLoss("SI-SDR, zero mean", SISDRLoss(true), s, c.at("si_sdr_zero_mean"));
    CheckLoss("STFT", MultiResolutionStftLoss(resolutions), s, c.at("stft"));
    CheckLoss("STFT, convergence alone", MultiResolutionStftLoss(resolutions, {1.0f, 0.0f}), s,
              c.at("stft_convergence"));
    CheckLoss("STFT, half the magnitude", MultiResolutionStftLoss(resolutions, {0.0f, 0.5f}), s,
              c.at("stft_magnitude"));

    // The prediction's level: a quiet copy and a loud one of the same sound.
    const Tensor target = FloatTensor({2, s.sizes[0]}, Padded({s.target[0], s.target[0]}, s.sizes[0]));
    std::vector<std::vector<float>> levels = {s.prediction[0], s.prediction[0]};
    for (float& v : levels[0]) v *= 0.25f;
    for (float& v : levels[1]) v *= 8.0f;
    const double usual = c.at("si_sdr").at("loss").at(0);
    CheckLosses("SI-SDR at a quarter and at eight times the level",
                HostOf(SISDRLoss(false, 1e-8f, Reduction::None)
                           .Forward(FloatTensor({2, s.sizes[0]}, Padded(levels, s.sizes[0])), target)),
                {usual, usual}, c.at("si_sdr").at("loss_noise"));
}

void CheckEdges(const json& c) {
    std::cout << "A silent target, a silent prediction, a prediction equal to the target, a target near the floor\n";
    const Sounds s(c);
    const std::vector<StftResolution> resolutions = Resolutions(c.at("resolutions"));
    CheckLoss("SI-SDR, edges", SISDRLoss(), s, c.at("si_sdr"));
    CheckLoss("STFT, edges", MultiResolutionStftLoss(resolutions), s, c.at("stft"));
    // Both silent: nothing to learn, and no NaN.
    const Tensor silence = FloatTensor({1, 200}, std::vector<float>(200, 0.0f));
    SISDRLoss si_sdr;
    MultiResolutionStftLoss stft(resolutions);
    for (cyxwiz::Loss* loss : {static_cast<cyxwiz::Loss*>(&si_sdr), static_cast<cyxwiz::Loss*>(&stft)}) {
        Expect(HostOf(loss->Forward(silence, silence)) == std::vector<float>{0.0f},
               loss->GetName() + " of silence is 0");
        Expect(HostOf(loss->Backward(silence, silence)) == std::vector<float>(200, 0.0f),
               loss->GetName() + ": silence gets no gradient");
    }
}

bool Same(const std::vector<StftResolution>& a, const std::vector<StftResolution>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const StftResolution& x, const StftResolution& y) {
        return x.n_fft == y.n_fft && x.win_length == y.win_length && x.hop_length == y.hop_length;
    });
}

void CheckDefaults(const json& c) {
    std::cout << "The default resolutions\n";
    const std::vector<StftResolution> at_8000 = cyxwiz::DefaultStftResolutions(c.at("sample_rate"));
    Expect(Same(at_8000, Resolutions(c.at("resolutions"))), "the default resolutions at 8000 Hz");
    Expect(Same(cyxwiz::DefaultStftResolutions(16000), {{512, 400, 80}, {1024, 800, 160}, {256, 160, 32}}),
           "the default resolutions at 16000 Hz");
    Expect(Same(cyxwiz::DefaultStftResolutions(22050), {{1024, 551, 110}, {2048, 1103, 221}, {256, 221, 44}}),
           "the default resolutions at 22050 Hz, rounded to whole samples");
    const Sounds s(c);
    for (size_t i = 0; i < at_8000.size(); ++i)
        CheckLoss("STFT, n_fft " + std::to_string(at_8000[i].n_fft), MultiResolutionStftLoss(std::vector<StftResolution>{at_8000[i]}), s,
                  c.at("stft").at(i));
}

// mask -> Apply Mask -> each loss's mean over the clips: the mask's gradient.
void CheckChain(const json& c) {
    std::cout << "A mask through Apply Mask into each loss\n";
    const Sounds s(c);
    const cyxwiz::audio::AudioFeatureSpec spec = SpecOf(c);
    const size_t bins = c.at("bins");
    std::vector<size_t> sizes;
    size_t frames = 0;
    for (const size_t n : s.sizes) {
        const auto own = static_cast<size_t>(cyxwiz::audio::FrameCount(spec, static_cast<int64_t>(n)));
        sizes.push_back(own * 2 * bins);
        frames = std::max(frames, own);
    }
    const std::vector<std::vector<float>> masks = Cut(Floats(c.at("mask")), sizes);
    const auto lengths = LengthsOf(s.lengths, s.samples);
    SISDRLoss si_sdr;
    MultiResolutionStftLoss stft(Resolutions(c.at("resolutions")));
    si_sdr.SetSequenceLengths(lengths);
    stft.SetSequenceLengths(lengths);
    for (const auto kind : {cyxwiz::ApplyMaskModule::MaskKind::Magnitude, cyxwiz::ApplyMaskModule::MaskKind::Complex}) {
        const bool complex = kind == cyxwiz::ApplyMaskModule::MaskKind::Complex;
        cyxwiz::ApplyMaskModule layer(spec, kind);
        const size_t columns = layer.MaskColumns();
        std::vector<std::vector<float>> used;
        std::vector<size_t> used_sizes;
        for (const auto& clip : masks) {
            std::vector<float> part;
            for (size_t at = 0; at < clip.size(); at += 2 * bins)
                part.insert(part.end(), clip.begin() + static_cast<std::ptrdiff_t>(at),
                            clip.begin() + static_cast<std::ptrdiff_t>(at + columns));
            used_sizes.push_back(part.size());
            used.push_back(std::move(part));
        }
        layer.SetSequenceLengthsAt(0, lengths);
        const Tensor out = layer.ForwardInputs(
            {FloatTensor({s.Clips(), frames, columns}, Padded(used, frames * columns)), s.Prediction()});
        for (cyxwiz::Loss* loss : {static_cast<cyxwiz::Loss*>(&si_sdr), static_cast<cyxwiz::Loss*>(&stft)}) {
            const std::string key =
                std::string(loss == &si_sdr ? "si_sdr" : "stft") + (complex ? "_complex" : "_magnitude");
            const json& r = c.at(key);
            CheckLosses(key, HostOf(loss->Forward(out, s.Target())), r.at("loss").get<std::vector<double>>(),
                        r.at("loss_noise"));
            const std::vector<Tensor> gradients = layer.BackwardInputs(loss->Backward(out, s.Target()));
            CompareClips(key + ": d mask", HostOf(gradients.at(0)), Cut(Floats(r.at("mask_gradient")), used_sizes),
                         GradientTolerance(r));
        }
    }
}

// 40 clips of 16000 samples at n_fft 2048 are two groups: the clips of the second
// must give what the same clips give in the first.
void CheckGroups() {
    std::cout << "A batch of several groups of clips\n";
    const size_t clips = 40, samples = 16000;
    std::vector<std::vector<float>> e, t;
    for (size_t c = 0; c < clips; ++c) {
        e.push_back(Drawn(samples, static_cast<uint32_t>(c % 2) + 1));
        t.push_back(Drawn(samples, static_cast<uint32_t>(c % 2) + 3));
    }
    const Tensor prediction = FloatTensor({clips, samples}, Padded(e, samples));
    const Tensor target = FloatTensor({clips, samples}, Padded(t, samples));
    MultiResolutionStftLoss loss(std::vector<StftResolution>{{2048, 1200, 240}}, {}, Reduction::None);
    const std::vector<float> each = HostOf(loss.Forward(prediction, target));
    const std::vector<float> gradient = HostOf(loss.Backward(prediction, target));
    std::vector<float> first_losses, first_gradients;
    for (size_t c = 0; c < clips; ++c) {
        first_losses.push_back(each[c % 2]);
        const auto from = gradient.begin() + static_cast<std::ptrdiff_t>((c % 2) * samples);
        first_gradients.insert(first_gradients.end(), from, from + static_cast<std::ptrdiff_t>(samples));
    }
    Expect(each[0] != each[1], "the two sounds should have different losses");
    Within("the losses", Worst(each, first_losses), 1e-6);
    Within("the gradients", Worst(gradient, first_gradients), 1e-6);
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto made = [](std::vector<StftResolution> resolutions, MultiResolutionStftOptions options = {}) {
        return [=]() -> af::array {
            MultiResolutionStftLoss loss(resolutions, options);
            return af::array();
        };
    };
    const StftResolution usual{64, 50, 16};
    Refused("an eps of 0", "eps must be a number above 0", [] {
        SISDRLoss loss(false, 0.0f);
        return af::array();
    });
    Refused("no resolution", "give at least one resolution", made({}));
    Refused("a window above n_fft", "the resolution (n_fft 64, win_length 65, hop_length 16)",
            made({usual, {64, 65, 16}}));
    Refused("a weight below 0", "magnitude_weight must be a number of 0 or more", made({usual}, {1.0f, -1.0f}));
    Refused("two weights of 0", "nothing to learn from", made({usual}, {0.0f, 0.0f}));
    Refused("a floor of 0", "power_floor must be a number above 0", made({usual}, {1.0f, 1.0f, 0.0f}));
    Refused("a sample rate of 900 Hz", "at least 1000 Hz", [] {
        cyxwiz::DefaultStftResolutions(900);
        return af::array();
    });
    const auto run = [](const Shape& prediction, const Shape& target, const std::vector<int>& lengths = {},
                        size_t longest = 0, bool stft = false) {
        return [=]() -> af::array {
            const auto zeros = [](const Shape& s) {
                size_t n = 1;
                for (const size_t d : s) n *= d;
                return FloatTensor(s, std::vector<float>(n));
            };
            SISDRLoss si_sdr;
            MultiResolutionStftLoss multi(std::vector<StftResolution>{{64, 50, 16}});
            if (!lengths.empty()) si_sdr.SetSequenceLengths(LengthsOf(lengths, longest));
            cyxwiz::Loss& loss = stft ? static_cast<cyxwiz::Loss&>(multi) : si_sdr;
            loss.Forward(zeros(prediction), zeros(target));
            return af::array();
        };
    };
    Refused("sounds of two channels", "must be sounds", run({2, 300, 2}, {2, 300, 2}));
    Refused("a longer target", "must have the same batch and samples", run({2, 300}, {2, 301}));
    Refused("lengths of another batch", "the lengths are for 1 clips", run({2, 300}, {2, 300}, {300}, 300));
    Refused("clips too short for a resolution", "clips of 32 samples are too short for the resolution (n_fft 64",
            run({2, 32}, {2, 32}, {}, 0, true));
}

}  // namespace

int main() {
    return Main("test_oracle_sound_losses", CYXWIZ_SOUND_LOSSES_FIXTURE, [](const json& fixture) {
        CheckClips(fixture.at("clips"));
        CheckEdges(fixture.at("edges"));
        CheckDefaults(fixture.at("default"));
        CheckChain(fixture.at("chain"));
        CheckGroups();
        CheckRefusals();
    });
}
