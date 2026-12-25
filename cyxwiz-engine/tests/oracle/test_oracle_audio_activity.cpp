// Voice activity and silence trimming (cyxwiz/audio_dsp.h: VoiceActivity,
// TrimSilence) against the rule written out frame by frame in float64:
// fixtures/audio_activity_reference.json from
// computation_truth/reference/generate_audio_activity_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. No library computes this rule. Twelve
// thresholds from 0.05 to 3000 pin each frame's score down from both sides.
// Then what must hold whatever the reference: a clip is judged on its own
// samples alone, its level does not matter, and long clips, which are computed
// in several blocks, are marked and trimmed right on both sides of a block's edge.
//
// There are no tolerances: a mark is 1 or 0 and a kept sample is the clip's. No
// threshold of the fixture lies within 0.1 % of a score.

#include "audio_oracle.h"

#include <cstdint>

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;

namespace {

audio::VoiceActivitySpec ActivityOf(const json& a) {
    audio::VoiceActivitySpec activity;
    activity.threshold = a.at("threshold");
    activity.range_db = a.at("range_db");
    activity.shortest_ms = a.at("shortest_ms");
    activity.hold_ms = a.at("hold_ms");
    return activity;
}

// One row of digits per clip, as (1, frames, clips).
af::array Marks(const json& rows) {
    std::vector<float> out;
    for (const json& row : rows)
        for (const char digit : row.get<std::string>()) out.push_back(digit == '1' ? 1.0f : 0.0f);
    const auto clips = static_cast<dim_t>(rows.size());
    return af::array(1, static_cast<dim_t>(out.size()) / clips, clips, out.data());
}

void ExpectMarks(const std::string& name, const af::array& actual, const af::array& expected) {
    if (actual.dims() != expected.dims()) {
        Expect(false, name + ": another shape than expected");
        return;
    }
    const std::vector<float> a = Host(actual), e = Host(expected);
    size_t wrong = 0;
    for (size_t i = 0; i < e.size(); ++i) wrong += a[i] != e[i];
    std::printf("  %-52s %zu of %zu marks differ\n", name.c_str(), wrong, e.size());
    Expect(wrong == 0, name + ": " + std::to_string(wrong) + " marks differ");
}

void CheckMarks(const json& fixture, const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "VoiceActivity against the rule in float64\n";
    for (const json& c : fixture.at("marks")) {
        const audio::AudioFeatureSpec spec = SpecOf(c.at("spec"));
        for (const json& run : c.at("runs")) {
            const audio::VoiceActivitySpec activity = ActivityOf(run.at("activity"));
            char name[128];
            std::snprintf(name, sizeof name, "%s, threshold %.4g, %.0f/%.0f ms", c.at("name").get<std::string>().c_str(),
                          activity.threshold, activity.shortest_ms, activity.hold_ms);
            ExpectMarks(name, audio::VoiceActivity(sounds, Lengths(lengths), spec, activity), Marks(run.at("marks")));
        }
    }

    std::cout << "whatever the reference\n";
    const json& c = fixture.at("marks").at(0);
    const audio::AudioFeatureSpec spec = SpecOf(c.at("spec"));
    const af::array marks = audio::VoiceActivity(sounds, Lengths(lengths), spec);
    ExpectMarks("the struct's own defaults", marks, Marks(c.at("runs").at(12).at("marks")));

    af::array dirty = sounds.copy();
    dirty(af::seq(lengths[1], af::end), 1) = af::NaN;
    ExpectMarks("NaN after a clip's own samples", audio::VoiceActivity(dirty, Lengths(lengths), spec), marks);

    const int own = c.at("own_frames").at(1);
    ExpectMarks("a clip alone", audio::VoiceActivity(sounds(af::seq(0, lengths[1] - 1), 1), Lengths({lengths[1]}), spec),
                marks(af::span, af::seq(0, own - 1), 1));
    ExpectMarks("the same clips 36 dB softer", audio::VoiceActivity(sounds / 64.0f, Lengths(lengths), spec), marks);

    audio::AudioFeatureSpec other = spec;  // settings of the features that the marks must not depend on
    other.pad_mode = audio::PadMode::Constant;
    other.power = 1.0f;
    other.scale = audio::FeatureScale::Decibel;
    other.n_mels = 13;
    other.f_min = 1000.0f;
    const af::array longer = af::join(1, sounds(af::span, 0), sounds(af::span, 2));
    ExpectMarks("other pad mode, power, scale and mels",
                audio::VoiceActivity(longer, Lengths({lengths[0], lengths[2]}), other),
                af::join(2, marks(af::span, af::span, 0), marks(af::span, af::span, 2)));
}

void CheckTrim(const json& fixture, const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "TrimSilence\n";
    const auto samples = static_cast<size_t>(sounds.dims(0));
    for (const json& c : fixture.at("trim")) {
        const std::string name = c.at("name");
        const auto trim = c.at("trim") == "ends" ? audio::SilenceTrim::Ends : audio::SilenceTrim::All;
        af::array kept;
        const af::array out =
            audio::TrimSilence(sounds, Lengths(lengths), Marks(c.at("marks")), SpecOf(c.at("spec")), trim, kept);
        Expect(out.dims() == sounds.dims(), name + ": the batch's shape");
        std::vector<int> left(lengths.size());
        Expect(kept.type() == s32 && kept.elements() == static_cast<dim_t>(left.size()), name + ": a length per clip");
        kept.host(left.data());
        const std::vector<float> values = Host(out);
        for (size_t k = 0; k < left.size(); ++k) {
            Expect(left[k] == c.at("kept").at(k).get<int>(), name + ", clip " + std::to_string(k) + ": " +
                                                                 std::to_string(left[k]) + " samples left");
            // FNV-1a over the bytes, as the generator.
            uint64_t hash = 0xCBF29CE484222325ull;
            const auto* bytes = reinterpret_cast<const unsigned char*>(values.data() + k * samples);
            for (size_t b = 0; b < samples * sizeof(float); ++b) hash = (hash ^ bytes[b]) * 0x100000001B3ull;
            Expect(hash == c.at("checksum").at(k).get<uint64_t>(),
                   name + ", clip " + std::to_string(k) + ": not the samples expected, in their order, then zeros");
        }
        std::printf("  %-52s %d, %d, %d, %d, %d samples left\n", name.c_str(), left[0], left[1], left[2], left[3], left[4]);
    }
}

// Five minutes at 8 kHz: two blocks of frames and three runs of samples. A
// tone of one second in every twenty, one of them across the blocks' edge at
// frame 16,384.
void CheckFiveMinutes() {
    std::cout << "five minutes at 8000 Hz\n";
    constexpr dim_t kSamples = 2'400'000;
    constexpr int kPeriod = 160'000, kFirst = 26'000, kEnd = 34'000;
    const std::vector<unsigned long long> key = {7};
    const af::array i = af::range(af::dim4(kSamples), 0, s32), phase = i % kPeriod;
    const af::array tone = 0.2f * af::sin((i % 20).as(f32) * static_cast<float>(2.0 * 3.14159265358979 / 20.0));
    const af::array clip = 0.01f * audio::CounterNormal(kSamples, af::array(1, key.data())) +
                           af::select(phase >= kFirst && phase < kEnd, tone, 0.0);
    audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 80;
    const std::vector<float> marks = Host(audio::VoiceActivity(clip, Lengths({static_cast<int>(kSamples)}), spec));
    Expect(marks.size() == 30001, "five minutes: " + std::to_string(marks.size()) + " frames");
    size_t missed = 0, extra = 0;
    for (size_t t = 0; t < marks.size(); ++t) {
        const int at = static_cast<int>(t * 80 % kPeriod);
        // The hold is 800 samples; a window and the smoothing see 288 past the tone.
        missed += at >= kFirst - 800 && at < kEnd + 800 && marks[t] != 1.0f;
        extra += (at < kFirst - 1200 || at >= kEnd + 1200) && marks[t] != 0.0f;
    }
    std::printf("  %zu frames of the tones missed, %zu marked away from them\n", missed, extra);
    Expect(missed == 0 && extra == 0, "five minutes are marked wrong");
}

void CheckLongTrim() {
    std::cout << "2 x 700,000 samples trimmed\n";
    constexpr dim_t kSamples = 700'000;
    const std::vector<int> lengths = {static_cast<int>(kSamples), 650'001};
    // Each sample says where it comes from (exact in float32 below 2^24).
    const af::array counted = af::moddims(af::range(af::dim4(2 * kSamples), 0, f32) + 1.0f, kSamples, 2);
    audio::AudioFeatureSpec spec;
    const auto frames = static_cast<size_t>(audio::FrameCount(spec, kSamples));
    // The first clip ends in silence; the second one's last own frame, 3250, is
    // active, so its padding is next to a frame that stays.
    const auto active = [](size_t t) { return t >= 5 && t < 3400 && t % 5 < 3; };
    const size_t last_active[2] = {3397, 3250};
    std::vector<float> marks(2 * frames);
    for (size_t t = 0; t < frames; ++t) marks[t] = marks[frames + t] = active(t) ? 1.0f : 0.0f;
    const af::array activity(1, static_cast<dim_t>(frames), 2, marks.data());
    for (const auto trim : {audio::SilenceTrim::Ends, audio::SilenceTrim::All}) {
        std::vector<float> expected(2 * static_cast<size_t>(kSamples), 0.0f);
        std::vector<int> wanted(2, 0), left(2);
        const auto hop = static_cast<size_t>(spec.HopLength());
        for (size_t c = 0; c < 2; ++c)
            for (size_t s = 0, own = static_cast<size_t>(audio::FrameCount(spec, lengths[c]));
                 s < static_cast<size_t>(lengths[c]); ++s) {
                const size_t t = std::min((s + hop / 2) / hop, own - 1);
                if (trim == audio::SilenceTrim::Ends ? t >= 5 && t <= last_active[c] : active(t))
                    expected[c * kSamples + static_cast<size_t>(wanted[c]++)] = static_cast<float>(c * kSamples + s + 1);
            }
        af::array kept;
        const af::array out = audio::TrimSilence(counted, Lengths(lengths), activity, spec, trim, kept);
        kept.host(left.data());
        const std::string name = trim == audio::SilenceTrim::Ends ? "ends" : "all";
        std::printf("  %-52s %d and %d samples left\n", name.c_str(), left[0], left[1]);
        Expect(left == wanted, "long clips, " + name + ": the samples left");
        Expect(Host(out) == expected, "long clips, " + name + ": not the samples expected, in their order");
    }
}

void CheckRefusals(const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "refusals\n";
    audio::AudioFeatureSpec base;
    base.sample_rate = 8000;
    base.n_fft = 256;
    base.hop_length = 80;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto with = [&](const std::string& what, const std::string& says,
                          const std::function<void(audio::VoiceActivitySpec&, audio::AudioFeatureSpec&)>& change) {
        audio::VoiceActivitySpec activity;
        audio::AudioFeatureSpec spec = base;
        change(activity, spec);
        Refused(what, says, [&] { return audio::VoiceActivity(sounds, Lengths(lengths), spec, activity); });
    };
    using V = audio::VoiceActivitySpec;
    using S = audio::AudioFeatureSpec;
    with("a threshold of 0", "threshold must be above 0", [](V& v, S&) { v.threshold = 0.0f; });
    with("a range of 0 dB", "range must be 1 .. 120", [](V& v, S&) { v.range_db = 0.0f; });
    with("a shortest activity below 0", "shortest activity must be 0", [](V& v, S&) { v.shortest_ms = -1.0f; });
    with("a hold that is no number", "hold must be 0", [&](V& v, S&) { v.hold_ms = nan; });
    with("a sample rate of 160 Hz", "80 Hz up", [](V&, S& s) { s.sample_rate = 160; });
    with("an n_fft of 2", "too short to tell frequencies apart", [](V&, S& s) { s.n_fft = 2; });
    Refused("a clip too short for a frame", "too short for n_fft 256", [&] {
        return audio::VoiceActivity(sounds(af::seq(0, 99), 0), Lengths({100}), base);
    });

    const auto trimmed = [&](const af::array& activity, audio::SilenceTrim trim) {
        af::array kept;
        return audio::TrimSilence(sounds, Lengths(lengths), activity, base, trim, kept);
    };
    const auto clips = static_cast<dim_t>(lengths.size());
    const auto frames = static_cast<dim_t>(audio::FrameCount(base, sounds.dims(0)));
    Refused("marks for other frames", "a mark for each frame",
            [&] { return trimmed(af::constant(1.0f, 1, frames - 1, clips), audio::SilenceTrim::All); });
    Refused("an unknown way to trim", "unknown way to trim silence 7",
            [&] { return trimmed(af::constant(1.0f, 1, frames, clips), static_cast<audio::SilenceTrim>(7)); });
}

}  // namespace

int main() {
    return Main("test_oracle_audio_activity", CYXWIZ_AUDIO_ACTIVITY_FIXTURE, [](const json& fixture) {
        const std::vector<int> lengths = fixture.at("lengths");
        const af::array sounds =
            Device(fixture.at("sounds"), fixture.at("samples"), static_cast<dim_t>(lengths.size()));
        CheckMarks(fixture, sounds, lengths);
        CheckTrim(fixture, sounds, lengths);
        CheckFiveMinutes();
        CheckLongTrim();
        CheckRefusals(sounds, lengths);
    });
}
