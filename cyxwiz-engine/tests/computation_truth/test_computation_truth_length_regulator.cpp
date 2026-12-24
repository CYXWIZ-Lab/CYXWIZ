// The Length Regulator (TOFIX251 251.16): the backend's LengthRegulatorModule,
// token vectors repeated by their durations in frames, on the device.
//
// Against PyTorch (fixtures/length_regulator_pytorch.json,
// reference/generate_length_regulator_fixtures.py): torch.repeat_interleave
// per row, padded with zero frames to the batch's frame count and cut there,
// and dL/dx through it, within 1e-6; padded tokens (0 frames), a real token of
// 0 frames, one token holding every frame, a single token, a row cut at the
// frame count, the frame count given (the recordings') or the longest row's;
// the lengths it makes, exactly; the Speak rule on a duration head's
// prediction (log1p and frames forms, the duration scale, at least one frame
// on a real token and none on a padded one), exactly, and the regulator
// reading it when Durations has no value.
//
// Engine against itself: a padded token's gradient is exactly 0; Durations
// and Predicted get no gradient; Durations win over Predicted when both have
// a value; the lengths serve one forward; wrong inputs are refused; Speak's
// durations that are not finite numbers on a real token, or add up to more
// frames than allowed, are refused by kind, and on a padded token are not read;
// the duration scale and the most frames can be set on a built module.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::LengthRegulatorModule;
using Form = cyxwiz::LengthRegulatorModule::PredictedForm;

int g_failures = 0;
double g_worst = 0.0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << message << std::endl;
    }
}

std::vector<float> Host(const cyxwiz::Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

std::vector<int32_t> HostInts(const cyxwiz::Tensor& t) {
    const int32_t* d = t.ReadData<int32_t>();
    return std::vector<int32_t>(d, d + t.NumElements());
}

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths(const std::vector<int32_t>& lengths, size_t steps) {
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), steps);
}

cyxwiz::Tensor ReadFloats(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto wide = j.at("values").get<std::vector<double>>();
    std::vector<float> values;
    values.reserve(wide.size());
    for (const double v : wide) values.push_back(static_cast<float>(v));
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

cyxwiz::Tensor ReadInts(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto values = j.at("values").get<std::vector<int32_t>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Int32);
}

// Within 1e-6 + 1e-6 |torch|.
void CheckAgainstTorch(const cyxwiz::Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<double>>();
    bool same = actual.Shape() == shape && actual.NumElements() == values.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        g_worst = (std::max)(g_worst, diff);
        same = diff <= 1e-6 + 1e-6 * std::abs(values[i]);
    }
    Check(same, what + " is PyTorch's");
}

bool NoValue(const cyxwiz::Tensor& t) { return t.Shape().empty(); }

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "length_regulator_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_LENGTH_REGULATOR_FIXTURE);
}

Form FormOf(const json& c) { return c.at("form").get<std::string>() == "frames" ? Form::Frames : Form::Log1p; }

// The regulator's cases: the output, dL/dx, the lengths it makes; a padded
// token's gradient exactly 0; no gradient for Durations and Predicted.
void CheckRegulatorCases(const json& fixture) {
    size_t cases = 0;
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const cyxwiz::Tensor x = ReadFloats(c.at("encodings"));
        const cyxwiz::Tensor durations = ReadInts(c.at("durations"));
        const auto token_lengths = c.at("token_lengths").get<std::vector<int32_t>>();
        const size_t batch = x.Shape()[0], tokens = x.Shape()[1], features = x.Shape()[2];
        const bool speak = c.contains("predicted");
        LengthRegulatorModule module(speak ? FormOf(c) : Form::Log1p, speak ? c.at("scale").get<float>() : 1.0f);
        module.SetSequenceLengthsAt(LengthRegulatorModule::kTokenLengthsSlot, Lengths(token_lengths, tokens));
        if (c.contains("frames")) {
            // The recordings' lengths: only their padded length is read.
            const size_t frames = c.at("frames").get<size_t>();
            module.SetSequenceLengthsAt(LengthRegulatorModule::kFrameLengthsSlot,
                                        Lengths(std::vector<int32_t>(batch, static_cast<int32_t>(frames)), frames));
        }
        const cyxwiz::Tensor y = speak ? module.ForwardInputs({x, cyxwiz::Tensor(), ReadFloats(c.at("predicted"))})
                                       : module.ForwardInputs({x, durations, cyxwiz::Tensor()});
        CheckAgainstTorch(y, c.at("output"), name + ": the frames");
        const auto made = module.MadeSequenceLengths();
        const auto expected_made = c.at("made_lengths").get<std::vector<int32_t>>();
        Check(made && HostInts(made->Lengths()) == expected_made && made->MaxLength() == y.Shape()[1],
              name + ": the lengths it makes are each row's frames, at most the frame count");
        const auto grads = module.BackwardInputs(ReadFloats(c.at("grad_output")));
        Check(grads.size() == 3, name + ": one gradient per input");
        if (grads.size() != 3) continue;
        CheckAgainstTorch(grads[0], c.at("grad_encodings"), name + ": the encodings' gradient");
        Check(NoValue(grads[1]) && NoValue(grads[2]), name + ": Durations and Predicted get no gradient");
        const auto dx = Host(grads[0]);
        bool zero = dx.size() == batch * tokens * features;
        for (size_t b = 0; zero && b < batch; ++b)
            for (size_t t = static_cast<size_t>(token_lengths[b]); t < tokens; ++t)
                for (size_t f = 0; f < features; ++f) zero = zero && dx[(b * tokens + t) * features + f] == 0.0f;
        Check(zero, name + ": a padded token's gradient is exactly 0");
        ++cases;
    }
    Check(cases >= 7, "the fixture's regulator cases were read (" + std::to_string(cases) + ")");
}

// The Speak rule, exactly.
void CheckSpeakCases(const json& fixture) {
    size_t cases = 0;
    for (const auto& c : fixture.at("speak_cases")) {
        const std::string name = c.at("name").get<std::string>();
        const cyxwiz::Tensor p = ReadFloats(c.at("predicted"));
        const auto lengths = Lengths(c.at("token_lengths").get<std::vector<int32_t>>(), p.Shape()[1]);
        const cyxwiz::Tensor d = LengthRegulatorModule::SpeakDurations(p, lengths.get(), FormOf(c), c.at("scale").get<float>());
        const auto expected = c.at("durations").at("values").get<std::vector<int32_t>>();
        Check(d.GetDataType() == cyxwiz::DataType::Int32 && d.Shape() == std::vector<size_t>{p.Shape()[0], p.Shape()[1]} &&
                  HostInts(d) == expected,
              name + ": the Speak frames per token are max(1, round(scale x frames)) on real tokens, 0 after");
        ++cases;
    }
    Check(cases >= 5, "the fixture's Speak cases were read (" + std::to_string(cases) + ")");
}

constexpr size_t kBatch = 2, kTokens = 3, kFeatures = 2;

cyxwiz::Tensor Encodings() {
    std::vector<float> values(kBatch * kTokens * kFeatures);
    for (size_t i = 0; i < values.size(); ++i) values[i] = 0.25f * static_cast<float>(i) - 1.0f;
    return cyxwiz::Tensor({kBatch, kTokens, kFeatures}, values.data());
}

cyxwiz::Tensor Durations(const std::vector<int32_t>& values) {
    return cyxwiz::Tensor({kBatch, kTokens}, values.data(), cyxwiz::DataType::Int32);
}

bool Refused(const std::function<void()>& run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::out_of_range&) {
        return true;
    }
    return false;
}

void CheckEngineRules() {
    const cyxwiz::Tensor x = Encodings();
    const std::vector<int32_t> d = {2, 1, 0, 1, 1, 1};
    const std::vector<float> large(kBatch * kTokens, 3.0f);
    const cyxwiz::Tensor predicted({kBatch, kTokens}, large.data());

    // Durations win over Predicted when both have a value.
    LengthRegulatorModule both, only;
    const auto with_both = Host(both.ForwardInputs({x, Durations(d), predicted}));
    const auto with_durations = Host(only.ForwardInputs({x, Durations(d), cyxwiz::Tensor()}));
    Check(with_both == with_durations, "Durations are read, not Predicted, when both have a value");

    // The frame count given serves one forward: the next one, given none,
    // takes the longest row's sum (3).
    LengthRegulatorModule module;
    module.SetSequenceLengthsAt(LengthRegulatorModule::kFrameLengthsSlot,
                                Lengths(std::vector<int32_t>(kBatch, 7), 7));
    const auto first = module.ForwardInputs({x, Durations(d), cyxwiz::Tensor()});
    const auto second = module.ForwardInputs({x, Durations(d), cyxwiz::Tensor()});
    Check(first.Shape() == std::vector<size_t>{kBatch, 7, kFeatures} &&
              second.Shape() == std::vector<size_t>{kBatch, 3, kFeatures},
          "the frame count serves one forward");

    Check(Refused([&] { LengthRegulatorModule m; m.ForwardInputs({x, cyxwiz::Tensor(), cyxwiz::Tensor()}); }),
          "neither Durations nor Predicted is refused");
    Check(Refused([&] {
              LengthRegulatorModule m;
              const std::vector<int32_t> wrong = {1, 1, 1, 1};
              m.ForwardInputs({x, cyxwiz::Tensor({kBatch, 2}, wrong.data(), cyxwiz::DataType::Int32), cyxwiz::Tensor()});
          }),
          "Durations of another shape are refused");
    Check(Refused([&] {
              LengthRegulatorModule m;
              m.ForwardInputs({x, predicted, cyxwiz::Tensor()});
          }),
          "Durations that are not whole numbers are refused");
    Check(Refused([&] { LengthRegulatorModule m(Form::Log1p, 5.0f); }), "a duration scale above 4 is refused");
    Check(Refused([&] { LengthRegulatorModule m(Form::Log1p, 0.2f); }), "a duration scale below 0.25 is refused");
    Check(Refused([&] { LengthRegulatorModule m; m.SetSequenceLengthsAt(2, nullptr); }),
          "a third lengths slot is refused");
    Check(Refused([&] {
              LengthRegulatorModule m;
              m.SetSequenceLengthsAt(LengthRegulatorModule::kTokenLengthsSlot, Lengths({3, 3, 3}, kTokens));
              m.ForwardInputs({x, Durations(d), cyxwiz::Tensor()});
          }),
          "lengths for another batch are refused");
    Check(Refused([&] { LengthRegulatorModule m; m.Forward(x); }), "one input is refused");
}

// The words of the std::domain_error or std::length_error `run` throws, after
// its kind; empty when it throws neither.
std::string SpeakRefusal(const std::function<void()>& run) {
    try {
        run();
    } catch (const std::domain_error& e) {
        return std::string("domain: ") + e.what();
    } catch (const std::length_error& e) {
        return std::string("length: ") + e.what();
    }
    return {};
}

void CheckSpeakLimits() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const auto predicted = [](const std::vector<float>& values) {
        return cyxwiz::Tensor({kBatch, kTokens}, values.data());
    };
    const auto lengths = Lengths({3, 2}, kTokens);  // the last token of row 1 is padded
    for (const Form form : {Form::Log1p, Form::Frames}) {
        const std::string which = form == Form::Log1p ? "log1p" : "frames";
        for (const float bad : {nan, inf, -inf}) {
            Check(SpeakRefusal([&] {
                      LengthRegulatorModule::SpeakDurations(predicted({1, bad, 1, 1, 1, 1}), lengths.get(), form, 1.0f);
                  }).find("domain: The Length Regulator's Predicted durations hold values that are not finite") == 0,
                  which + ": " + std::to_string(bad) + " on a real token is refused");
            int32_t padded = -1;
            const std::string refused = SpeakRefusal([&] {
                padded = HostInts(LengthRegulatorModule::SpeakDurations(predicted({1, 1, 1, 1, 1, bad}), lengths.get(),
                                                                        form, 1.0f))[5];
            });
            Check(refused.empty() && padded == 0,
                  which + ": " + std::to_string(bad) + " on a padded token is not read " + refused);
        }
    }
    // Row sums 6 and 9: the longest row counts, and the limit itself is allowed.
    const auto nine = predicted({1, 2, 3, 4, 5, 0});
    const auto speak = [&](size_t most) {
        return LengthRegulatorModule::SpeakDurations(nine, lengths.get(), Form::Frames, 1.0f, most);
    };
    Check(HostInts(speak(9)) == std::vector<int32_t>{1, 2, 3, 4, 5, 0}, "a row of exactly the most frames is made");
    const std::string past = SpeakRefusal([&] { speak(8); });
    Check(past.find("length: ") == 0 && past.find("9 frames; at most 8") != std::string::npos,
          "one frame more is refused with both numbers: " + past);
    // e^90 is no float, and 3e9 no int32: too long, never a wrapped number.
    for (const auto& [value, form] : {std::pair{90.0f, Form::Log1p}, std::pair{3e9f, Form::Frames}})
        Check(SpeakRefusal([&, v = value, f = form] {
                  LengthRegulatorModule::SpeakDurations(predicted({v, 1, 1, 1, 1, 1}), nullptr, f, 1.0f);
              }).find("length: ") == 0,
              "a prediction of " + std::to_string(value) + " is too long");

    LengthRegulatorModule module(Form::Frames, 1.0f);
    Check(module.LastDurations().Shape().empty(), "no durations before a forward");
    module.SetDurationScale(2.0f);
    const auto spoken = module.ForwardInputs({Encodings(), cyxwiz::Tensor(), nine});
    Check(module.DurationScale() == 2.0f && HostInts(module.LastDurations()) == std::vector<int32_t>{2, 4, 6, 8, 10, 1} &&
              spoken.Shape() == std::vector<size_t>{kBatch, 19, kFeatures},
          "a scale set later is used, and the durations made are kept");
    module.SetMaxSpeakFrames(18);
    Check(SpeakRefusal([&] { module.ForwardInputs({Encodings(), cyxwiz::Tensor(), nine}); }).find("at most 18") !=
              std::string::npos,
          "the most frames set later is kept to");
    Check(module.ForwardInputs({Encodings(), Durations({9, 9, 9, 1, 1, 1}), cyxwiz::Tensor()}).Shape()[1] == 27,
          "durations that are given are not held to it");
    Check(Refused([&] { module.SetDurationScale(4.5f); }) && module.DurationScale() == 2.0f,
          "a scale set above 4 is refused");
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_length_regulator")) return 1;
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (in) {
        const json fixture = json::parse(in);
        CheckRegulatorCases(fixture);
        CheckSpeakCases(fixture);
    }
    CheckEngineRules();
    CheckSpeakLimits();
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from PyTorch's repeat_interleave: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "the Length Regulator repeats each token by its frames" << std::endl;
    return 0;
}
