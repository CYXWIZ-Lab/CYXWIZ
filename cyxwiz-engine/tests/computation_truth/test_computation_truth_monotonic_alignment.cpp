// Monotonic Alignment (TOFIX251 251.16a): the backend's
// MonotonicAlignmentModule, monotonic alignment search on the device.
//
// Against the straight VITS loops in NumPy float32
// (fixtures/monotonic_alignment_reference.json,
// reference/generate_monotonic_alignment_fixtures.py): fed the same score S,
// the durations are the same integers, for every count of frames evaluated
// together (1, 2, 3, the module's own and 7): random S, exact ties at the
// backtrack's decisions, every cell a tie, as many tokens as frames, one
// token, padding on both axes (large values in the padded cells), one row
// much shorter, frame counts past a multiple of the count. S from the means
// and the frames against Grad-TTS's log prior within 1e-5; the templates case
// (frames = known templates repeated by known durations plus noise, means =
// the templates) gives the known durations exactly.
//
// Engine against itself: each row's durations sum to its frames and padded
// tokens get 0; no gradient for Means and Frames; the lengths serve one
// forward; wrong inputs are refused.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::MonotonicAlignmentModule;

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

// The fixture's float32 values are written exactly: the cast gives them back.
cyxwiz::Tensor ReadFloats(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto wide = j.at("values").get<std::vector<double>>();
    std::vector<float> values;
    values.reserve(wide.size());
    for (const double v : wide) values.push_back(static_cast<float>(v));
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

bool NoValue(const cyxwiz::Tensor& t) { return t.Shape().empty(); }

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "monotonic_alignment_reference.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_MONOTONIC_ALIGNMENT_FIXTURE);
}

// Each row's durations sum to its frames, and padded tokens get none.
bool RowsSumToFrames(const std::vector<int32_t>& durations, size_t tokens, const std::vector<int32_t>& token_lengths,
                     const std::vector<int32_t>& frame_lengths) {
    if (durations.size() != tokens * token_lengths.size()) return false;
    for (size_t b = 0; b < token_lengths.size(); ++b) {
        int64_t sum = 0;
        for (size_t t = 0; t < tokens; ++t) {
            const int32_t d = durations[b * tokens + t];
            if (static_cast<int32_t>(t) < token_lengths[b] ? d < 1 : d != 0) return false;
            sum += d;
        }
        if (sum != frame_lengths[b]) return false;
    }
    return true;
}

// The same S gives the reference's durations, for every count of frames
// evaluated together.
void CheckScoreCases(const json& fixture) {
    size_t cases = 0;
    const std::vector<size_t> counts = {1, 2, 3, MonotonicAlignmentModule::kFramesPerEvaluation, 7};
    for (const auto& c : fixture.at("score_cases")) {
        const std::string name = c.at("name").get<std::string>();
        const cyxwiz::Tensor score = ReadFloats(c.at("score"));
        const size_t frames = score.Shape()[1], tokens = score.Shape()[2];
        const auto token_lengths = c.at("token_lengths").get<std::vector<int32_t>>();
        const auto frame_lengths = c.at("frame_lengths").get<std::vector<int32_t>>();
        const auto expected = c.at("durations").at("values").get<std::vector<int32_t>>();
        const auto tl = Lengths(token_lengths, tokens);
        const auto fl = Lengths(frame_lengths, frames);
        for (const size_t count : counts) {
            const cyxwiz::Tensor d = MonotonicAlignmentModule::BestPathDurations(score, tl.get(), fl.get(), count);
            const std::string what = name + " (" + std::to_string(count) + " frames together)";
            Check(d.GetDataType() == cyxwiz::DataType::Int32 &&
                      d.Shape() == std::vector<size_t>{score.Shape()[0], tokens},
                  what + ": the durations are int32 [batch, tokens]");
            if (d.GetDataType() != cyxwiz::DataType::Int32) continue;
            const auto got = HostInts(d);
            Check(got == expected, what + ": the durations are the VITS loops' from the same score");
            Check(RowsSumToFrames(got, tokens, token_lengths, frame_lengths),
                  what + ": each row's durations sum to its frames, at least 1 on a real token, 0 after");
        }
        ++cases;
    }
    Check(cases >= 9, "the fixture's score cases were read (" + std::to_string(cases) + ")");
}

// S from the means and the frames: Grad-TTS's log prior, within 1e-5.
void CheckScoreFromMeans(const json& fixture) {
    const json& c = fixture.at("score_from_means");
    const cyxwiz::Tensor s = MonotonicAlignmentModule::AlignmentScore(ReadFloats(c.at("means")), ReadFloats(c.at("frames")));
    const auto shape = c.at("score").at("shape").get<std::vector<size_t>>();
    const auto values = c.at("score").at("values").get<std::vector<double>>();
    bool same = s.Shape() == shape && s.GetDataType() == cyxwiz::DataType::Float32 && s.NumElements() == values.size();
    const auto got = same ? Host(s) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        g_worst = (std::max)(g_worst, diff);
        same = diff <= 1e-5 + 1e-5 * std::abs(values[i]);
    }
    Check(same, "the score from the means and the frames is Grad-TTS's log prior");
}

// Known templates repeated by known durations: the module finds them exactly.
void CheckTemplates(const json& fixture) {
    const json& c = fixture.at("templates");
    const cyxwiz::Tensor means = ReadFloats(c.at("means"));
    const cyxwiz::Tensor frames = ReadFloats(c.at("frames"));
    const auto token_lengths = c.at("token_lengths").get<std::vector<int32_t>>();
    const auto frame_lengths = c.at("frame_lengths").get<std::vector<int32_t>>();
    const auto known = c.at("durations").at("values").get<std::vector<int32_t>>();
    const size_t batch = means.Shape()[0], tokens = means.Shape()[1], frame_count = frames.Shape()[1];

    MonotonicAlignmentModule module;
    module.SetSequenceLengthsAt(MonotonicAlignmentModule::kTokenLengthsSlot, Lengths(token_lengths, tokens));
    module.SetSequenceLengthsAt(MonotonicAlignmentModule::kFrameLengthsSlot, Lengths(frame_lengths, frame_count));
    const cyxwiz::Tensor d = module.ForwardInputs({means, frames});
    Check(d.GetDataType() == cyxwiz::DataType::Int32 && HostInts(d) == known,
          "templates repeated by known durations give those durations exactly");

    // No gradient for Means and Frames.
    const auto grads = module.BackwardInputs(cyxwiz::Tensor());
    Check(grads.size() == 2 && NoValue(grads[0]) && NoValue(grads[1]), "Means and Frames get no gradient");

    // The lengths served that forward only: the next one, given none, reads
    // every token and every frame as real.
    const cyxwiz::Tensor all = module.ForwardInputs({means, frames});
    Check(all.GetDataType() == cyxwiz::DataType::Int32 &&
              RowsSumToFrames(HostInts(all), tokens, std::vector<int32_t>(batch, static_cast<int32_t>(tokens)),
                              std::vector<int32_t>(batch, static_cast<int32_t>(frame_count))),
          "the lengths serve one forward");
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

cyxwiz::Tensor Filled(const std::vector<size_t>& shape, float start) {
    size_t n = 1;
    for (const size_t s : shape) n *= s;
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i) values[i] = start + 0.125f * static_cast<float>(i % 17);
    return cyxwiz::Tensor(shape, values.data());
}

void CheckRefusals() {
    const cyxwiz::Tensor means = Filled({2, 3, 4}, -1.0f);
    const cyxwiz::Tensor frames = Filled({2, 7, 4}, 0.5f);
    Check(Refused([&] { MonotonicAlignmentModule m; m.ForwardInputs({means}); }), "one input is refused");
    Check(Refused([&] { MonotonicAlignmentModule m; m.Forward(means); }), "Forward with one tensor is refused");
    Check(Refused([&] { MonotonicAlignmentModule m; m.ForwardInputs({Filled({2, 3}, 0.0f), frames}); }),
          "Means that are not [batch, tokens, features] are refused");
    Check(Refused([&] { MonotonicAlignmentModule m; m.ForwardInputs({means, Filled({2, 7, 5}, 0.0f)}); }),
          "Frames with other features than the Means are refused");
    Check(Refused([&] { MonotonicAlignmentModule m; m.ForwardInputs({means, Filled({3, 7, 4}, 0.0f)}); }),
          "Frames of another batch are refused");
    Check(Refused([&] {
              MonotonicAlignmentModule m;
              m.SetSequenceLengthsAt(MonotonicAlignmentModule::kTokenLengthsSlot, Lengths({3, 3, 3}, 3));
              m.ForwardInputs({means, frames});
          }),
          "token lengths for another batch are refused");
    Check(Refused([&] {
              MonotonicAlignmentModule m;
              m.SetSequenceLengthsAt(MonotonicAlignmentModule::kFrameLengthsSlot, Lengths({7, 6}, 9));
              m.ForwardInputs({means, frames});
          }),
          "frame lengths for another frame count are refused");
    Check(Refused([&] { MonotonicAlignmentModule m; m.SetSequenceLengthsAt(2, nullptr); }),
          "a third lengths slot is refused");
    const cyxwiz::Tensor score = MonotonicAlignmentModule::AlignmentScore(means, frames);
    Check(Refused([&] { MonotonicAlignmentModule::BestPathDurations(score, nullptr, nullptr, 0); }),
          "zero frames together are refused");
    Check(Refused([&] {
              MonotonicAlignmentModule::BestPathDurations(score, nullptr, nullptr,
                                                          MonotonicAlignmentModule::kMaxFramesPerEvaluation + 1);
          }),
          "more frames together than the most are refused");
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_monotonic_alignment")) return 1;
    const auto path = FixturePath(argv[0]);
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (in) {
        const json fixture = json::parse(in);
        CheckScoreCases(fixture);
        CheckScoreFromMeans(fixture);
        CheckTemplates(fixture);
    }
    CheckRefusals();
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_worst);
    std::cout << "worst difference from Grad-TTS's log prior: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "Monotonic Alignment finds the VITS path on the device" << std::endl;
    return 0;
}
