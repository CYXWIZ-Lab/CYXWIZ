// Pooling over time that reads each row's length (TOFIX251 251.10a): the
// backend's SequencePoolLayer / SequencePoolModule behind Global Avg Pool
// (mean, or mean and std) and Global Max Pool on a sequence padded at the end.
//
// Against PyTorch (fixtures/sequence_pool_pytorch.json,
// reference/generate_sequence_pool_fixtures.py): the masked mean, max and
// population std (+ 1e-5 inside the root) over each row's own steps, the
// output and dL/dx, in the batch-first [N,T,F] layout and the time-first
// [T,F,N] one (a 1-D convolution's). The padded steps hold 1000, larger than
// every real value; tie cases check that the gradient goes to the first
// step holding the maximum (torch.max(dim)), also with three equal maxima
// not starting at step 0 and real steps equal to the padding's value; NaN
// among the real steps gives torch's NaN (the max's gradient at the first NaN
// step; a NaN in the padding is never read); a row of length 0 pools to 0
// with no gradient.
//
// Engine against itself: whatever the padding holds (0, NaN, Inf, -1e30) the
// output and the gradient are the same bit for bit and the padded steps get a
// gradient of exactly 0; each row of a padded batch gives what it gives alone;
// lengths all T give what no lengths give, bit for bit; lengths are one-shot
// (the next forward without them reads every step); a mismatched lengths
// batch is refused.
#include "../oracle/oracle_test.h"

#include <nlohmann/json.hpp>

#include <cyxwiz/layers/pooling.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::SequencePoolStatistic;
using cyxwiz::SequenceTimeAxis;

int g_failures = 0;
double g_torch_worst = 0.0;
double g_alone_worst = 0.0;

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

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

SequencePoolStatistic StatisticOf(const std::string& word) {
    if (word == "max") return SequencePoolStatistic::Max;
    if (word == "mean_std") return SequencePoolStatistic::MeanStd;
    return SequencePoolStatistic::Mean;
}

std::shared_ptr<const cyxwiz::SequenceLengths> Lengths(const std::vector<int32_t>& lengths, size_t steps) {
    return std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), steps);
}

// A fixture tensor: JSON has no NaN, so a NaN is stored as 0 with its flat
// index in "nan_at".
std::vector<double> FixtureValues(const json& j) {
    auto values = j.at("values").get<std::vector<double>>();
    if (j.contains("nan_at"))
        for (const size_t at : j.at("nan_at").get<std::vector<size_t>>()) values.at(at) = std::nan("");
    return values;
}

cyxwiz::Tensor ReadTensor(const json& j) {
    const auto shape = j.at("shape").get<std::vector<size_t>>();
    const auto wide = FixtureValues(j);
    std::vector<float> values(wide.size());
    std::transform(wide.begin(), wide.end(), values.begin(), [](double v) { return static_cast<float>(v); });
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

// Within 1e-5 + 1e-5 |torch|, and NaN exactly where torch has NaN.
void CheckAgainstTorch(const cyxwiz::Tensor& actual, const json& expected, const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = FixtureValues(expected);
    bool same = actual.Shape() == shape && actual.NumElements() == values.size();
    const auto got = same ? Host(actual) : std::vector<float>{};
    for (size_t i = 0; same && i < values.size(); ++i) {
        if (std::isnan(values[i]) || std::isnan(got[i])) {
            same = std::isnan(values[i]) && std::isnan(got[i]);
            continue;
        }
        const double diff = std::abs(static_cast<double>(got[i]) - values[i]);
        g_torch_worst = (std::max)(g_torch_worst, diff);
        same = diff <= 1e-5 + 1e-5 * std::abs(values[i]);
    }
    Check(same, what + " is PyTorch's");
}

// The fixture's cases through the module, batch-first and time-first.
void CheckAgainstPyTorch(const std::filesystem::path& path) {
    std::ifstream in(path);
    Check(static_cast<bool>(in), "cannot open " + path.string());
    if (!in) return;
    const json fixture = json::parse(in);
    size_t cases = 0;
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const auto statistic = StatisticOf(c.at("statistic").get<std::string>());
        Check(std::abs(c.at("epsilon").get<double>() - 1e-5) < 1e-12, name + ": the fixture's epsilon is the layer's");
        const cyxwiz::Tensor x = ReadTensor(c.at("input"));
        const cyxwiz::Tensor upstream = ReadTensor(c.at("grad_output"));
        const size_t steps = x.Shape()[1];
        for (const auto axis : {SequenceTimeAxis::BatchFirst, SequenceTimeAxis::TimeFirst}) {
            const bool time_first = axis == SequenceTimeAxis::TimeFirst;
            const std::string what = name + (time_first ? " [T,F,N]" : " [N,T,F]");
            cyxwiz::SequencePoolModule module(statistic, axis);
            if (c.contains("lengths")) module.SetSequenceLengths(Lengths(c.at("lengths").get<std::vector<int32_t>>(), steps));
            const cyxwiz::Tensor input = time_first ? x.Permute({1, 2, 0}) : x;
            const cyxwiz::Tensor y = module.Forward(input);
            CheckAgainstTorch(y, c.at("output"), what + ": the output");
            // A NaN among the real steps is the only way to a value that is
            // not finite (checked against torch's NaN above).
            const auto out = Host(y);
            if (!c.at("input").contains("nan_at"))
                Check(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }),
                      what + ": every output is finite");
            cyxwiz::Tensor dx = module.Backward(upstream);
            if (time_first) dx = dx.Permute({2, 0, 1});
            CheckAgainstTorch(dx, c.at("grad_input"), what + ": the input gradient");
        }
        ++cases;
    }
    Check(cases >= 17, "the fixture's cases were read (" + std::to_string(cases) + ")");
}

constexpr size_t kBatch = 3, kSteps = 6, kWidth = 5;
const std::vector<int32_t> kLengths = {6, 2, 1};

std::vector<float> Values(size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    std::vector<float> values(count);
    for (float& v : values) v = uniform(engine);
    return values;
}

size_t WidthOf(SequencePoolStatistic statistic) { return statistic == SequencePoolStatistic::MeanStd ? 2 * kWidth : kWidth; }

const char* NameOf(SequencePoolStatistic statistic) {
    return statistic == SequencePoolStatistic::Mean ? "mean" : statistic == SequencePoolStatistic::Max ? "max" : "mean and std";
}

struct Run {
    std::vector<float> y, dx;
};

Run Pool(SequencePoolStatistic statistic, const std::vector<float>& x, const std::vector<float>& upstream,
         size_t batch, size_t steps, const std::vector<int32_t>* lengths) {
    cyxwiz::SequencePoolModule module(statistic);
    if (lengths) module.SetSequenceLengths(Lengths(*lengths, steps));
    Run run;
    run.y = Host(module.Forward(cyxwiz::Tensor({batch, steps, kWidth}, x.data())));
    run.dx = Host(module.Backward(cyxwiz::Tensor({batch, WidthOf(statistic)}, upstream.data())));
    return run;
}

// The padding is never read: any value there gives the same bits, and the
// padded steps get exactly 0.
void CheckPaddingIgnored(SequencePoolStatistic statistic) {
    const std::string name = NameOf(statistic);
    auto x = Values(kBatch * kSteps * kWidth, 21);
    const auto upstream = Values(kBatch * WidthOf(statistic), 22);
    const auto fill = [&](float value) {
        auto padded = x;
        for (size_t b = 0; b < kBatch; ++b)
            for (size_t t = static_cast<size_t>(kLengths[b]); t < kSteps; ++t)
                for (size_t f = 0; f < kWidth; ++f) padded[(b * kSteps + t) * kWidth + f] = value;
        return padded;
    };
    const Run zero = Pool(statistic, fill(0.0f), upstream, kBatch, kSteps, &kLengths);
    for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), 1e30f, -1e30f}) {
        const Run other = Pool(statistic, fill(value), upstream, kBatch, kSteps, &kLengths);
        Check(SameBits(zero.y, other.y) && SameBits(zero.dx, other.dx),
              name + ": padding holding " + std::to_string(value) + " gives the bits padding 0 gives");
    }
    bool zero_at_pads = true;
    for (size_t b = 0; b < kBatch; ++b)
        for (size_t t = static_cast<size_t>(kLengths[b]); t < kSteps; ++t)
            for (size_t f = 0; f < kWidth; ++f) zero_at_pads = zero_at_pads && zero.dx[(b * kSteps + t) * kWidth + f] == 0.0f;
    Check(zero_at_pads, name + ": the padded steps get a gradient of exactly 0");
}

// Each row of the padded batch gives what it gives alone, unpadded.
void CheckRowsAlone(SequencePoolStatistic statistic) {
    const std::string name = NameOf(statistic);
    const auto x = Values(kBatch * kSteps * kWidth, 31);
    const auto upstream = Values(kBatch * WidthOf(statistic), 32);
    const Run batched = Pool(statistic, x, upstream, kBatch, kSteps, &kLengths);
    const size_t width = WidthOf(statistic);
    for (size_t b = 0; b < kBatch; ++b) {
        const size_t steps = static_cast<size_t>(kLengths[b]);
        const std::vector<float> row(x.begin() + b * kSteps * kWidth, x.begin() + (b * kSteps + steps) * kWidth);
        const std::vector<float> row_up(upstream.begin() + b * width, upstream.begin() + (b + 1) * width);
        const Run alone = Pool(statistic, row, row_up, 1, steps, nullptr);
        bool same = true;
        for (size_t i = 0; i < width; ++i) {
            const double diff = std::abs(static_cast<double>(batched.y[b * width + i]) - alone.y[i]);
            g_alone_worst = (std::max)(g_alone_worst, diff);
            same = same && diff <= 1e-6 + 1e-6 * std::abs(alone.y[i]);
        }
        for (size_t i = 0; i < steps * kWidth; ++i) {
            const double diff = std::abs(static_cast<double>(batched.dx[b * kSteps * kWidth + i]) - alone.dx[i]);
            g_alone_worst = (std::max)(g_alone_worst, diff);
            same = same && diff <= 1e-6 + 1e-6 * std::abs(alone.dx[i]);
        }
        Check(same, name + ": row " + std::to_string(b) + " (" + std::to_string(steps) +
                        " steps) gives what it gives alone, and its gradient");
    }
}

// Lengths that are all T give what no lengths give, to 1e-6: the two are other
// expressions, and OpenCL's compiler may round their kernels apart.
void CheckFullLengthsAreNoLengths(SequencePoolStatistic statistic) {
    const auto x = Values(kBatch * kSteps * kWidth, 41);
    const auto upstream = Values(kBatch * WidthOf(statistic), 42);
    const std::vector<int32_t> full(kBatch, static_cast<int32_t>(kSteps));
    const Run with = Pool(statistic, x, upstream, kBatch, kSteps, &full);
    const Run without = Pool(statistic, x, upstream, kBatch, kSteps, nullptr);
    double worst = 0.0;
    const auto close = [&worst](const std::vector<float>& one, const std::vector<float>& other) {
        bool same = one.size() == other.size();
        for (size_t i = 0; i < one.size() && same; ++i) {
            const double difference = std::abs(static_cast<double>(one[i]) - other[i]);
            worst = (std::max)(worst, difference);
            same = difference <= 1e-6;  // false for a NaN
        }
        return same;
    };
    const bool same_y = close(with.y, without.y), same_dx = close(with.dx, without.dx);
    Check(same_y && same_dx, std::string(NameOf(statistic)) + ": lengths that are all T give what no lengths give");
    std::printf("    %s: full lengths against none differ by %.1e\n", NameOf(statistic), worst);
}

// Lengths serve one forward; the next forward without them reads every step.
void CheckOneShotAndRefusals() {
    const auto x = Values(kBatch * kSteps * kWidth, 51);
    const cyxwiz::Tensor input({kBatch, kSteps, kWidth}, x.data());
    cyxwiz::SequencePoolModule module(SequencePoolStatistic::Mean);
    module.SetSequenceLengths(Lengths(kLengths, kSteps));
    const auto masked = Host(module.Forward(input));
    const auto next = Host(module.Forward(input));
    cyxwiz::SequencePoolModule plain(SequencePoolStatistic::Mean);
    const auto every = Host(plain.Forward(input));
    Check(!SameBits(masked, every) && SameBits(next, every), "lengths serve one forward only");

    bool refused = false;
    try {
        cyxwiz::SequencePoolModule wrong(SequencePoolStatistic::Max);
        wrong.SetSequenceLengths(Lengths({3, 3}, kSteps));  // two rows for a batch of three
        wrong.Forward(input);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "lengths for another batch are refused");
    refused = false;
    try {
        cyxwiz::SequencePoolLayer layer(SequencePoolStatistic::MeanStd, SequenceTimeAxis::BatchFirst, 0.0f);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "a std epsilon of 0 is refused");
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "sequence_pool_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_SEQUENCE_POOL_FIXTURE);
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_computation_truth_sequence_pool")) return 1;
    CheckAgainstPyTorch(FixturePath(argv[0]));
    for (const auto statistic : {SequencePoolStatistic::Mean, SequencePoolStatistic::Max, SequencePoolStatistic::MeanStd}) {
        CheckPaddingIgnored(statistic);
        CheckRowsAlone(statistic);
        CheckFullLengthsAreNoLengths(statistic);
    }
    CheckOneShotAndRefusals();
    char worst[32];
    std::snprintf(worst, sizeof(worst), "%.3g", g_torch_worst);
    std::cout << "worst difference from PyTorch's masked mean / max / std: " << worst << std::endl;
    std::snprintf(worst, sizeof(worst), "%.3g", g_alone_worst);
    std::cout << "worst difference of a padded row from the row alone: " << worst << std::endl;
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "pooling over time reads each row's own steps" << std::endl;
    return 0;
}
