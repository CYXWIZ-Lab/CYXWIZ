// Every pair of rows compared: ComputePairVerification (core/
// metric_learning_metrics.h) against NumPy: fixtures/pair_verification_numpy.json
// from computation_truth/reference/generate_pair_verification_fixtures.py, on the
// device CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference counts the pairs above each distinct score, in two sorted lists.
// The Engine must give its counts of pairs, equal error rate, threshold and least
// detection cost, for the cosine and for the distance: classes that overlap,
// equal scores accepted together (the crossing inside a run of them, and all
// scores equal), classes apart and reversed, a single pair of one class, a zero
// row; and 4096 rows, 8.4 M pairs in several blocks. So must its counts of the
// scores in equal steps.
//
// Then what must hold whatever the oracle: the rows' order changes nothing, the
// ids' type changes nothing, a longer row changes the distance and not the
// cosine, and moving the threshold off the crossing makes one of the two rates
// larger. Then every refusal.
//
// Tolerances: 1e-6 of a rate or a cost (the counts are whole numbers), 1e-5 of a
// threshold, which is a float32 score. On 4096 rows a device without float64 may
// put a few pairs near the crossing in another order: 1e-5 and 1e-4.

#include "sound_tensors.h"

#include "core/metric_learning_metrics.h"

using namespace cyxwiz::test::audio_oracle;
using cyxwiz::ComputePairVerification;
using cyxwiz::DataType;
using cyxwiz::PairVerificationResult;
using cyxwiz::PairVerificationScore;
using cyxwiz::Tensor;

namespace {

Tensor Ids(const std::vector<int64_t>& ids) { return Tensor({ids.size()}, ids.data(), DataType::Int64); }

void Compare(const std::string& name, const PairVerificationResult& r, const json& expected, double rate_tolerance,
             double threshold_tolerance) {
    std::printf("  %-28s same %zu other %zu EER %.6f at %.6f cost %.6f\n", name.c_str(), r.same_pairs, r.other_pairs,
                r.equal_error_rate, r.threshold, r.min_detection_cost);
    const auto close = [&](const char* what, double actual, double tolerance) {
        const double wanted = expected.at(what);
        Expect(std::fabs(actual - wanted) <= tolerance,
               name + ": " + what + " " + std::to_string(actual) + " where the reference has " + std::to_string(wanted));
    };
    Expect(r.same_pairs == expected.at("same_pairs").get<size_t>(), name + ": pairs of one class");
    Expect(r.other_pairs == expected.at("other_pairs").get<size_t>(), name + ": pairs of two classes");
    close("equal_error_rate", r.equal_error_rate, rate_tolerance);
    close("min_detection_cost", r.min_detection_cost, rate_tolerance);
    close("threshold", r.threshold, threshold_tolerance);

    const std::vector<uint64_t> same = expected.at("same_steps"), other = expected.at("other_steps");
    Expect(r.scores.same.size() == same.size() && r.scores.other.size() == other.size(), name + ": score steps");
    if (r.scores.same.size() != same.size() || r.scores.other.size() != other.size()) return;
    Expect(std::fabs(r.scores.from - expected.at("from").get<double>()) <= threshold_tolerance &&
               std::fabs(r.scores.to - expected.at("to").get<double>()) <= threshold_tolerance,
           name + ": the ends of the score steps");
    // A score on a step's edge may round into the next step: never on the small
    // cases, a few of 8.4 M pairs.
    const uint64_t moved_allowed = expected.at("points").get<size_t>() > 100000 ? 40 : 0;
    uint64_t moved = 0, same_counted = 0, other_counted = 0;
    for (size_t i = 0; i < same.size(); ++i) {
        moved += r.scores.same[i] > same[i] ? r.scores.same[i] - same[i] : same[i] - r.scores.same[i];
        moved += r.scores.other[i] > other[i] ? r.scores.other[i] - other[i] : other[i] - r.scores.other[i];
        same_counted += r.scores.same[i];
        other_counted += r.scores.other[i];
    }
    Expect(moved <= moved_allowed, name + ": " + std::to_string(moved) + " pairs in another score step");
    Expect(same_counted == r.same_pairs && other_counted == r.other_pairs, name + ": every pair is in one step");
}

void CheckCase(const json& c) {
    const std::string name = c.at("name");
    const std::vector<int64_t> ids = c.at("class_ids").get<std::vector<int64_t>>();
    const Tensor rows = FloatTensor({c.at("rows"), c.at("features")}, Floats(c.at("embeddings")));
    Compare(name + ", cosine", ComputePairVerification(rows, Ids(ids), PairVerificationScore::Cosine, 7), c.at("cosine"),
            1e-6, 1e-5);
    Compare(name + ", distance", ComputePairVerification(rows, Ids(ids), PairVerificationScore::NegativeDistance, 7),
            c.at("distance"), 1e-6, 1e-5);
}

// 4096 rows around 64 centres, made as the generator makes them.
void CheckLarge(const json& c) {
    const size_t rows = c.at("rows"), features = c.at("features"), classes = c.at("classes");
    const std::vector<float> centres = Drawn(classes * features, c.at("centre_seed"));
    std::vector<float> values = Drawn(rows * features, c.at("noise_seed"));
    std::vector<int64_t> ids(rows);
    for (size_t row = 0; row < rows; ++row) {
        ids[row] = static_cast<int64_t>(row % classes);
        for (size_t f = 0; f < features; ++f) values[row * features + f] += centres[(row % classes) * features + f];
    }
    const Tensor embeddings = FloatTensor({rows, features}, values);
    const auto held = [] {
        size_t bytes = 0, buffers = 0, in_use = 0, buffers_in_use = 0;
        af::deviceMemInfo(&bytes, &buffers, &in_use, &buffers_in_use);
        return bytes;
    };
    af::deviceGC();
    const size_t before = held();
    Compare("4096 rows, cosine", ComputePairVerification(embeddings, Ids(ids), PairVerificationScore::Cosine, 36),
            c.at("cosine"), 1e-5, 1e-4);
    // ArrayFire keeps the memory it took, so this is about the most it held at once.
    std::printf("  %-28s %zu MB more held by ArrayFire\n", "4096 rows, memory",
                (std::max(held(), before) - before) >> 20);
    Compare("4096 rows, distance", ComputePairVerification(embeddings, Ids(ids), PairVerificationScore::NegativeDistance, 36),
            c.at("distance"), 1e-5, 1e-4);
}

bool SameResult(const PairVerificationResult& a, const PairVerificationResult& b) {
    return a.same_pairs == b.same_pairs && a.other_pairs == b.other_pairs &&
           std::fabs(a.equal_error_rate - b.equal_error_rate) < 1e-9 &&
           std::fabs(a.min_detection_cost - b.min_detection_cost) < 1e-9 && std::fabs(a.threshold - b.threshold) < 1e-5;
}

void CheckRules() {
    std::cout << "Order, id types, row lengths and the threshold\n";
    const size_t rows = 60, features = 6;
    const std::vector<float> noise = Drawn(rows * features, 8), centres = Drawn(5 * features, 9);
    std::vector<float> values(noise.size()), turned(noise.size()), longer(noise.size());
    std::vector<int64_t> ids(rows), turned_ids(rows);
    std::vector<float> float_ids(rows);
    for (size_t row = 0; row < rows; ++row) {
        const size_t from = (row * 7) % rows;  // another order: 7 and 60 share no factor
        ids[row] = static_cast<int64_t>(row % 5) - 2;
        float_ids[row] = static_cast<float>(ids[row]);
        turned_ids[row] = static_cast<int64_t>(from % 5) - 2;
        for (size_t f = 0; f < features; ++f) {
            values[row * features + f] = centres[(row % 5) * features + f] + 0.5f * noise[row * features + f];
            longer[row * features + f] = values[row * features + f] * (row % 3 == 0 ? 4.0f : 1.0f);
        }
    }
    for (size_t row = 0; row < rows; ++row)
        for (size_t f = 0; f < features; ++f) turned[row * features + f] = values[((row * 7) % rows) * features + f];
    const auto measure = [&](const std::vector<float>& v, const Tensor& classes, PairVerificationScore score) {
        return ComputePairVerification(FloatTensor({rows, features}, v), classes, score);
    };
    for (const auto score : {PairVerificationScore::Cosine, PairVerificationScore::NegativeDistance}) {
        const std::string name = score == PairVerificationScore::Cosine ? "cosine" : "distance";
        const PairVerificationResult usual = measure(values, Ids(ids), score);
        Expect(SameResult(usual, measure(turned, Ids(turned_ids), score)), name + ": the rows' order changes nothing");
        Expect(SameResult(usual, measure(values, FloatTensor({rows, 1}, float_ids), score)),
               name + ": Float32 [N, 1] ids are the same ids");
        Expect(SameResult(usual, measure(longer, Ids(ids), score)) == (score == PairVerificationScore::Cosine),
               name + ": four times as long a row is the same to the cosine only");
        Expect(SameResult(usual, ComputePairVerification(FloatTensor({rows, 2, 3}, values), Ids(ids), score)),
               name + ": features of any rank");

        // The rates at the threshold it gives, counted here pair by pair.
        const auto worse_rate = [&](double threshold) {
            size_t misses = 0, false_accepts = 0;
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = i + 1; j < rows; ++j) {
                    double dot = 0.0, a = 0.0, b = 0.0, apart = 0.0;
                    for (size_t f = 0; f < features; ++f) {
                        const double x = values[i * features + f], y = values[j * features + f];
                        dot += x * y, a += x * x, b += y * y, apart += (x - y) * (x - y);
                    }
                    const double s = score == PairVerificationScore::Cosine ? dot / std::sqrt(a * b) : -std::sqrt(apart);
                    if (ids[i] == ids[j]) misses += s < threshold;
                    else false_accepts += s >= threshold;
                }
            return std::max(static_cast<double>(misses) / static_cast<double>(usual.same_pairs),
                            static_cast<double>(false_accepts) / static_cast<double>(usual.other_pairs));
        };
        const double one_pair = 1.0 / static_cast<double>(std::min(usual.same_pairs, usual.other_pairs));
        const double at = worse_rate(usual.threshold);
        Expect(std::fabs(at - usual.equal_error_rate) <= one_pair, name + ": the threshold gives the rate, to one pair");
        Expect(worse_rate(usual.threshold + 0.1) > at && worse_rate(usual.threshold - 0.1) > at,
               name + ": another threshold is worse in one of the two rates");
    }
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto measure = [](const Shape& shape, std::vector<float> values, const Tensor& ids) {
        return [=]() -> af::array {
            ComputePairVerification(FloatTensor(shape, values), ids, PairVerificationScore::Cosine);
            return af::array();
        };
    };
    const std::vector<float> six = {1.0f, 0.0f, 0.5f, 1.0f, -1.0f, 0.3f};
    std::vector<float> not_a_number = six, infinite = six;
    not_a_number[3] = std::numeric_limits<float>::quiet_NaN();
    infinite[0] = -std::numeric_limits<float>::infinity();
    Refused("three classes of one row", "a pair of rows of the same class", measure({3, 2}, six, Ids({1, 2, 3})));
    Refused("rows of one class", "a pair of rows of different classes", measure({3, 2}, six, Ids({4, 4, 4})));
    Refused("a NaN", "a value is NaN or infinite", measure({3, 2}, not_a_number, Ids({1, 1, 2})));
    Refused("an infinite value", "a value is NaN or infinite", measure({3, 2}, infinite, Ids({1, 1, 2})));
    Refused("one row", "takes 2 to 32768 embeddings, got 1", measure({1, 6}, six, Ids({1})));
    Refused("more rows than it takes", "takes 2 to 32768 embeddings, got 32769",
            measure({32769, 1}, std::vector<float>(32769, 1.0f), Ids(std::vector<int64_t>(32769, 1))));
    Refused("ids of another batch", "[batch] or [batch, 1]", measure({3, 2}, six, Ids({1, 1})));
    Refused("ids that are not whole", "Float32 pair verification class IDs must be exact finite integers",
            measure({3, 2}, six, FloatTensor({3}, {1.0f, 1.5f, 2.0f})));
    Refused("too many score steps", "counts scores in 1 to 4096 steps, got 4097", [=] {
        ComputePairVerification(FloatTensor({3, 2}, six), Ids({1, 1, 2}), PairVerificationScore::Cosine, 4097);
        return af::array();
    });
    Refused("ids as embeddings", "embeddings must be Float32", [] {
        ComputePairVerification(Ids({1, 1, 2}), Ids({1, 1, 2}), PairVerificationScore::Cosine);
        return af::array();
    });
}

}  // namespace

int main() {
    return Main("test_oracle_pair_verification", CYXWIZ_PAIR_VERIFICATION_FIXTURE, [](const json& fixture) {
        std::cout << "Small cases\n";
        for (const json& c : fixture.at("cases")) CheckCase(c);
        std::cout << "8.4 M pairs\n";
        CheckLarge(fixture.at("large"));
        CheckRules();
        CheckRefusals();
    });
}
