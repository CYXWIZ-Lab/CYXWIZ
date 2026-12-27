// The best right answer of each row: SearchRows (core/metric_learning_metrics.h)
// against NumPy: fixtures/row_search_numpy.json from
// computation_truth/reference/generate_row_search_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects.
//
// The reference sorts one row's float64 scores at a time and walks down the list
// to the first right answer. How many rows have one among their first k are
// counts, and the Engine's must be equal: by dot product and by distance, with
// items of one row and of several, equal scores between right and wrong answers,
// the same numbers in every row (which must find what luck gives), fewer
// candidates than k, rows without a right answer, a row left out of its own
// search, a row and a candidate that hold a NaN, and 3000 rows against 3000.
//
// Every case also in blocks of one row and of three, which must give the same
// counts as one block; the large one in small blocks must need less memory than
// its 9 M scores. Then Retrieval Metrics, which reads the search, against the
// same counts, and every refusal.
//
// The sum of 1 / rank is a float32 sum: 1e-5 of it.

#include "sound_tensors.h"

#include "core/metric_learning_metrics.h"

using namespace cyxwiz::test::audio_oracle;
using cyxwiz::DataType;
using cyxwiz::RowSearchResult;
using cyxwiz::RowSearchSettings;
using cyxwiz::SearchRows;
using cyxwiz::SearchScore;
using cyxwiz::Tensor;

namespace {

constexpr size_t kAny = std::numeric_limits<size_t>::max();  // a right answer at any rank

Tensor Items(const std::vector<int64_t>& items) { return Tensor({items.size()}, items.data(), DataType::Int64); }

SearchScore ScoreOf(const std::string& name) { return name == "dot" ? SearchScore::DotProduct : SearchScore::Distance; }

std::string Text(const std::vector<size_t>& counts) {
    std::string out;
    for (const size_t count : counts) out += (out.empty() ? "" : " ") + std::to_string(count);
    return out;
}

// `found` holds the fixture's ks and one more, kAny.
void Compare(const std::string& name, const RowSearchResult& r, const json& expected, size_t rows) {
    std::vector<size_t> wanted = expected.at("found").get<std::vector<size_t>>();
    wanted.push_back(expected.at("answered").get<size_t>());
    const double sum = expected.at("reciprocal_rank_sum");
    std::printf("  %-40s found %-22s sum of 1/rank %.5f\n", name.c_str(), Text(r.found).c_str(), r.reciprocal_rank_sum);
    Expect(r.rows == rows, name + ": the number of rows");
    Expect(r.found == wanted, name + ": found " + Text(r.found) + " where the reference has " + Text(wanted));
    Expect(std::fabs(r.reciprocal_rank_sum - sum) <= 1e-5 * std::max(1.0, sum),
           name + ": sum of 1/rank " + std::to_string(r.reciprocal_rank_sum) + ", the reference " + std::to_string(sum));
}

Tensor Matrix(const json& c, const char* rows, const char* values, const char* not_a_number) {
    std::vector<float> v = Floats(c.at(values));
    const size_t features = c.at("features");
    const int nan_row = c.at(not_a_number);
    if (nan_row >= 0) v.at(static_cast<size_t>(nan_row) * features) = std::numeric_limits<float>::quiet_NaN();
    return FloatTensor({c.at(rows).get<size_t>(), features}, v);
}

void CheckCase(const json& c) {
    const std::string name = c.at("name");
    const Tensor rows = Matrix(c, "rows", "row_values", "nan_row");
    const Tensor candidates = Matrix(c, "candidates", "candidate_values", "nan_candidate");
    const std::vector<int64_t> row_items = c.at("row_items").get<std::vector<int64_t>>();
    const std::vector<int64_t> candidate_items = c.at("candidate_items").get<std::vector<int64_t>>();
    RowSearchSettings settings;
    settings.leave_out_self = c.at("leave_out_self");
    settings.ks = c.at("ks").get<std::vector<size_t>>();
    settings.ks.push_back(kAny);
    const size_t one_block = settings.block_scores;
    for (const char* by : {"dot", "distance"}) {
        settings.score = ScoreOf(by);
        for (const size_t rows_at_once : {size_t{0}, size_t{1}, size_t{3}}) {
            settings.block_scores = rows_at_once == 0 ? one_block : rows_at_once * candidate_items.size();
            Compare(name + ", " + by + (rows_at_once == 0 ? "" : ", rows at once: " + std::to_string(rows_at_once)),
                    SearchRows(rows, candidates, Items(row_items), Items(candidate_items), settings), c.at(by),
                    row_items.size());
        }
        // Item numbers of another type and shape are the same items.
        settings.block_scores = one_block;
        const std::vector<int32_t> narrow_rows(row_items.begin(), row_items.end());
        const std::vector<int32_t> narrow_candidates(candidate_items.begin(), candidate_items.end());
        const RowSearchResult narrow =
            SearchRows(rows, candidates, Tensor({narrow_rows.size(), 1}, narrow_rows.data(), DataType::Int32),
                       Tensor({narrow_candidates.size(), 1}, narrow_candidates.data(), DataType::Int32), settings);
        Compare(name + ", " + by + ", Int32 [N, 1] items", narrow, c.at(by), row_items.size());
    }

    // Retrieval Metrics is this search by distance, a row left out of its own.
    if (!settings.leave_out_self) return;
    const size_t n = row_items.size();
    const json& expected = c.at("distance");
    for (size_t i = 0; i + 1 < settings.ks.size(); ++i) {
        const size_t k = settings.ks[i];
        const auto close = [&](const char* what, double actual, double wanted) {
            Expect(std::fabs(actual - wanted) <= 1e-6, name + ", Retrieval Metrics at " + std::to_string(k) + ": " + what +
                                                           " " + std::to_string(actual) + ", the reference " +
                                                           std::to_string(wanted));
        };
        const cyxwiz::RetrievalMetricResult r = cyxwiz::ComputeRetrievalMetrics(rows, Items(row_items), k);
        const double total = static_cast<double>(n);
        Expect(r.query_count == n && r.k == std::min(k, n - 1), name + ", Retrieval Metrics: rows and k");
        close("recall", r.recall_at_k, expected.at("found").at(i).get<double>() / total);
        close("nearest match", r.nearest_neighbor_class_agreement, expected.at("found").at(0).get<double>() / total);
        close("mean 1/rank", r.mean_reciprocal_rank, expected.at("reciprocal_rank_sum").get<double>() / total);
    }
}

// Two sides of `rows` rows around the points of their items, made as the
// generator makes them.
void CheckLarge(const json& c) {
    const size_t rows = c.at("rows"), features = c.at("features"), items = c.at("items");
    const std::vector<float> centres = Drawn(items * features, c.at("centre_seed"));
    std::vector<int64_t> ids(rows);
    for (size_t row = 0; row < rows; ++row) ids[row] = static_cast<int64_t>(row % items);
    const auto side = [&](uint32_t seed) {
        std::vector<float> values = Drawn(rows * features, seed);
        for (size_t row = 0; row < rows; ++row)
            for (size_t f = 0; f < features; ++f) values[row * features + f] += centres[(row % items) * features + f];
        return FloatTensor({rows, features}, values);
    };
    const Tensor left = side(c.at("row_seed")), right = side(c.at("candidate_seed")), of = Items(ids);
    RowSearchSettings settings;
    settings.ks = c.at("ks").get<std::vector<size_t>>();
    settings.ks.push_back(kAny);
    const auto held = [] {
        size_t bytes = 0, buffers = 0, in_use = 0, buffers_in_use = 0;
        af::deviceMemInfo(&bytes, &buffers, &in_use, &buffers_in_use);
        return bytes;
    };
    for (const char* by : {"dot", "distance"}) {
        settings.score = ScoreOf(by);
        settings.block_scores = size_t{1} << 17;
        SearchRows(left, right, of, of, settings);  // both sides are on the device from here on
        af::sync();
        af::deviceGC();
        const size_t before = held();
        Compare(std::string("3000 rows, ") + by + ", small blocks", SearchRows(left, right, of, of, settings), c.at(by),
                rows);
        // ArrayFire keeps the memory it took, so this is about the most it held at once.
        const size_t more = std::max(held(), before) - before;
        std::printf("  %-40s %zu MB more held by ArrayFire\n", "memory", more >> 20);
        Expect(more < rows * rows * sizeof(float) / 2, "small blocks need less than half of all scores at once");
        settings.block_scores = RowSearchSettings{}.block_scores;
        Compare(std::string("3000 rows, ") + by, SearchRows(left, right, of, of, settings), c.at(by), rows);
    }
}

void CheckRefusals() {
    std::cout << "Refusals\n";
    const auto search = [](const Tensor& rows, const Tensor& candidates, const Tensor& row_items,
                           const Tensor& candidate_items, std::vector<size_t> ks, bool leave_out_self = false) {
        return [=]() -> af::array {
            RowSearchSettings settings;
            settings.ks = ks;
            settings.leave_out_self = leave_out_self;
            SearchRows(rows, candidates, row_items, candidate_items, settings);
            return af::array();
        };
    };
    const Tensor three = FloatTensor({3, 2}, {1.0f, 0.0f, 0.5f, 1.0f, -1.0f, 0.3f});
    const Tensor two = FloatTensor({2, 2}, {1.0f, 0.0f, 0.5f, 1.0f}), wide = FloatTensor({2, 3}, std::vector<float>(6, 1.0f));
    const Tensor three_items = Items({1, 2, 3}), two_items = Items({1, 2});
    Refused("rows of another length", "as many numbers in a row", search(three, wide, three_items, two_items, {1}));
    Refused("item numbers as rows", "Float32 rows and candidates", search(three_items, three, three_items, three_items, {1}));
    Refused("items of another count", "one for each row", search(three, two, three_items, three_items, {1}));
    const std::vector<int32_t> narrow = {1, 2};
    Refused("items of two types", "of one type",
            search(three, two, three_items, Tensor({2}, narrow.data(), DataType::Int32), {1}));
    Refused("Float32 items", "of one type", search(two, two, FloatTensor({2}, {1.0f, 2.0f}), FloatTensor({2}, {1.0f, 2.0f}), {1}));
    Refused("no k", "one k or more", search(three, two, three_items, two_items, {}));
    Refused("k = 0", "none of them 0", search(three, two, three_items, two_items, {1, 0}));
    Refused("itself left out of other rows", "needs its rows as the candidates",
            search(three, two, three_items, two_items, {1}, true));
}

}  // namespace

int main() {
    return Main("test_oracle_row_search", CYXWIZ_ROW_SEARCH_FIXTURE, [](const json& fixture) {
        std::cout << "Small cases\n";
        for (const json& c : fixture.at("cases")) CheckCase(c);
        std::cout << "9 M scores\n";
        CheckLarge(fixture.at("large"));
        CheckRefusals();
    });
}
