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
// And the mean recall of matching pairs (core/pair_recall_collector.h), which
// reads the search both ways: its six recalls and its chance over the whole part,
// given in batches of any size with a short last one, are the reference's; the
// same numbers in every row score what luck gives; one row, or rows that are all
// one item, have no value and say why; a NaN is never found.
//
// The sum of 1 / rank is a float32 sum: 1e-5 of it.

#include "sound_tensors.h"

#include "core/metric_learning_metrics.h"
#include "core/pair_recall_collector.h"

#include <set>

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
        const std::vector<int32_t> narrow_rows = c.at("row_items"), narrow_candidates = c.at("candidate_items");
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

// The two sides of a case's samples as a Paired Embeddings gives them, [B, 2, K]
// a batch of `size` rows, the last with what is left.
cyxwiz::PairRecallCollector Collected(const std::vector<float>& a, const std::vector<float>& b, size_t rows, size_t size) {
    const size_t features = a.size() / rows;
    cyxwiz::PairRecallCollector out;
    for (size_t first = 0; first < rows; first += size) {
        const size_t count = std::min(size, rows - first);
        std::vector<float> pairs;
        std::vector<int64_t> ids;
        for (size_t row = first; row < first + count; ++row) {
            for (const auto* side : {&a, &b})
                pairs.insert(pairs.end(), side->begin() + static_cast<std::ptrdiff_t>(row * features),
                             side->begin() + static_cast<std::ptrdiff_t>((row + 1) * features));
            ids.push_back(static_cast<int64_t>(100 + row));
        }
        out.Add(FloatTensor({count, 2, features}, pairs), ids);
    }
    return out;
}

void CheckPairs(const json& c) {
    if (!c.contains("pairs")) return;
    const std::string name = c.at("name").get<std::string>() + ", mean recall";
    const size_t rows = c.at("rows"), features = c.at("features");
    std::vector<float> a = Floats(c.at("row_values")), b = Floats(c.at("candidate_values"));
    const int nan_a = c.at("nan_row"), nan_b = c.at("nan_candidate");
    if (nan_a >= 0) a.at(static_cast<size_t>(nan_a) * features) = std::numeric_limits<float>::quiet_NaN();
    if (nan_b >= 0) b.at(static_cast<size_t>(nan_b) * features) = std::numeric_limits<float>::quiet_NaN();
    const std::vector<int32_t> items = c.at("row_items").get<std::vector<int32_t>>();
    const std::set<int32_t> different(items.begin(), items.end());
    const std::vector<size_t> found[2] = {c.at("dot").at("found").get<std::vector<size_t>>(),
                                          c.at("pairs").at("back").get<std::vector<size_t>>()};
    const std::vector<double> chance = c.at("pairs").at("chance").get<std::vector<double>>();
    const auto equal_to = [](double actual, double wanted) { return std::fabs(actual - wanted) <= 1e-12; };
    // Seven at a time leaves a short last batch in every case of more rows.
    for (const size_t size : {rows, size_t{7}, size_t{1}}) {
        const std::string at = name + ", batches of " + std::to_string(size);
        auto pairs = Collected(a, b, rows, size);
        Expect(pairs.Rows() == rows && pairs.KeptRows() == rows && pairs.RowIds().size() == rows &&
                   pairs.RowIds().back() == static_cast<int64_t>(99 + rows),
               at + ": every row is kept, with its number");
        const cyxwiz::RunMeasureValue value = pairs.Value(items, {"text", "audio"});
        std::printf("  %-40s %s %s\n", at.c_str(), value.text.c_str(), value.note.c_str());
        Expect(value.Count("rows") == rows && value.Count("items") == different.size(), at + ": rows and items");
        if (different.size() < 2) {
            Expect(!value.value && value.text.empty() && !value.note.empty() && !value.Figure("chance"),
                   at + ": nothing to find, so no value, and why");
            continue;
        }
        double sum = 0.0, luck = 0.0;
        for (size_t k = 0; k < cyxwiz::PairRecallCollector::kFirstRows.size(); ++k) {
            const std::string first = std::to_string(cyxwiz::PairRecallCollector::kFirstRows[k]);
            Expect(c.at("ks").at(k).get<size_t>() == cyxwiz::PairRecallCollector::kFirstRows[k], at + ": the case's ks");
            luck += chance.at(k) / 3.0;
            for (const size_t way : {size_t{0}, size_t{1}}) {
                const double wanted = static_cast<double>(found[way].at(k)) / static_cast<double>(rows);
                sum += wanted / 6.0;
                const auto* figure = value.Figure((way == 0 ? "a_to_b_at_" : "b_to_a_at_") + first);
                Expect(figure && figure->value == wanted, at + ": recall@" + first + (way == 0 ? " from A " : " from B ") +
                                                             (figure ? std::to_string(figure->value) : "missing") +
                                                             ", the reference " + std::to_string(wanted));
                Expect(figure && figure->name == (way == 0 ? "text -> audio, recall@" : "audio -> text, recall@") + first,
                       at + ": its name");
            }
        }
        const auto* guess = value.Figure("chance");
        Expect(value.value && equal_to(*value.value, sum), at + ": the mean of the six");
        Expect(guess && equal_to(guess->value, luck), at + ": chance " + (guess ? std::to_string(guess->value) : "missing") +
                                                      ", the reference " + std::to_string(luck));
        const std::string kind = c.at("name");
        if (kind.rfind("constant", 0) == 0)
            Expect(value.value && guess && equal_to(*value.value, guess->value), at + ": the same numbers in every row score chance");
        const bool has_nan = nan_a >= 0 || nan_b >= 0;
        Expect((value.note.find("NaN") != std::string::npos) == has_nan, at + ": a NaN is said, and only then");
        Expect((value.note.find("is always 100 %") != std::string::npos) == (rows <= 10), at + ": so are too few rows");
    }
}

void CheckPairsWithoutAnswer() {
    std::cout << "Mean recall: nothing to find, and what it refuses\n";
    const std::vector<float> a = {1.0f, 0.0f, 0.5f, 1.0f, -1.0f, 0.3f}, b = {0.0f, 1.0f, 1.0f, 0.5f, 0.3f, -1.0f};
    auto pairs = Collected(a, b, 3, 2);
    const auto same = pairs.Value({7, 7, 7}, {"A", "B"});
    Expect(!same.value && same.note.find("the same item") != std::string::npos && same.Count("rows") == 3 &&
               same.Count("items") == 1,
           "rows that are all one item have no recall: " + same.note);
    const auto none = cyxwiz::PairRecallCollector().Value({}, {"A", "B"});
    Expect(!none.value && !none.note.empty() && none.Count("rows") == 0, "no rows have none: " + none.note);
    const auto refused = [](const char* what, auto&& run) {
        std::string said;
        try {
            run();
        } catch (const std::exception& e) {
            said = e.what();
        }
        Expect(!said.empty(), std::string(what) + " is refused: " + said);
    };
    refused("an item for each of two rows of three", [&] { (void)pairs.Value({1, 2}, {"A", "B"}); });
    refused("reading them twice", [&] {
        (void)pairs.Value({1, 2, 3}, {"A", "B"});
        (void)pairs.Value({1, 2, 3}, {"A", "B"});
    });
    refused("a batch that is not two rows a sample", [] {
        cyxwiz::PairRecallCollector().Add(FloatTensor({2, 3, 1}, std::vector<float>(6, 1.0f)), {0, 1});
    });
    refused("a batch with more numbers than the one before", [&] {
        auto more = Collected(a, b, 3, 2);
        more.Add(FloatTensor({1, 2, 3}, std::vector<float>(6, 1.0f)), {3});
    });

    // More rows than it keeps: the first of them are searched, and it says so.
    constexpr size_t kept = cyxwiz::PairRecallCollector::kMostRows;
    cyxwiz::PairRecallCollector many;
    many.Add(FloatTensor({kept - 1, 2, 1}, std::vector<float>(2 * (kept - 1), 1.0f)), std::vector<int64_t>(kept - 1, 0));
    for (int batch = 0; batch < 2; ++batch) many.Add(FloatTensor({3, 2, 1}, std::vector<float>(6, 1.0f)), {1, 2, 3});
    Expect(many.Rows() == kept + 5 && many.KeptRows() == kept && many.RowIds().size() == kept && many.RowIds().back() == 1,
           "of " + std::to_string(many.Rows()) + " rows " + std::to_string(many.KeptRows()) + " are kept");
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
        std::cout << "Mean recall\n";
        for (const json& c : fixture.at("cases")) CheckPairs(c);
        CheckPairsWithoutAnswer();
        std::cout << "9 M scores\n";
        CheckLarge(fixture.at("large"));
        CheckRefusals();
    });
}
