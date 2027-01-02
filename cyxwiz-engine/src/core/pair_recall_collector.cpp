#include "pair_recall_collector.h"

#include "algorithms/arrayfire_host_values.h"  // DeviceError
#include "algorithms/pair_sides.h"
#include "count_text.h"
#include "metric_learning_metrics.h"

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

std::string RowsText(size_t rows) { return CountText(rows) + (rows == 1 ? " row" : " rows"); }

// The chance that one of the `right` right answers is among k of n rows drawn
// blindly.
double ChanceOf(size_t n, size_t right, size_t k) {
    double missed = 1.0;
    for (size_t drawn = 0; drawn < std::min(k, n); ++drawn) {
        if (n - right <= drawn) return 1.0;  // no wrong row is left to draw
        missed *= static_cast<double>(n - right - drawn) / static_cast<double>(n - drawn);
    }
    return 1.0 - missed;
}

void AddSentence(std::string& text, const std::string& sentence) { text += (text.empty() ? "" : " ") + sentence; }

}  // namespace

RunMeasure MeanRecallMeasure() {
    RunMeasure m;
    m.key = kMeanRecallKey;
    m.name = "Mean recall";
    m.task = "matching_pairs";
    m.unit = "%";
    m.scale = 100.0;
    m.decimals = 1;
    // The Train rows come from other weights at each step, and their part is
    // larger: their recall would not compare with Validation's.
    m.has_train_value = false;
    m.chart_title = "Mean recall (%)";
    const std::string what = "how often a row of one side has its own item among the first 1, 5 and 10 rows of the "
                             "other, both ways, on average. 100 % is perfect; what luck gives stands beside it, and it "
                             "is more the fewer rows there are.";
    m.val_what = "The mean recall of the Validation rows";
    m.val_about = what;
    m.test_about = "The mean recall: " + what;
    m.none_card = "nothing to find";
    m.none_test = "nothing to find";
    m.none_header = "(nothing to find)";
    m.none_log = "none";
    return m;
}

void PairRecallCollector::Add(const Tensor& pairs, const std::vector<int64_t>& row_ids) {
    const std::vector<size_t>& shape = pairs.Shape();
    if (pairs.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[1] != 2 ||
        (!batches_.empty() && batches_.front().Shape()[2] != shape[2])) {
        throw std::runtime_error("The mean recall reads the two sides of a Paired Embeddings, float32 [rows, 2, "
                                 "numbers], the same numbers in every batch");
    }
    const size_t rows = shape[0], kept = std::min(rows, kMostRows - kept_);
    rows_ += rows;
    if (kept == 0) return;
    try {
        af::array sides = pairs.GetSemanticArray();
        if (kept < rows) sides = sides(af::seq(0.0, static_cast<double>(kept - 1)), af::span, af::span);
        sides.eval();
        batches_.push_back(Tensor::FromSemanticArray(sides, {kept, 2, shape[2]}));
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PairRecallCollector::Add", e));
    }
    kept_ += kept;
    rows_known_ = rows_known_ && row_ids.size() == rows;
    if (rows_known_) row_ids_.insert(row_ids_.end(), row_ids.begin(), row_ids.begin() + static_cast<std::ptrdiff_t>(kept));
    else row_ids_.clear();
}

RunMeasureValue PairRecallCollector::Value(const std::vector<int32_t>& items, const std::array<std::string, 2>& sides,
                                           std::string note) {
    if (items.size() != kept_)
        throw std::invalid_argument("the mean recall of " + RowsText(kept_) + " needs an item for each, got " +
                                    std::to_string(items.size()));
    const RunMeasure measure = MeanRecallMeasure();
    RunMeasureValue out;
    const auto figure = [&out](std::string key, double value, std::string name, std::string text, std::string detail,
                               bool in_table = false) {
        out.figures.push_back({std::move(key), value, std::move(name), std::move(text), std::move(detail), in_table});
    };
    std::unordered_map<int32_t, size_t> rows_of;
    for (const int32_t item : items) ++rows_of[item];
    const size_t n = kept_, different = rows_of.size();
    const auto add_counts = [&] {
        figure("rows", static_cast<double>(n), "Rows", CountText(n), "searched among each other");
        figure("items", static_cast<double>(different), "Different items", CountText(different), "of these rows");
    };
    const std::string left_out =
        rows_ > n ? "Only the first " + CountText(n) + " of " + CountText(rows_) + " rows are compared." : std::string();
    if (different < 2) {
        if (!left_out.empty()) AddSentence(note, left_out);
        AddSentence(note, n == 0   ? "There is no row."
                          : n == 1 ? "One row has no other to be found among."
                                   : "All " + RowsText(n) + " are the same item, so every answer is right.");
        out.note = std::move(note);
        add_counts();
        return out;
    }

    if (batches_.empty()) throw std::logic_error("the mean recall of these rows was read before");
    // One array a side for all rows, each batch copied into its place: linear in
    // the rows. The scale is in A's numbers, so the scores are the products.
    std::array<Tensor, 2> all;
    try {
        const size_t numbers = batches_.front().Shape()[2];
        for (int side = 0; side < 2; ++side) {
            af::array rows = af::constant(0.0f, static_cast<dim_t>(n), static_cast<dim_t>(numbers), f32);
            size_t at = 0;
            for (const Tensor& batch : batches_) {
                const size_t end = at + batch.Shape()[0];
                rows(af::seq(static_cast<double>(at), static_cast<double>(end - 1)), af::span) =
                    PairSide(batch.GetSemanticArray(), side);
                at = end;
            }
            rows.eval();
            all[static_cast<size_t>(side)] = Tensor::FromSemanticArray(rows, {n, numbers});
        }
        batches_.clear();  // `all` holds their numbers now
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("PairRecallCollector::Value", e));
    }
    const Tensor of({n}, items.data(), DataType::Int32);
    RowSearchSettings settings;
    settings.ks.assign(kFirstRows.begin(), kFirstRows.end());
    settings.ks.push_back(n);  // the rows with an answer at all: every row, but for a NaN
    const std::array<RowSearchResult, 2> searches{SearchRows(all[0], all[1], of, of, settings),
                                                  SearchRows(all[1], all[0], of, of, settings)};

    std::array<double, kFirstRows.size()> chance{};
    for (const auto& [item, rows] : rows_of)
        for (size_t k = 0; k < chance.size(); ++k)
            chance[k] += static_cast<double>(rows) * ChanceOf(n, rows, kFirstRows[k]) / static_cast<double>(n);

    auto table = std::make_shared<RunMeasureTable>();
    table->title = "Recall";
    table->row_title = "Its own partner is among the";
    table->chance.name = "Chance";
    for (size_t k = 0; k < kFirstRows.size(); ++k) {
        table->columns.push_back("first " + std::to_string(kFirstRows[k]));
        table->chance.cells.push_back(MeasureText(measure, chance[k]));
    }
    size_t found = 0;
    add_counts();
    for (size_t way = 0; way < 2; ++way) {
        const std::string name = sides[way] + " -> " + sides[1 - way];
        const std::string key = way == 0 ? "a_to_b_at_" : "b_to_a_at_";
        RunMeasureTable::Row& row = table->rows.emplace_back();
        row.name = sides[way] + " \xE2\x86\x92 " + sides[1 - way];  // for the screens; the log and the CSV keep "->"
        std::string ranks, recalls;
        for (size_t k = 0; k < kFirstRows.size(); ++k) {
            const double recall = static_cast<double>(searches[way].found[k]) / static_cast<double>(n);
            const std::string first = std::to_string(kFirstRows[k]), text = MeasureText(measure, recall);
            found += searches[way].found[k];
            figure(key + first, recall, name + ", recall@" + first, text, "chance " + MeasureText(measure, chance[k]), true);
            row.cells.push_back(text);
            ranks += (k == 0 ? "" : "/") + first;
            recalls += (k == 0 ? "" : " / ") + text;
        }
        out.log_extra += ", " + name + " recall@" + ranks + "=" + recalls;
    }
    const double cells = static_cast<double>(2 * kFirstRows.size() * n);
    double luck = 0.0;
    for (const double value : chance) luck += value / static_cast<double>(chance.size());
    out.value = static_cast<double>(found) / cells;
    out.text = MeasureText(measure, *out.value) + " (" + RowsText(n) + ", chance " + MeasureText(measure, luck) + ")";
    out.detail = RowsText(n) + ", chance " + MeasureText(measure, luck);
    figure("chance", luck, "Chance", MeasureText(measure, luck), "the mean recall of a guess");
    table->chance_value = luck;
    table->about = RowsText(n) + ", " + CountText(different) + " different items. The mean of the six is the mean recall, " + MeasureText(measure, *out.value);
    table->warning = left_out;
    out.table = std::move(table);

    if (n <= kFirstRows.back())
        AddSentence(note, "Recall@" + std::to_string(kFirstRows.back()) + " of " + RowsText(n) + " is always 100 %.");
    if (searches[0].found.back() < n || searches[1].found.back() < n)
        AddSentence(note, "Some rows of the model are not numbers (NaN): they count as not found.");
    if (!note.empty()) out.note = measure.test_about + " " + note;
    return out;
}

}  // namespace cyxwiz
