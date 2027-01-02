#pragma once

#include <arrow/api.h>
#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include <spdlog/spdlog.h>

#include "cyxwiz/portable_random.h"
#include "datasets/class_order.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kSplitPartitionColumn = "__partition__";

struct SplitPartitionOptions {
    std::string label_column;
    float train_split = 0.8f;
    float val_split = 0.1f;
    float test_split = 0.1f;
    bool shuffle = true;
    uint32_t seed = 42;
    bool stratified = false;
    std::string log_context = "SplitPartitioning";
    // Stratified with a continuous target: by its quantile bins
    // (QuantileBins), not by its values.
    bool quantile_bins = false;
    // Stratified by this column's classes instead of the label's: a
    // time-to-event target's event column, so each part keeps its share of
    // events (owner D7, TOFIX272). Empty: the label. A row with no value
    // there (empty, or NaN) is a class of its own, as in the folds' strata
    // (StrataOfColumn): the split spreads those rows over the parts like any
    // class, and a step after the source (a fill, a row filter) or the
    // time-to-event check decides about them (TOFIX272 272.3).
    std::string stratify_column = {};
    // The parts are made of whole classes of label_column (the Data Split's
    // Parts are made of: Whole classes): a class is in one part only, by
    // AssignGroupParts, and `stratified` has no say.
    bool whole_classes = false;
    // The rows of a source marked before the data steps run (the pipeline's
    // marking, a cross-validation's folds; SplitOptionsOf): a row with no
    // label (an empty cell, NaN) is a group of its own too, a class or the
    // bin after the target's quantile bins, because a step after the source
    // (a Row Filter, a Missing Value) may drop or fill it, and training
    // refuses a missing label that is left (missing_values.h). Off, as for
    // training's own split of the steps' table: a missing label is refused,
    // naming the column.
    bool missing_is_group = false;
    // The rows of one value of this column stay in one part (a speaker, a
    // session), by AssignGroupParts, and `stratified` has no say. A row without
    // a value is refused. Empty: none.
    std::string group_column = {};
};

// Stratified with a continuous target (owner Q19, TOFIX242 2.4d): the rows
// are grouped by quantile bins of the target, each bin split on its own, so
// every part keeps the target's spread. The fixed rule, the same for a table
// in memory, on disk and a sparse set: 10 bins of about equal rows (one per
// 10 rows when there are fewer than 100 rows, at least one); the edges are
// the target's quantiles over the training rows, read from every k-th row
// (k = rows / 1,000,000 rounded up, so at most 1,000,000 values are sorted).
// A value equal to an edge goes to the upper bin.
class QuantileBins {
public:
    static constexpr size_t kMaxBins = 10;
    static constexpr size_t kRowsPerBin = 10;
    static constexpr size_t kMaxSampledRows = 1000000;

    // Rows r with r % SampleStride(rows) == 0 give the edges.
    static size_t SampleStride(size_t rows) {
        return rows <= kMaxSampledRows ? 1 : (rows + kMaxSampledRows - 1) / kMaxSampledRows;
    }
    // The bins of `rows` rows from the sampled values (any order).
    static QuantileBins FromSample(std::vector<double> sample, size_t rows) {
        QuantileBins bins;
        bins.count_ = std::clamp<size_t>(rows / kRowsPerBin, 1, kMaxBins);
        std::sort(sample.begin(), sample.end());
        for (size_t k = 1; k < bins.count_ && !sample.empty(); ++k)
            bins.edges_.push_back(sample[k * sample.size() / bins.count_]);
        return bins;
    }
    size_t Count() const { return count_; }
    uint32_t BinOf(double value) const {
        return static_cast<uint32_t>(std::upper_bound(edges_.begin(), edges_.end(), value) - edges_.begin());
    }

private:
    size_t count_ = 1;
    std::vector<double> edges_;
};

namespace split_partition_detail {

struct NormalizedSplit {
    float train = 0.8f;
    float val = 0.1f;
    float test = 0.1f;
};

inline NormalizedSplit Normalize(float train, float val, float test) {
    float split_sum = train + val + test;
    if (!(split_sum > 0.0f)) {
        return {};
    }
    return {train / split_sum, val / split_sum, test / split_sum};
}

// The train / validation / test counts of each class. The totals are the
// shares of all rows rounded by largest remainder, and each class is within
// one row of its own exact shares: every class takes the floor of its shares,
// then the rows left over go, largest fraction first, to the parts still short
// of their totals (TOFIX223 0.18: each class once took the floor of its shares
// and gave every remainder to Test, so 100 classes of 5 rows split
// 400 / 0 / 100 at 0.8 / 0.1 / 0.1 instead of 400 / 50 / 50). One class (an
// unstratified split) is the largest-remainder split of its rows. Train gets
// at least one row when it has a share; a 0 / 0 / 1 split keeps every row in
// its part. Leftover rows with equal fractions (classes of the same size) go
// in an order drawn from `seed`, so which classes have no Validation or Test
// row follows the seed, not the classes' order in the labels.
inline std::vector<std::array<uint64_t, 3>> CountsPerClass(const std::vector<uint64_t>& class_rows,
                                                           const NormalizedSplit& split, uint32_t seed = 0) {
    const double share[3] = {split.train, split.val, split.test};
    uint64_t total = 0;
    for (const uint64_t rows : class_rows) total += rows;

    // Each part's total, by largest remainder (ties: train, then validation).
    std::array<uint64_t, 3> target{};
    {
        std::array<double, 3> fraction{};
        uint64_t assigned = 0;
        for (size_t p = 0; p < 3; ++p) {
            const double exact = static_cast<double>(total) * share[p];
            target[p] = static_cast<uint64_t>(exact);
            fraction[p] = exact - static_cast<double>(target[p]);
            assigned += target[p];
        }
        std::array<size_t, 3> order{0, 1, 2};
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return fraction[a] > fraction[b]; });
        for (size_t i = 0; assigned < total; ++i, ++assigned) ++target[order[i % 3]];
        if (total > 0 && target[0] == 0 && share[0] > 0.0) {
            const size_t from = target[1] >= target[2] ? 1 : 2;
            --target[from];
            target[0] = 1;
        }
    }

    // Each class's floors, then its leftover rows.
    std::vector<std::array<uint64_t, 3>> counts(class_rows.size(), std::array<uint64_t, 3>{0, 0, 0});
    std::vector<uint64_t> left(class_rows.size(), 0);
    std::array<int64_t, 3> need{static_cast<int64_t>(target[0]), static_cast<int64_t>(target[1]),
                                static_cast<int64_t>(target[2])};
    struct Remainder {
        double fraction;
        size_t cls;
        size_t part;
    };
    std::vector<Remainder> remainders;
    remainders.reserve(class_rows.size() * 3);
    for (size_t c = 0; c < class_rows.size(); ++c) {
        uint64_t floors = 0;
        for (size_t p = 0; p < 3; ++p) {
            const double exact = static_cast<double>(class_rows[c]) * share[p];
            counts[c][p] = static_cast<uint64_t>(exact);
            floors += counts[c][p];
            need[p] -= static_cast<int64_t>(counts[c][p]);
            remainders.push_back({exact - static_cast<double>(counts[c][p]), c, p});
        }
        left[c] = class_rows[c] - floors;
    }
    // A portable seeded order of the classes (SplitMix64), for ties.
    const auto tie_key = [seed](size_t cls) {
        uint64_t z = (static_cast<uint64_t>(seed) << 32) + static_cast<uint64_t>(cls) + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    std::stable_sort(remainders.begin(), remainders.end(), [&](const Remainder& a, const Remainder& b) {
        if (a.fraction != b.fraction) return a.fraction > b.fraction;
        if (a.cls != b.cls) return tie_key(a.cls) < tie_key(b.cls);
        return false;
    });
    for (const auto& r : remainders) {
        if (left[r.cls] > 0 && need[r.part] > 0) {
            ++counts[r.cls][r.part];
            --left[r.cls];
            --need[r.part];
        }
    }
    // Rows the parts' needs could not place (rounding at a handful of rows):
    // the part that is shortest of its total takes them.
    for (size_t c = 0; c < class_rows.size(); ++c) {
        while (left[c] > 0) {
            const size_t p = static_cast<size_t>(std::max_element(need.begin(), need.end()) - need.begin());
            ++counts[c][p];
            --left[c];
            --need[p];
        }
    }
    // Train with a share and no row (a handful of rows with a small Train
    // share, where the class floors outweighed the Train total): one row of
    // the class with the most Validation or Test rows moves to Train.
    if (total > 0 && share[0] > 0.0) {
        uint64_t train_rows = 0;
        for (const auto& c : counts) train_rows += c[0];
        if (train_rows == 0) {
            size_t best_cls = 0, best_part = 0;
            uint64_t best = 0;
            for (size_t c = 0; c < counts.size(); ++c)
                for (size_t p = 1; p < 3; ++p)
                    if (counts[c][p] > best) {
                        best = counts[c][p];
                        best_cls = c;
                        best_part = p;
                    }
            if (best > 0) {
                --counts[best_cls][best_part];
                ++counts[best_cls][0];
            }
        }
    }
    return counts;
}

// The refusal of a missing value in a stratified split's column, naming it.
inline arrow::Status MissingLabelStatus(const std::string& column, bool not_a_number) {
    return not_a_number ? arrow::Status::Invalid("stratified split requires labels that are numbers, not NaN: the column '" +
                                                 column + "' holds NaN")
                        : arrow::Status::Invalid("stratified split requires non-null labels: the column '" + column +
                                                 "' has an empty cell");
}

// `missing`: when given, a missing value (empty, or NaN in a float column)
// is noted there (1, label 0) instead of refused; every other row notes 0.
template <typename ArrayType>
arrow::Status AppendNumericLabels(const std::shared_ptr<arrow::Array>& chunk, const std::string& column,
                                  std::vector<int64_t>& labels, std::vector<char>* missing) {
    auto typed = std::static_pointer_cast<ArrayType>(chunk);
    for (int64_t i = 0; i < typed->length(); ++i) {
        using Value = std::decay_t<decltype(typed->Value(i))>;
        bool not_a_number = false;
        if constexpr (std::is_floating_point_v<Value>) not_a_number = !typed->IsNull(i) && std::isnan(typed->Value(i));
        if (typed->IsNull(i) || not_a_number) {
            if (!missing) return MissingLabelStatus(column, not_a_number);
            labels.push_back(0);
            missing->push_back(1);
            continue;
        }
        if (missing) missing->push_back(0);
        if constexpr (std::is_floating_point_v<Value>) {
            // A NaN has no class (above); casting it is undefined.
            const double value = static_cast<double>(typed->Value(i));
            labels.push_back(value >= -9.2e18 && value <= 9.2e18 ? static_cast<int64_t>(value) : -1);
        } else {
            labels.push_back(static_cast<int64_t>(typed->Value(i)));
        }
    }
    return arrow::Status::OK();
}

// `missing`: see AppendNumericLabels.
inline arrow::Result<std::vector<int64_t>> ReadLabels(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& label_column, std::vector<char>* missing = nullptr) {

    if (label_column.empty()) {
        return arrow::Status::Invalid(
            "stratified split requires an explicit label column");
    }
    auto column = table->GetColumnByName(label_column);
    if (!column || column->num_chunks() == 0) {
        return arrow::Status::Invalid(
            "stratified split label column '" + label_column + "' was not found");
    }

    std::vector<int64_t> labels;
    labels.reserve(static_cast<size_t>(table->num_rows()));
    for (int c = 0; c < column->num_chunks(); ++c) {
        auto chunk = column->chunk(c);
        switch (chunk->type_id()) {
            case arrow::Type::INT8:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::Int8Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::INT16:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::Int16Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::INT32:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::Int32Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::INT64:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::Int64Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::UINT8:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::UInt8Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::UINT16:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::UInt16Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::UINT32:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::UInt32Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::UINT64:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::UInt64Array>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::FLOAT:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::FloatArray>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::DOUBLE:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::DoubleArray>(chunk, label_column, labels, missing));
                break;
            case arrow::Type::BOOL:
                ARROW_RETURN_NOT_OK(
                    AppendNumericLabels<arrow::BooleanArray>(chunk, label_column, labels, missing));
                break;
            default:
                return arrow::Status::Invalid(
                    "stratified split label column '" + label_column +
                    "' has unsupported type " + chunk->type()->ToString());
        }
    }
    return labels;
}

// `method`: the rule that assigned the rows, kept with the column (also by a
// step that carries it on, as a tokenizer does). Null: not said.
inline arrow::Result<std::shared_ptr<arrow::Table>> AppendPartitionColumn(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<int8_t>& partitions, const char* method = nullptr) {

    arrow::Int8Builder builder;
    ARROW_RETURN_NOT_OK(builder.Reserve(
        static_cast<int64_t>(partitions.size())));
    for (int8_t partition : partitions) {
        ARROW_RETURN_NOT_OK(builder.Append(partition));
    }

    std::shared_ptr<arrow::Array> partition_array;
    ARROW_RETURN_NOT_OK(builder.Finish(&partition_array));

    auto out = table;
    const int existing =
        out->schema()->GetFieldIndex(kSplitPartitionColumn);
    if (existing >= 0) {
        ARROW_ASSIGN_OR_RAISE(out, out->RemoveColumn(existing));
    }

    return out->AddColumn(
        out->num_columns(),
        arrow::field(kSplitPartitionColumn, arrow::int8(), true,
                     method ? arrow::key_value_metadata({"cyxwiz.partition.method"}, {method}) : nullptr),
        std::make_shared<arrow::ChunkedArray>(partition_array));
}

} // namespace split_partition_detail

// The split rule every training path uses (TOFIX178 S0-g1): each class gets
// its share counts (CountsPerClass), and the rows, in file order, fill them by
// a draw without replacement - the same as shuffling each class and slicing,
// but one pass with a few counters, so a table on disk splits like one in
// memory. Unshuffled, each class fills Train, then Validation, then Test in
// file order. The draws are portable (a raw 64-bit Mersenne Twister and a
// rejection draw, not std::shuffle or a standard distribution, which differ
// between C++ libraries), so Windows, Linux and macOS split alike.
class SplitAssigner {
public:
    // `class_rows`: the rows of each class (one entry when not stratified).
    SplitAssigner(const std::vector<uint64_t>& class_rows, float train, float val, float test,
                  bool shuffle, uint32_t seed)
        : shuffle_(shuffle), rng_(seed) {
        remaining_ = split_partition_detail::CountsPerClass(
            class_rows, split_partition_detail::Normalize(train, val, test), seed);
    }

    // The partition (0 train, 1 validation, 2 test) of the next row, which
    // belongs to class `class_id`.
    int8_t Next(size_t class_id) {
        auto& left = remaining_.at(class_id);
        const uint64_t total = left[0] + left[1] + left[2];
        uint64_t draw = shuffle_ && total > 0 ? cyxwiz::portable::Below(rng_, total) : 0;
        int8_t partition = 0;
        while (partition < 2 && draw >= left[static_cast<size_t>(partition)]) {
            draw -= left[static_cast<size_t>(partition)];
            ++partition;
        }
        if (left[static_cast<size_t>(partition)] > 0) --left[static_cast<size_t>(partition)];
        return partition;
    }

private:
    bool shuffle_;
    std::mt19937_64 rng_;
    std::vector<std::array<uint64_t, 3>> remaining_;
};

// Each row's partition by SplitAssigner. `class_of_row` gives each row's
// class (class ids numbered from 0 in order of first appearance); empty when
// not stratified.
inline std::vector<int8_t> AssignSplitPartitions(size_t rows, const std::vector<uint32_t>& class_of_row,
                                                 float train, float val, float test, bool shuffle,
                                                 uint32_t seed) {
    std::vector<uint64_t> class_rows;
    if (class_of_row.empty()) {
        class_rows.push_back(rows);
    } else {
        for (const uint32_t c : class_of_row) {
            if (c >= class_rows.size()) class_rows.resize(c + 1, 0);
            ++class_rows[c];
        }
    }
    SplitAssigner assigner(class_rows, train, val, test, shuffle, seed);
    std::vector<int8_t> partitions(rows, 0);
    for (size_t row = 0; row < rows; ++row)
        partitions[row] = assigner.Next(class_of_row.empty() ? 0 : class_of_row[row]);
    return partitions;
}

// The split with rows kept together (TOFIX251 251.11): every row of a group
// (a speaker, a recording, a group column) lands in the same part, so nothing
// of a group is learnt from and then tested on.
//
// The rule, for the rows given in their set order:
//  1. A group is a value of `group_of_row`; a value below 0 is a group of its
//     row alone. The caller numbers the groups (an audio set by their names'
//     order), so the numbers, not the rows' order, decide a shuffled split.
//  2. Each part's row total is the unstratified split's (CountsPerClass with
//     one class: largest remainder, Train at least one row).
//  3. The groups are taken in order of their number, shuffled with the split's
//     portable draw (Fisher-Yates on std::mt19937_64(seed)); unshuffled, in
//     order of their first row.
//  4. Each group goes to the part asked for (a share above 0) whose rows are
//     furthest below its total; ties go to Train, then Validation, then Test.
//  5. While a part asked for has no group, the part holding the most groups
//     (at least two; ties: the first) gives it its smallest group (ties: the
//     one placed last).
// No stratification: whole groups cannot also keep each class's share. With
// fewer groups than parts asked for, some part stays empty (the caller refuses
// that, naming the column); a part's share of the rows can differ from the
// asked share by up to its largest group.
struct GroupedSplit {
    std::vector<int8_t> partitions;     // each row's part: 0 train, 1 validation, 2 test
    std::array<uint64_t, 3> rows{};     // rows in each part
    std::array<uint64_t, 3> groups{};   // groups in each part
    std::array<bool, 3> asked{};        // the parts with a share above 0
    size_t group_count = 0;             // the groups among the rows
};

// One group to place whole: its number (below 0: a row alone), its first row
// in the set's order, and its rows.
struct SplitGroup {
    int64_t number = -1;
    size_t first_row = 0;
    uint64_t rows = 0;
};

struct GroupParts {
    std::vector<int8_t> part_of;        // each group's part
    std::array<uint64_t, 3> rows{};     // rows in each part
    std::array<uint64_t, 3> groups{};   // groups in each part
    std::array<bool, 3> asked{};        // the parts with a share above 0
};

// The part of each group, given in order of first row: steps 2 to 5 of the
// rule above. A table on disk counts its groups first and then places its
// rows; AssignGroupedSplitPartitions does both for rows held in memory.
inline GroupParts AssignGroupParts(const std::vector<SplitGroup>& groups, float train, float val, float test,
                                   bool shuffle, uint32_t seed) {
    GroupParts out;
    uint64_t rows = 0;
    for (const SplitGroup& group : groups) rows += group.rows;
    if (rows == 0) return out;
    const auto share = split_partition_detail::Normalize(train, val, test);
    const double shares[3] = {share.train, share.val, share.test};
    for (size_t p = 0; p < 3; ++p) out.asked[p] = shares[p] > 0.0;

    std::vector<size_t> order(groups.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (shuffle) {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const bool alone_a = groups[a].number < 0, alone_b = groups[b].number < 0;
            if (alone_a != alone_b) return alone_b;
            if (!alone_a && groups[a].number != groups[b].number) return groups[a].number < groups[b].number;
            return groups[a].first_row < groups[b].first_row;
        });
        std::mt19937_64 rng(seed);
        cyxwiz::portable::Shuffle(order.begin(), order.end(), rng);
    }  // unshuffled: `groups` is already in order of each one's first row

    const auto target = split_partition_detail::CountsPerClass({rows}, share, seed).front();
    auto& part_of = out.part_of;
    part_of.assign(groups.size(), 0);
    std::vector<size_t> position_of(groups.size(), 0);
    for (size_t k = 0; k < order.size(); ++k) {
        const size_t g = order[k];
        int best = -1;
        int64_t best_deficit = 0;
        for (int p = 0; p < 3; ++p) {
            if (!out.asked[p]) continue;
            const int64_t deficit = static_cast<int64_t>(target[p]) - static_cast<int64_t>(out.rows[p]);
            if (best < 0 || deficit > best_deficit) {
                best = p;
                best_deficit = deficit;
            }
        }
        part_of[g] = static_cast<int8_t>(best);
        position_of[g] = k;
        out.rows[best] += groups[g].rows;
        ++out.groups[best];
    }

    for (;;) {
        int empty = -1;
        for (int p = 0; p < 3 && empty < 0; ++p)
            if (out.asked[p] && out.groups[p] == 0) empty = p;
        if (empty < 0) break;
        int donor = -1;
        for (int p = 0; p < 3; ++p)
            if (out.groups[p] >= 2 && (donor < 0 || out.groups[p] > out.groups[donor])) donor = p;
        if (donor < 0) break;
        size_t smallest = groups.size();
        for (size_t g = 0; g < groups.size(); ++g) {
            if (part_of[g] != donor) continue;
            if (smallest == groups.size() || groups[g].rows < groups[smallest].rows ||
                (groups[g].rows == groups[smallest].rows && position_of[g] > position_of[smallest]))
                smallest = g;
        }
        const uint64_t moved = groups[smallest].rows;
        part_of[smallest] = static_cast<int8_t>(empty);
        out.rows[donor] -= moved;
        out.rows[empty] += moved;
        --out.groups[donor];
        ++out.groups[empty];
    }
    return out;
}

inline GroupedSplit AssignGroupedSplitPartitions(const std::vector<int64_t>& group_of_row, float train,
                                                 float val, float test, bool shuffle, uint32_t seed) {
    GroupedSplit out;
    const size_t rows = group_of_row.size();
    out.partitions.assign(rows, 0);
    if (rows == 0) return out;
    std::vector<SplitGroup> groups;
    std::vector<size_t> group_index(rows);
    std::map<int64_t, size_t> index_of;
    for (size_t row = 0; row < rows; ++row) {
        const int64_t number = group_of_row[row];
        size_t g = groups.size();
        if (number >= 0) g = index_of.emplace(number, groups.size()).first->second;
        if (g == groups.size()) groups.push_back({number < 0 ? -1 : number, row, 0});
        ++groups[g].rows;
        group_index[row] = g;
    }
    const GroupParts parts = AssignGroupParts(groups, train, val, test, shuffle, seed);
    out.rows = parts.rows;
    out.groups = parts.groups;
    out.asked = parts.asked;
    out.group_count = groups.size();
    for (size_t row = 0; row < rows; ++row) out.partitions[row] = parts.part_of[group_index[row]];
    return out;
}

// Why whole classes cannot fill the parts asked for (each needs one class at
// least); empty when they can. `source`: the label column or the data set, as
// the message names it.
inline std::string WholeClassesRefusal(size_t classes, const std::array<bool, 3>& asked, const std::string& source) {
    const auto parts = static_cast<size_t>(std::count(asked.begin(), asked.end(), true));
    if (classes >= parts) return {};
    return "whole classes apart: " + std::to_string(parts) + " parts need " + std::to_string(parts) + " classes, and " +
           source + " has " + std::to_string(classes) +
           ". Set a part's ratio to 0, or set the Data Split's Parts are made of to Rows";
}

// Each row's class, numbered from 0 in order of first appearance: numbers
// by value, text by string (a label not yet encoded, TOFIX178 S0-g2). The
// same classes give the same ids whichever way the label is stored. A
// missing value (empty, or NaN) is refused, naming the column; with
// `missing_is_class` it is one class of its own instead (an event column,
// SplitPartitionOptions::stratify_column), numbered where it first appears.
inline arrow::Result<std::vector<uint32_t>> ClassIdsOfColumn(const std::shared_ptr<arrow::Table>& table,
                                                            const std::string& label_column,
                                                            bool missing_is_class = false) {
    if (label_column.empty()) return arrow::Status::Invalid("stratified split requires an explicit label column");
    auto column = table->GetColumnByName(label_column);
    if (!column) return arrow::Status::Invalid("stratified split label column '" + label_column + "' was not found");
    std::vector<uint32_t> ids;
    ids.reserve(static_cast<size_t>(table->num_rows()));
    // The missing class's id, given where it first appears (after the
    // classes seen before it).
    std::optional<uint32_t> missing_id;
    const auto missing_class = [&missing_id](size_t classes_seen) {
        if (!missing_id) missing_id = static_cast<uint32_t>(classes_seen);
        return *missing_id;
    };
    const auto type = column->type()->id();
    if (type == arrow::Type::STRING || type == arrow::Type::LARGE_STRING) {
        std::unordered_map<std::string, uint32_t> seen;
        for (const auto& chunk : column->chunks()) {
            for (int64_t i = 0; i < chunk->length(); ++i) {
                if (chunk->IsNull(i)) {
                    if (!missing_is_class) return split_partition_detail::MissingLabelStatus(label_column, false);
                    ids.push_back(missing_class(seen.size()));
                    continue;
                }
                const std::string value = type == arrow::Type::STRING
                    ? std::static_pointer_cast<arrow::StringArray>(chunk)->GetString(i)
                    : std::static_pointer_cast<arrow::LargeStringArray>(chunk)->GetString(i);
                const uint32_t next = static_cast<uint32_t>(seen.size() + (missing_id ? 1 : 0));
                ids.push_back(seen.emplace(value, next).first->second);
            }
        }
        return ids;
    }
    std::vector<char> missing;
    ARROW_ASSIGN_OR_RAISE(auto labels,
                          split_partition_detail::ReadLabels(table, label_column, missing_is_class ? &missing : nullptr));
    std::map<int64_t, uint32_t> seen;
    for (size_t row = 0; row < labels.size(); ++row) {
        if (!missing.empty() && missing[row]) {
            ids.push_back(missing_class(seen.size()));
            continue;
        }
        const uint32_t next = static_cast<uint32_t>(seen.size() + (missing_id ? 1 : 0));
        ids.push_back(seen.emplace(labels[row], next).first->second);
    }
    return ids;
}

// Whole classes apart: each row has to say its class.
inline std::string EmptyClassCellsRefusal(const std::string& label_column) {
    return "whole classes apart needs a class in every row; '" + label_column + "' has empty cells";
}

// ClassIdsOfColumn for parts of whole classes.
inline arrow::Result<std::vector<uint32_t>> WholeClassIdsOfColumn(const std::shared_ptr<arrow::Table>& table,
                                                                 const std::string& label_column) {
    const auto column = table->GetColumnByName(label_column);
    if (column && column->null_count() > 0) return arrow::Status::Invalid(EmptyClassCellsRefusal(label_column));
    return ClassIdsOfColumn(table, label_column);
}

// Each row's quantile bin of a continuous label column (QuantileBins). A
// missing or NaN value is refused: it has no bin. With `missing_is_group`
// those rows are one group of their own instead, numbered after the bins,
// and the bins' edges come from the other rows.
inline arrow::Result<std::vector<uint32_t>> QuantileBinIdsOfColumn(const std::shared_ptr<arrow::Table>& table,
                                                                  const std::string& label_column,
                                                                  bool missing_is_group = false) {
    if (label_column.empty()) return arrow::Status::Invalid("stratified split requires an explicit label column");
    auto column = table->GetColumnByName(label_column);
    if (!column) return arrow::Status::Invalid("stratified split label column '" + label_column + "' was not found");
    if (!arrow::is_integer(column->type()->id()) && !arrow::is_floating(column->type()->id()))
        return arrow::Status::Invalid("stratified split by quantile bins needs a number column; '" + label_column +
                                      "' holds " + column->type()->ToString());
    ARROW_ASSIGN_OR_RAISE(auto cast, arrow::compute::Cast(column, arrow::float64()));
    const auto values = cast.chunked_array();
    std::vector<double> all;
    std::vector<char> missing;  // per row, with missing_is_group
    all.reserve(static_cast<size_t>(values->length()));
    for (const auto& chunk : values->chunks()) {
        const auto doubles = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        for (int64_t i = 0; i < doubles->length(); ++i) {
            const bool absent = doubles->IsNull(i) || std::isnan(doubles->Value(i));
            if (absent && !missing_is_group)
                return arrow::Status::Invalid("stratified split requires labels that are numbers, not empty or NaN: the "
                                              "column '" + label_column + "' has an empty or NaN cell");
            if (missing_is_group) missing.push_back(absent ? 1 : 0);
            if (!absent) all.push_back(doubles->Value(i));
        }
    }
    const size_t stride = QuantileBins::SampleStride(all.size());
    std::vector<double> sample;
    for (size_t row = 0; row < all.size(); row += stride) sample.push_back(all[row]);
    const auto bins = QuantileBins::FromSample(std::move(sample), all.size());
    std::vector<uint32_t> ids;
    ids.reserve(missing.empty() ? all.size() : missing.size());
    if (missing.empty()) {
        for (const double value : all) ids.push_back(bins.BinOf(value));
        return ids;
    }
    size_t next = 0;
    for (const char absent : missing)
        ids.push_back(absent ? static_cast<uint32_t>(bins.Count()) : bins.BinOf(all[next++]));
    return ids;
}

// The groups of a column whose rows stay together in the split (a speaker, a
// session), read a chunk at a time: a table on disk gives a row group at once. A
// group is a cell's value without the spaces around it, as a labels file's is
// read (audio_clip_list.cpp).
class SplitGroupCells {
public:
    explicit SplitGroupCells(std::string column) : column_(std::move(column)) {}

    // Adds the group of each cell to `ids`, numbered where it first appears.
    arrow::Status Add(const std::shared_ptr<arrow::ChunkedArray>& cells, std::vector<uint32_t>& ids) {
        return Read(cells, [&](std::string_view name) {
            uint32_t id = 0;
            if (name.empty()) {
                if (empty_++ == 0) first_empty_ = rows_;
            } else if (const auto at = number_of_.find(name); at != number_of_.end()) {
                id = at->second;
                ++groups_[id].rows;
            } else {
                id = static_cast<uint32_t>(groups_.size());
                number_of_.emplace(std::string(name), id);
                groups_.push_back({0, rows_, 1});
            }
            ids.push_back(id);
            ++rows_;
        });
    }
    // The same of cells that were added before.
    arrow::Status Again(const std::shared_ptr<arrow::ChunkedArray>& cells, std::vector<uint32_t>& ids) const {
        return Read(cells, [&](std::string_view name) {
            const auto at = number_of_.find(name);
            ids.push_back(at == number_of_.end() ? 0 : at->second);
        });
    }

    // Left in, a row without a value could share its speaker with rows of
    // another part. `before_steps`: the rows are marked before the data steps, so
    // none of them can leave the row out.
    arrow::Status Problem(bool before_steps = false) const {
        if (empty_ == 0) return arrow::Status::OK();
        return arrow::Status::Invalid("the rows of one '" + column_ + "' stay together in the split, and " + std::to_string(empty_) +
                                      (empty_ == 1 ? " row has" : " rows have") + " no value in it (the first is row " + std::to_string(first_empty_ + 1) + ")" +
                                      (before_steps ? "" : ". Fill the cells, leave the rows out with a Filter Rows, or keep no column together"));
    }

    // In order of first row. Their numbers are the places of their values in
    // name order, so the same rows in another order split alike.
    std::vector<SplitGroup> Groups() const {
        std::vector<std::string> names(groups_.size());
        for (const auto& [name, id] : number_of_) names[id] = name;
        SortClassNames(names);
        std::vector<SplitGroup> groups = groups_;
        for (size_t place = 0; place < names.size(); ++place) groups[number_of_.find(names[place])->second].number = static_cast<int64_t>(place);
        return groups;
    }

private:
    struct Hash {
        using is_transparent = void;
        size_t operator()(std::string_view text) const { return std::hash<std::string_view>{}(text); }
    };

    template <typename Visit>
    arrow::Status Read(std::shared_ptr<arrow::ChunkedArray> cells, Visit visit) const {
        if (!cells) return arrow::Status::Invalid("the column '" + column_ + "', whose rows stay together in the split, is not in the table");
        if (cells->type()->id() == arrow::Type::DICTIONARY) {
            ARROW_ASSIGN_OR_RAISE(const auto values, arrow::compute::Cast(cells, static_cast<const arrow::DictionaryType&>(*cells->type()).value_type()));
            cells = values.chunked_array();
        }
        ARROW_ASSIGN_OR_RAISE(const auto texts, arrow::compute::Cast(cells, arrow::large_utf8()));
        for (const auto& chunk : texts.chunked_array()->chunks()) {
            const auto& column = static_cast<const arrow::LargeStringArray&>(*chunk);
            for (int64_t i = 0; i < column.length(); ++i) {
                std::string_view text = column.IsNull(i) ? std::string_view() : column.GetView(i);
                while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
                while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
                visit(text);
            }
        }
        return arrow::Status::OK();
    }

    std::string column_;
    std::unordered_map<std::string, uint32_t, Hash, std::equal_to<>> number_of_;
    std::vector<SplitGroup> groups_;
    size_t rows_ = 0, empty_ = 0, first_empty_ = 0;
};

// Why whole groups cannot fill the parts asked for; empty when they can.
inline std::string GroupsRefusal(const std::string& column, size_t groups, const std::array<bool, 3>& asked) {
    const auto parts = static_cast<size_t>(std::count(asked.begin(), asked.end(), true));
    if (groups >= parts) return {};
    return "Keeping '" + column + "' together: " + std::to_string(parts) + " parts need " + std::to_string(parts) + " groups; '" + column + "' has " +
           std::to_string(groups) + (groups == 1 ? " value" : " values") + ". Set a part's ratio to 0, or pick another column to keep together";
}

// Whether the rows of each group have one value of `of_row` (a class). `seen`:
// what the groups of earlier rows had, for a table on disk.
inline bool OneValueAGroup(const std::vector<uint32_t>& group_of_row, const std::vector<uint32_t>& of_row, std::vector<int64_t>& seen) {
    for (size_t row = 0; row < group_of_row.size() && row < of_row.size(); ++row) {
        const uint32_t group = group_of_row[row];
        if (group >= seen.size()) seen.resize(group + size_t{1}, -1);
        if (seen[group] < 0) seen[group] = of_row[row];
        else if (seen[group] != of_row[row]) return false;
    }
    return true;
}
inline std::string GroupAcrossClassesRefusal(const std::string& column) {
    return "the rows of each '" + column + "' stay together, and one of them has rows of two classes: keep no column together, or set the Data Split's Parts "
           "are made of to Rows";
}

inline std::string MarksPartGroupRefusal(const std::string& column) {
    return "the rows are marked already as Train, Validation and Test rows, and the marks give the rows of one '" + column +
           "' to two parts. Keep no column together, or leave the marks' column out of the data";
}

// Whether the marks that a table came with keep the rows of each value of `column`
// in one part: the pipeline run's do, a file's own may not. A table whose steps
// left the column out cannot say.
inline arrow::Status MarksKeepGroups(const arrow::Table& table, const std::string& column, const std::vector<int8_t>& marks) {
    const auto values = column.empty() ? nullptr : table.GetColumnByName(column);
    if (!values) return arrow::Status::OK();
    SplitGroupCells cells(column);
    std::vector<uint32_t> ids;
    std::vector<int64_t> seen;
    ids.reserve(marks.size());
    ARROW_RETURN_NOT_OK(cells.Add(values, ids));
    ARROW_RETURN_NOT_OK(cells.Problem());
    if (OneValueAGroup(ids, std::vector<uint32_t>(marks.begin(), marks.end()), seen)) return arrow::Status::OK();
    return arrow::Status::Invalid(MarksPartGroupRefusal(column));
}

// The split of a table in memory that keeps the rows of one value together.
inline arrow::Result<GroupedSplit> GroupedSplitOfColumn(const arrow::Table& table, const std::string& column, float train, float val, float test, bool shuffle,
                                                        uint32_t seed, bool before_steps = false) {
    SplitGroupCells cells(column);
    std::vector<uint32_t> ids;
    ids.reserve(static_cast<size_t>(table.num_rows()));
    ARROW_RETURN_NOT_OK(cells.Add(table.GetColumnByName(column), ids));
    ARROW_RETURN_NOT_OK(cells.Problem(before_steps));
    const std::vector<SplitGroup> groups = cells.Groups();
    const GroupParts parts = AssignGroupParts(groups, train, val, test, shuffle, seed);
    GroupedSplit split;
    split.rows = parts.rows;
    split.groups = parts.groups;
    split.asked = parts.asked;
    split.group_count = groups.size();
    split.partitions.reserve(ids.size());
    for (const uint32_t id : ids) split.partitions.push_back(parts.part_of[id]);
    return split;
}

inline arrow::Result<std::shared_ptr<arrow::Table>> AddSplitPartitionColumn(
    const std::shared_ptr<arrow::Table>& table,
    const SplitPartitionOptions& options) {

    if (!table) {
        return arrow::Status::Invalid(
            options.log_context + ": cannot partition a null table");
    }

    const size_t total = static_cast<size_t>(table->num_rows());
    std::vector<uint32_t> class_of_row;
    if (options.whole_classes) {
        ARROW_ASSIGN_OR_RAISE(class_of_row, WholeClassIdsOfColumn(table, options.label_column));
        const auto split = AssignGroupedSplitPartitions(std::vector<int64_t>(class_of_row.begin(), class_of_row.end()),
                                                        options.train_split, options.val_split, options.test_split,
                                                        options.shuffle, options.seed);
        const std::string refusal =
            WholeClassesRefusal(split.group_count, split.asked, "the label column '" + options.label_column + "'");
        if (!refusal.empty()) return arrow::Status::Invalid(refusal);
        if (!options.group_column.empty()) {
            SplitGroupCells cells(options.group_column);
            std::vector<uint32_t> ids;
            std::vector<int64_t> seen;
            ARROW_RETURN_NOT_OK(cells.Add(table->GetColumnByName(options.group_column), ids));
            ARROW_RETURN_NOT_OK(cells.Problem(options.missing_is_group));
            if (!OneValueAGroup(ids, class_of_row, seen)) return arrow::Status::Invalid(GroupAcrossClassesRefusal(options.group_column));
        }
        spdlog::info("{}: whole classes of '{}': {} / {} / {} classes and {} / {} / {} rows in train / val / test",
                     options.log_context, options.label_column, split.groups[0], split.groups[1], split.groups[2],
                     split.rows[0], split.rows[1], split.rows[2]);
        return split_partition_detail::AppendPartitionColumn(table, split.partitions);
    }
    if (!options.group_column.empty()) {
        ARROW_ASSIGN_OR_RAISE(const auto split, GroupedSplitOfColumn(*table, options.group_column, options.train_split, options.val_split, options.test_split,
                                                                     options.shuffle, options.seed, options.missing_is_group));
        if (const std::string refusal = GroupsRefusal(options.group_column, split.group_count, split.asked); total > 0 && !refusal.empty())
            return arrow::Status::Invalid(refusal);
        spdlog::info("{}: the rows of one '{}' stay together: {} / {} / {} groups and {} / {} / {} rows in train / val / test", options.log_context,
                     options.group_column, split.groups[0], split.groups[1], split.groups[2], split.rows[0], split.rows[1], split.rows[2]);
        return split_partition_detail::AppendPartitionColumn(table, split.partitions, "Grouped");
    }
    const bool by_column = !options.stratify_column.empty();
    if (options.stratified && options.quantile_bins && !by_column) {
        ARROW_ASSIGN_OR_RAISE(class_of_row,
                              QuantileBinIdsOfColumn(table, options.label_column, options.missing_is_group));
    } else if (options.stratified) {
        const std::string& column = by_column ? options.stratify_column : options.label_column;
        ARROW_ASSIGN_OR_RAISE(class_of_row,
                              ClassIdsOfColumn(table, column, /*missing_is_class=*/by_column || options.missing_is_group));
        if (class_of_row.size() != total) {
            return arrow::Status::Invalid("stratified split: the column '" + column +
                                          "' has a different number of values than the table has rows");
        }
    }
    const auto partitions = AssignSplitPartitions(total, class_of_row, options.train_split, options.val_split,
                                                  options.test_split, options.shuffle, options.seed);
    size_t counts[3] = {0, 0, 0};
    for (const int8_t partition : partitions) ++counts[static_cast<size_t>(partition)];
    spdlog::info("{}: {}split assigned {} train / {} val / {} test rows", options.log_context,
                 !options.stratified ? std::string()
                 : by_column         ? "stratified (by '" + options.stratify_column + "') "
                 : options.quantile_bins ? std::string("stratified (target quantile bins) ")
                                         : std::string("stratified "),
                 counts[0], counts[1], counts[2]);
    return split_partition_detail::AppendPartitionColumn(table, partitions,
                                                         options.stratified ? (options.quantile_bins ? "Quantile bins" : "By class")
                                                                            : (options.shuffle ? "Shuffled" : "Ordered"));
}

// The rows a step learns from (TOFIX178 S0-g3): the Train rows (partition
// 0) of a table the pipeline run marked with "__partition__", like
// scikit-learn's fit on the training split; the whole table when unmarked.
// The step then transforms every row.
inline arrow::Result<std::shared_ptr<arrow::Table>> TrainRowsOf(const std::shared_ptr<arrow::Table>& table) {
    if (!table) return table;
    const auto column = table->GetColumnByName(kSplitPartitionColumn);
    if (!column) return table;
    arrow::BooleanBuilder keep;
    ARROW_RETURN_NOT_OK(keep.Reserve(table->num_rows()));
    for (const auto& chunk : column->chunks()) {
        if (chunk->type_id() != arrow::Type::INT8)
            return arrow::Status::Invalid(std::string(kSplitPartitionColumn) + " must be int8");
        const auto values = std::static_pointer_cast<arrow::Int8Array>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) keep.UnsafeAppend(!values->IsNull(i) && values->Value(i) == 0);
    }
    std::shared_ptr<arrow::Array> mask;
    ARROW_RETURN_NOT_OK(keep.Finish(&mask));
    ARROW_ASSIGN_OR_RAISE(auto filtered, arrow::compute::Filter(table, mask));
    return filtered.table();
}

// TrainRowsOf for a step that reads only `columns` of the table (its features
// and its target): the Train rows of those columns, so that the columns it
// does not read (a long text column, say) are not copied. An unmarked table
// comes back as it is; a name the table lacks is left to the step's reader.
inline arrow::Result<std::shared_ptr<arrow::Table>> TrainRowsOf(const std::shared_ptr<arrow::Table>& table,
                                                                const std::vector<std::string>& columns) {
    if (!table) return table;
    const int partition = table->schema()->GetFieldIndex(kSplitPartitionColumn);
    if (partition < 0) return table;
    std::vector<bool> taken(static_cast<size_t>(table->num_columns()), false);
    taken[static_cast<size_t>(partition)] = true;
    std::vector<int> indices;
    for (const auto& name : columns) {
        const int index = table->schema()->GetFieldIndex(name);
        if (index < 0 || taken[static_cast<size_t>(index)]) continue;
        taken[static_cast<size_t>(index)] = true;
        indices.push_back(index);
    }
    indices.push_back(partition);
    ARROW_ASSIGN_OR_RAISE(auto narrow, table->SelectColumns(indices));
    return TrainRowsOf(narrow);
}

// `marked` (a training input's rows with their partition) followed by the
// rows of a supplied Validation (partition 1) or Test (2) input (TOFIX178
// S0-g4), so the steps after it transform them with what they learned from
// the Train rows. The supplied rows take the training input's columns, by
// name (extra columns are left out); its label column `supplied_label`
// stands for `label` when they differ. Numeric columns of different widths
// (a CSV's inferred uint8 and uint16) both become int64, or float64 when one
// is floating; other types are cast to the training input's. A missing
// column, or a type that cannot be cast, is an error naming `role`.
inline arrow::Result<std::shared_ptr<arrow::Table>> AppendSuppliedRows(
    const std::shared_ptr<arrow::Table>& marked, const std::shared_ptr<arrow::Table>& supplied, int8_t partition,
    const std::string& label, const std::string& supplied_label, const std::string& role) {
    if (!marked || !supplied) return arrow::Status::Invalid(role + " input: no rows");
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> base_columns, added_columns;
    for (int i = 0; i < marked->num_columns(); ++i) {
        const auto field = marked->schema()->field(i);
        auto base = marked->column(i);
        if (field->name() == kSplitPartitionColumn) {
            arrow::Int8Builder parts;
            ARROW_RETURN_NOT_OK(parts.AppendValues(std::vector<int8_t>(static_cast<size_t>(supplied->num_rows()), partition)));
            ARROW_ASSIGN_OR_RAISE(auto array, parts.Finish());
            fields.push_back(field);
            base_columns.push_back(base);
            added_columns.push_back(std::make_shared<arrow::ChunkedArray>(array));
            continue;
        }
        auto column = supplied->GetColumnByName(field->name());
        if (!column && field->name() == label && !supplied_label.empty())
            column = supplied->GetColumnByName(supplied_label);
        if (!column)
            return arrow::Status::Invalid(role + " input has no column '" + field->name() +
                                          "' (it needs the training input's columns)");
        std::shared_ptr<arrow::DataType> type = field->type();
        if (!column->type()->Equals(*type) && arrow::is_numeric(type->id()) &&
            arrow::is_numeric(column->type()->id())) {
            type = arrow::is_floating(type->id()) || arrow::is_floating(column->type()->id())
                ? arrow::float64() : arrow::int64();
        }
        const auto cast_to = [&](std::shared_ptr<arrow::ChunkedArray>& values) -> arrow::Status {
            if (values->type()->Equals(*type)) return arrow::Status::OK();
            auto cast = arrow::compute::Cast(values, type);
            if (!cast.ok())
                return arrow::Status::Invalid(role + " input column '" + field->name() + "' is " +
                                              values->type()->ToString() + ", not " + type->ToString());
            values = cast->chunked_array();
            return arrow::Status::OK();
        };
        ARROW_RETURN_NOT_OK(cast_to(column));
        ARROW_RETURN_NOT_OK(cast_to(base));
        fields.push_back(field->WithType(type));
        base_columns.push_back(base);
        added_columns.push_back(column);
    }
    const auto schema = arrow::schema(fields, marked->schema()->metadata());
    const auto base = arrow::Table::Make(schema, base_columns, marked->num_rows());
    const auto added = arrow::Table::Make(schema, added_columns, supplied->num_rows());
    ARROW_ASSIGN_OR_RAISE(auto joined, arrow::ConcatenateTables({base, added}));
    return joined;
}

// `output` with `input`'s row partition, for a step that builds a new table
// with one row per input row (vectorizers, the tokenizer): training then
// reads the partition the step learned from.
inline arrow::Result<std::shared_ptr<arrow::Table>> CarryPartition(const std::shared_ptr<arrow::Table>& input,
                                                                   const std::shared_ptr<arrow::Table>& output) {
    const auto column = input ? input->GetColumnByName(kSplitPartitionColumn) : nullptr;
    if (!column || !output || output->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0) return output;
    if (output->num_rows() != input->num_rows())
        return arrow::Status::Invalid(std::string(kSplitPartitionColumn) + ": the output has another row count");
    return output->AddColumn(output->num_columns(), input->schema()->GetFieldByName(kSplitPartitionColumn), column);
}

// Each row's partition of a marked table (0 train, 1 validation, 2 test);
// empty when the table is not marked.
inline std::vector<int8_t> PartitionValues(const std::shared_ptr<arrow::Table>& table) {
    std::vector<int8_t> parts;
    const auto column = table ? table->GetColumnByName(kSplitPartitionColumn) : nullptr;
    if (!column) return parts;
    parts.reserve(static_cast<size_t>(table->num_rows()));
    for (const auto& chunk : column->chunks()) {
        if (chunk->type_id() != arrow::Type::INT8) return {};
        const auto values = std::static_pointer_cast<arrow::Int8Array>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) parts.push_back(values->IsNull(i) ? 0 : values->Value(i));
    }
    return parts;
}

// Which rows are Train rows, for a step that reads its rows itself; empty
// when the table is not marked (every row learns).
inline std::vector<bool> TrainRowMask(const std::shared_ptr<arrow::Table>& table) {
    std::vector<bool> mask;
    const auto column = table ? table->GetColumnByName(kSplitPartitionColumn) : nullptr;
    if (!column) return mask;
    mask.reserve(static_cast<size_t>(table->num_rows()));
    for (const auto& chunk : column->chunks()) {
        if (chunk->type_id() != arrow::Type::INT8) return {};
        const auto values = std::static_pointer_cast<arrow::Int8Array>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) mask.push_back(!values->IsNull(i) && values->Value(i) == 0);
    }
    return mask;
}

inline arrow::Result<std::shared_ptr<arrow::RecordBatch>> TrainRowsOf(const std::shared_ptr<arrow::RecordBatch>& batch) {
    if (!batch || batch->schema()->GetFieldIndex(kSplitPartitionColumn) < 0) return batch;
    ARROW_ASSIGN_OR_RAISE(auto table, arrow::Table::FromRecordBatches({batch}));
    ARROW_ASSIGN_OR_RAISE(auto rows, TrainRowsOf(table));
    ARROW_ASSIGN_OR_RAISE(auto combined, rows->CombineChunksToBatch());
    return combined;
}

// `missing`: as AppendNumericLabels takes it.
inline arrow::Result<std::vector<int64_t>> ReadNumericLabelColumn(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& label_column, std::vector<char>* missing = nullptr) {
    if (!table) {
        return arrow::Status::Invalid("cannot read labels from a null table");
    }
    return split_partition_detail::ReadLabels(table, label_column, missing);
}

} // namespace cyxwiz
