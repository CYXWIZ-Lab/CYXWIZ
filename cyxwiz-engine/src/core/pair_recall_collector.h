#pragma once

// What a run that learns matching pairs is judged by (TOFIX222; CLIP, SigLIP):
// how well each side finds the other among all rows of a part.
//
// For each row of A, the rows of B in the order of their scores: recall@k is the
// share of the rows that have a row of their own item among the first k. The
// same from B to A. With k = 1, 5 and 10 that makes six numbers, and the run's
// measure is their mean, the mean recall.
//
// Equal scores go by the row's number (SearchRows, metric_learning_metrics.h):
// a model that gives every row the same numbers scores what luck gives. Luck
// gives k of N rows, and more where items repeat, so each value says how many
// rows it is over and what luck gives there.
//
// What the two sides are, the collector does not know: it gets their names and a
// number per row that says which rows are the same item.

#include "run_measure.h"

#include <cyxwiz/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kMeanRecallKey = "mean_recall";

// The figures of its passes: "rows" and "items" (the different ones),
// "a_to_b_at_1" to "b_to_a_at_10" (the table's cells) and "chance" (the mean
// recall of a guess).
RunMeasure MeanRecallMeasure();

class PairRecallCollector {
public:
    // The rows it keeps; the later ones are counted only, and the value says so.
    static constexpr size_t kMostRows = 32768;
    static constexpr std::array<size_t, 3> kFirstRows{1, 5, 10};

    // A batch's float32 [B, 2, K] of a Paired Embeddings, A's and B's row of each
    // sample, and the rows' numbers in the data. Kept on the device as it is:
    // nothing is copied to the host and no unfinished work is held on to.
    void Add(const Tensor& pairs, const std::vector<int64_t>& row_ids);

    // Every row added, and those kept.
    size_t Rows() const { return rows_; }
    size_t KeptRows() const { return kept_; }
    // The kept rows' numbers in the data; empty when a batch had none.
    const std::vector<int64_t>& RowIds() const { return row_ids_; }

    // The pass's value: two searches, each read once. `items` gives each kept row
    // its item's number, `sides` the names of A and B, and `note` is what to say
    // of the items, if anything. No value for one row, or when all rows are one
    // item: there is nothing to find. Read it once: the searches need the memory
    // the batches held.
    RunMeasureValue Value(const std::vector<int32_t>& items, const std::array<std::string, 2>& sides,
                          std::string note = {});

private:
    std::vector<Tensor> batches_;  // [n, 2, K] each, on the device
    std::vector<int64_t> row_ids_;
    size_t rows_ = 0, kept_ = 0;
    bool rows_known_ = true;
};

}  // namespace cyxwiz
