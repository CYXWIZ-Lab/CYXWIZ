#pragma once

// One try of a batch size, on real data, and the largest-batch search over a
// graph's run (largest_batch.h).

#include "dataset_batcher.h"
#include "largest_batch.h"

#include <arrayfire.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;
struct TrainingRecipe;

// What the tries of one search learn about the training rows.
struct TriedRows {
    // The most steps a batch had, for each part whose rows differ in length;
    // empty: every row has one size.
    std::vector<size_t> longest;
    bool all_read = false;  // a whole pass was read: `longest` is the set's
    // Of the latest try:
    bool took_longest = false;  // its batch is as long as any this data makes
    size_t every_row = 0;       // the rows, when its batch held them all
};

// The batch of `source`'s pass that needs the most memory. Rows of one size:
// the first. Padded rows: one as long as the set's longest row, which the first
// try reads the pass for and later ones stop at. Read until `enough` is true;
// then the largest so far. Throws when the pass has no batch.
Batch TakeLargestBatch(IBatcher& source, TriedRows& rows, const std::function<bool()>& enough);

// A pass of one batch of `source`, given `times` times. The room of `ahead` more
// is held on the device meanwhile, as a run holds the batches it makes ahead.
class RepeatedBatch final : public IBatcher {
public:
    RepeatedBatch(const IBatcher& source, Batch batch, size_t times, size_t ahead);

    Batch GetNextBatch() override {
        if (given_ == times_) return {};
        Batch next = batch_;
        next.last = ++given_ == times_;
        return next;
    }
    void Reset() override { given_ = 0; }
    bool IsEpochComplete() const override { return given_ == times_; }
    size_t GetNumBatches() const override { return times_; }
    size_t GetNumSamples() const override { return batch_.size * times_; }
    void SetRoleTransform(const RoleTransform&) override {}
    void SetFlatten(bool) override {}
    // What a pass's measure asks of the rows it scored
    bool ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows, std::vector<std::string>& values,
                          std::string& error) const override {
        return source_.ColumnTextAtRows(column, rows, values, error);
    }
    bool ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows, std::vector<double>& values,
                             std::string& error) const override {
        return source_.ColumnNumbersAtRows(column, rows, values, error);
    }
    bool ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows, std::vector<int32_t>& items,
                           std::string& error) const override {
        return source_.ItemNumbersAtRows(part, rows, items, error);
    }

private:
    const IBatcher& source_;
    Batch batch_;
    size_t times_;
    size_t given_ = 0;
    std::vector<af::array> ahead_;
};

struct LargestBatchHooks {
    double seconds = 120.0;
    // Asked from another thread too.
    std::function<bool()> cancelled;
    std::function<void(int batch_size, int fits)> on_try;
};

// Searches the largest batch size that trains `config` with `recipe`'s data
// on the run's device, from the size `first`. Every try builds a model of its
// own from the graph; the model and the runs the user has are not touched, and
// no checkpoint is written. Blocks: for a worker thread. While a run or another
// estimate trains it does not start, and says so.
LargestBatchOutcome FindLargestBatch(const TrainingRecipe& recipe, TrainingConfiguration config, int first,
                                     const LargestBatchHooks& hooks);

}  // namespace cyxwiz
