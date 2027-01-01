#pragma once

// The three parts of a set and the pass that reads one of them, for the
// batchers that serve Train, Validation and Test by phase (pictures, sounds,
// speech): Train as the run's Data Loader says (row_order.h), Validation and
// Test every row once, in file order.

#include "dataset_batcher.h"
#include "row_order.h"
#include "sample_split.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// The run's Data Loader as the order of its rows: a continuous target has no
// classes to balance, as for a table.
RowOrderSettings LoaderRowOrder(const TrainingConfiguration& config, int batch_size);
// The seed of an epoch's random changes to its rows (a picture flipped), beside
// the order's.
inline uint32_t ChangesSeed(uint64_t epoch) { return static_cast<uint32_t>(epoch ^ 0x9E3779B97F4A7C15ull); }
// The order of a Validation or Test part beside a Train part read by `train`:
// every row once, in file order, in batches of their own size.
RowOrderSettings HeldOutOrder(const RowOrderSettings& train);
// A batcher's batch size as RowOrderSettings holds it. One no int can hold is
// more than any set has rows, and so is the largest int.
inline int OrderBatchSize(size_t rows) {
    return static_cast<int>(std::min<size_t>(rows, (std::numeric_limits<int>::max)()));
}

class SplitRowOrder {
public:
    // `name`: the batcher it serves, in the log; a literal, kept as a pointer.
    SplitRowOrder(const char* name, int batch_size, bool shuffle, uint32_t shuffle_seed);
    // The orders read the parts in place.
    SplitRowOrder(const SplitRowOrder&) = delete;
    SplitRowOrder& operator=(const SplitRowOrder&) = delete;

    // The parts of the set, read from the next Reset on.
    void SetParts(SampleSplitParts parts);
    // Everything the Data Loader says, in place of what the constructor was
    // given, and what its settings read of the set's rows, by row number
    // (RowOrderSettings::ReadsClasses, ReadsLengths), which stays the caller's.
    // The draws start again from its seeds. Throws as RowOrder::SetRows.
    void SetLoader(const RowOrderSettings& settings, const RowFacts& facts);
    const RowOrderSettings& Loader() const { return train_.Settings(); }

    void SetPhase(BatcherPhase phase) { phase_ = phase; }  // read from the next Reset on
    BatcherPhase Phase() const { return phase_; }
    void SetDropLast(bool drop_last) { train_.SetDropLast(drop_last); }  // of Train

    // Starts a pass over the current phase's part. A Train pass begun with a
    // seed returns it: what else the epoch draws comes from it too.
    std::optional<uint64_t> Reset();
    // The next Train Reset orders its epoch from `seed` alone, so a resumed
    // run reads the same rows (TOFIX228 1.6, ORA-28).
    void SetEpochSeed(uint64_t seed) { epoch_seed_ = seed; }

    size_t Batches() const { return Reading().Batches(); }
    // Of the last pass over Train, or over Validation or Test.
    size_t Batches(BatcherPhase phase) const { return (phase == BatcherPhase::Train ? train_ : held_out_).Batches(); }
    bool Complete() const { return next_ >= Batches(); }
    // The next batch's rows, a view until the next call (none at the end);
    // Advance moves on to the batch after it.
    std::span<const uint32_t> BatchRows() { return Reading().Batch(next_); }
    void Advance() { ++next_; }
    // Back to the first batch of the pass, whose rows stay.
    void GoBack() { next_ = 0; }
    // Past the next `batches`, up to the pass's end, without reading them.
    void Skip(size_t batches) { next_ += std::min(batches, Batches() - std::min(next_, Batches())); }
    // RowOrder::Place and DrawKey, of the last BatchRows.
    size_t Place() const { return Reading().Place(); }
    int64_t DrawKey(size_t i) const { return Reading().DrawKey(i); }

    const std::vector<size_t>& Part(BatcherPhase phase) const {
        return phase == BatcherPhase::Val ? parts_.val : phase == BatcherPhase::Test ? parts_.test : parts_.train;
    }
    // The rows a part's batches are made of: of Train, those Rows to use keeps.
    size_t RowsRead(BatcherPhase phase) const {
        const size_t kept = phase == BatcherPhase::Train ? train_.UsedRows().size() : 0;
        return kept > 0 ? kept : Part(phase).size();
    }

private:
    void SetTrainRows();
    const RowOrder& Reading() const { return reads_train_ ? train_ : held_out_; }
    RowOrder& Reading() { return reads_train_ ? train_ : held_out_; }

    const char* name_;
    std::string warned_;  // the last note logged, so that it is said once
    SampleSplitParts parts_;
    RowFacts facts_;
    RowOrder train_, held_out_;
    BatcherPhase phase_ = BatcherPhase::Train;
    bool reads_train_ = true;  // which one the pass begun by Reset reads
    size_t next_ = 0;
    std::optional<uint64_t> epoch_seed_;
};

}  // namespace cyxwiz
