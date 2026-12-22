#pragma once

// A pass's rows for the C-index of a time-to-event run (TOFIX269 269.1): each
// batch's log risks and (time, event) targets kept on the device as the pass
// goes, read to the host once at the pass's end and scored there
// (concordance_index.h). The count of batches without an event is summed on
// the device too: a Cox Loss batch with no event adds nothing to the loss.

#include "concordance_index.h"

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

class IBatcher;

class ConcordanceCollector {
public:
    ConcordanceCollector();
    ~ConcordanceCollector();
    ConcordanceCollector(ConcordanceCollector&&) noexcept;
    ConcordanceCollector& operator=(ConcordanceCollector&&) noexcept;

    // One batch: predictions [B] or [B, 1] (the log risk), targets [B, 2]
    // (time, event), and the batch's dataset rows (Batch::row_ids; empty when
    // the batcher does not report them). Nothing is read to the host.
    void Add(const Tensor& predictions, const Tensor& targets, const std::vector<int64_t>& row_ids);
    void Clear();
    size_t Batches() const;

    struct Rows {
        std::vector<double> times;
        std::vector<double> events;
        std::vector<double> risks;
        std::vector<int64_t> row_ids;  // one per row when every batch reported them, else empty
        size_t batches = 0;
        size_t batches_without_event = 0;
    };
    // Every batch's rows, in one read to the host.
    Rows Read(std::string_view operation) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// A pass's C-index: of every row, or inside each group of `strata_column`
// (read by row id from `batcher`, ColumnTextAtRows), then their mean. When the
// strata cannot be read, the C-index of every row with `note` saying why.
struct PassConcordance {
    ConcordanceResult result;
    size_t batches = 0;
    size_t batches_without_event = 0;
    std::string note;
    // Each row's log risk in batch order and its dataset row (empty when the
    // batches did not report them): Run Test keeps them for the per-row
    // export (TOFIX269 269.4). Set by ReadPassConcordance.
    std::vector<double> risks;
    std::vector<int64_t> row_ids;
};
PassConcordance ScorePassConcordance(const ConcordanceCollector::Rows& rows, const IBatcher* batcher,
                                     const std::string& strata_column);

// What is wrong with a pass's time-to-event rows, in words naming the
// columns: a time that is not a number above 0, an event other than 0 and 1,
// a log risk that is not finite (a diverged model). Empty when nothing is.
// Every pass is checked here, as its rows were batched; a pass may hold no
// event (a validation part, the rest of an epoch after a resume).
std::string TimeToEventRowsProblem(const ConcordanceCollector::Rows& rows, const std::string& time_column,
                                   const std::string& event_column, const std::string& where);

// Every row of `batcher`'s part, read before the first batch a piece at a
// time (any table the batcher reads by row: in memory, a Parquet file a row
// group at a time, a pipeline's output): a missing time or event, a time not
// above 0, an event other than 0 and 1, or (when `need_event`: the Train
// part) no event at all, in words naming the columns and `where`; empty when
// nothing is, with `summary` (when given) the counts ("640 events · 360
// censored (36%) · time 1 to 2,400").
std::string TimeToEventPartProblem(const IBatcher& batcher, const std::string& time_column,
                                   const std::string& event_column, const std::string& where,
                                   std::string* summary = nullptr, bool need_event = true);

// The pass's times read again from `batcher`'s table by row id, in float64
// (the batches carry Float32: large times would tie falsely in the C-index).
// Left as they are when the batcher cannot read them, or any value read is
// not a finite number.
void ReadTimesInFloat64(ConcordanceCollector::Rows& rows, const IBatcher* batcher, const std::string& time_column);

// The strata column a run's Cox Loss names (empty: none).
std::string ConcordanceStrataColumn(const std::map<std::string, std::string>& loss_params);

}  // namespace cyxwiz
