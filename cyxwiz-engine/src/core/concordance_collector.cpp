#include "concordance_collector.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"  // DeviceError
#include "dataset_batcher.h"
#include "time_to_event_target.h"

#include <arrayfire.h>

#include <cctype>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

struct ConcordanceCollector::State {
    // [3, B] per batch: risk, time, event.
    std::vector<af::array> batches;
    af::array without_event;  // f32 [1]: batches with no event so far
    std::vector<int64_t> row_ids;
    bool rows_reported = true;
};

ConcordanceCollector::ConcordanceCollector() : state_(std::make_unique<State>()) {}
ConcordanceCollector::~ConcordanceCollector() = default;
ConcordanceCollector::ConcordanceCollector(ConcordanceCollector&&) noexcept = default;
ConcordanceCollector& ConcordanceCollector::operator=(ConcordanceCollector&&) noexcept = default;

void ConcordanceCollector::Add(const Tensor& predictions, const Tensor& targets, const std::vector<int64_t>& row_ids) {
    const auto& target_shape = targets.Shape();
    if (target_shape.size() != 2 || target_shape[1] != 2) {
        throw std::runtime_error("The C-index reads a time-to-event target [B, 2] (time, event)");
    }
    const dim_t n = static_cast<dim_t>(target_shape[0]);
    if (n == 0) return;
    if (static_cast<dim_t>(predictions.NumElements()) != n) {
        throw std::runtime_error("The C-index reads one log risk per row: " + std::to_string(predictions.NumElements()) +
                                 " values for " + std::to_string(n) + " rows");
    }
    try {
        const af::array risk = af::moddims(af::flat(predictions.GetRowMajorFlatArray()).as(f32), 1, n);
        // Row-major [B, 2] seen as [2, B]: (0, b) time, (1, b) event.
        const af::array pairs = af::moddims(af::flat(targets.GetRowMajorFlatArray()).as(f32), 2, n);
        af::array rows = af::join(0, risk, pairs);
        rows.eval();
        state_->batches.push_back(rows);
        const af::array none = (af::sum(pairs.row(1), 1) <= 0.0f).as(f32);  // [1]
        state_->without_event = state_->without_event.isempty() ? none : state_->without_event + none;
        state_->without_event.eval();
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("ConcordanceCollector::Add", e));
    }
    if (state_->rows_reported && row_ids.size() == static_cast<size_t>(n)) {
        state_->row_ids.insert(state_->row_ids.end(), row_ids.begin(), row_ids.end());
    } else {
        state_->rows_reported = false;
        state_->row_ids.clear();
    }
}

void ConcordanceCollector::Clear() { *state_ = State{}; }

size_t ConcordanceCollector::Batches() const { return state_->batches.size(); }

ConcordanceCollector::Rows ConcordanceCollector::Read(std::string_view operation) const {
    Rows out;
    out.batches = state_->batches.size();
    if (state_->batches.empty()) return out;
    std::vector<float> host;
    float without = 0.0f;
    try {
        // One array of every batch's rows, [3, N] made once and each batch
        // copied into its columns (linear in the rows), then [3 * N + 1]
        // with the count of batches without an event last: one read a pass.
        dim_t total = 0;
        for (const af::array& batch : state_->batches) total += batch.dims(1);
        af::array all = af::constant(0.0f, 3, total, f32);
        dim_t at = 0;
        for (const af::array& batch : state_->batches) {
            const dim_t n = batch.dims(1);
            all(af::span, af::seq(static_cast<double>(at), static_cast<double>(at + n - 1))) = batch;
            at += n;
        }
        af::array data = af::join(0, af::flat(all), af::flat(state_->without_event));
        data.eval();
        host.resize(static_cast<size_t>(data.elements()));
        MaterializeArrayFireToHost(data, host.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                   std::string(operation), "arrayfire_column_major");
        without = host.back();
        host.pop_back();
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("ConcordanceCollector::Read", e));
    }
    const size_t rows = host.size() / 3;
    out.times.resize(rows);
    out.events.resize(rows);
    out.risks.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        out.risks[r] = host[3 * r];
        out.times[r] = host[3 * r + 1];
        out.events[r] = host[3 * r + 2];
    }
    out.batches_without_event = static_cast<size_t>(without + 0.5f);
    if (state_->rows_reported && state_->row_ids.size() == rows) out.row_ids = state_->row_ids;
    return out;
}

PassConcordance ScorePassConcordance(const ConcordanceCollector::Rows& rows, const IBatcher* batcher,
                                     const std::string& strata_column) {
    PassConcordance out;
    out.batches = rows.batches;
    out.batches_without_event = rows.batches_without_event;
    std::vector<std::string> strata;
    if (!strata_column.empty()) {
        std::string error;
        if (rows.row_ids.empty()) {
            error = "the batches do not report their rows";
        } else if (!batcher) {
            error = "no table to read it from";
        } else if (!batcher->ColumnTextAtRows(strata_column, rows.row_ids, strata, error)) {
            strata.clear();
        }
        if (strata.empty() && !rows.times.empty()) {
            out.note = "The strata column '" + strata_column + "' could not be read (" +
                       (error.empty() ? std::string("no values") : error) + "): the C-index is of every row together";
        }
    }
    out.result = ConcordanceIndex(rows.times, rows.events, rows.risks, strata);
    return out;
}

std::string TimeToEventRowsProblem(const ConcordanceCollector::Rows& rows, const std::string& time_column,
                                   const std::string& event_column, const std::string& where) {
    size_t bad_times = 0, bad_events = 0, bad_risks = 0;
    for (size_t i = 0; i < rows.times.size(); ++i) {
        const double time = rows.times[i];
        const double event = rows.events[i];
        if (!(std::isfinite(time) && time > 0.0)) ++bad_times;
        if (event != 1.0 && event != 0.0) ++bad_events;
        if (i < rows.risks.size() && !std::isfinite(rows.risks[i])) ++bad_risks;
    }
    const std::string time_name = "'" + time_column + "'";
    const std::string event_name = "'" + event_column + "'";
    if (bad_times > 0) {
        return "The time column " + time_name + " holds " + std::to_string(bad_times) + " value(s) in " + where +
               " that are not a number above 0. A time-to-event target needs every time above 0: filter or fix "
               "those rows before training";
    }
    if (bad_events > 0) {
        return "The event column " + event_name + " holds " + std::to_string(bad_events) + " value(s) in " + where +
               " other than 0 and 1. An event column takes 1 (event) and 0 (censored): map the codes with a Map "
               "Values or SQL step first";
    }
    if (bad_risks > 0) {
        return "The model gave " + std::to_string(bad_risks) + " log risk(s) that are not a finite number (NaN or "
               "infinite) for " + where + ", so the C-index cannot rank them. Training has diverged: lower the "
               "learning rate, or normalize the inputs";
    }
    return {};
}

std::string TimeToEventPartProblem(const IBatcher& batcher, const std::string& time_column,
                                   const std::string& event_column, const std::string& where, std::string* summary,
                                   bool need_event) {
    // A piece at a time (a Parquet file a row group at a time): only the
    // counts are kept.
    TimeToEventCheck check(time_column, event_column);
    std::string error;
    const bool read = batcher.VisitPartColumns(
        {time_column, event_column},
        [&check](const std::vector<std::shared_ptr<arrow::ChunkedArray>>& columns, const std::vector<int64_t>& rows,
                 std::string& visit_error) { return check.AddRows(*columns[0], *columns[1], rows, visit_error); },
        error);
    if (!read) return "The time-to-event target of " + where + " cannot be read: " + error;
    std::string problem = check.Problem(check.All(), where, need_event);
    if (!problem.empty()) {
        problem[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(problem[0])));
        return problem;
    }
    if (summary) *summary = TimeToEventCheck::Summary(check.All());
    return {};
}

void ReadTimesInFloat64(ConcordanceCollector::Rows& rows, const IBatcher* batcher, const std::string& time_column) {
    if (!batcher || rows.row_ids.empty() || rows.row_ids.size() != rows.times.size()) return;
    std::vector<double> times;
    std::string error;
    if (!batcher->ColumnNumbersAtRows(time_column, rows.row_ids, times, error) || times.size() != rows.times.size())
        return;
    // Every value read again must be a finite number (the batches' times
    // were checked; a row read wrong is not): else the batches' times stay.
    for (const double time : times)
        if (!std::isfinite(time)) return;
    rows.times = std::move(times);
}

std::string ConcordanceStrataColumn(const std::map<std::string, std::string>& loss_params) {
    const auto found = loss_params.find("strata_column");
    return found == loss_params.end() ? std::string() : found->second;
}

}  // namespace cyxwiz
