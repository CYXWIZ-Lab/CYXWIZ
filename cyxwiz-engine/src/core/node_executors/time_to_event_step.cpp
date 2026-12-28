#include "time_to_event_step.h"

#include "feature_matrix_utils.h"

#include "../concordance_index.h"
#include "../time_to_event_target.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>

namespace cyxwiz {

namespace {

// A column's values as float64 (NaN: missing or not a number); none when the
// table has no such column.
std::vector<double> NumbersOf(const arrow::Table& table, const std::string& name) {
    std::vector<double> values;
    const auto column = table.GetColumnByName(name);
    if (!column) return values;
    std::vector<int64_t> rows(static_cast<size_t>(table.num_rows()));
    std::iota(rows.begin(), rows.end(), int64_t{0});
    ColumnNumbersAt(*column, 0, rows, values);
    return values;
}

}  // namespace

std::string TimeToEventColumnsProblem(const std::string& time_col, const std::string& event_col) {
    if (time_col.empty()) return "choose the Time column";
    if (event_col.empty()) return "choose the Event column (1 = the event happened, 0 = censored)";
    if (time_col == event_col) return "the Time and Event columns must differ";
    return {};
}

arrow::Status ResolveTimeToEventFeatures(const std::shared_ptr<arrow::Table>& input,
                                         const std::vector<std::string>& explicit_names,
                                         const std::string& time_col,
                                         const std::string& event_col,
                                         const std::string& prediction_col,
                                         const std::string& op_name,
                                         std::vector<std::string>& features) {
    if (!input->schema()->GetAllFieldIndices(prediction_col).empty())
        return arrow::Status::Invalid(op_name + ": the risk column '" + prediction_col + "' is already in the table");
    ARROW_RETURN_NOT_OK(ResolveFeatureColumns(input, explicit_names, time_col, op_name, features));
    if (explicit_names.empty()) {
        features.erase(std::remove(features.begin(), features.end(), event_col), features.end());
        if (features.empty())
            return arrow::Status::Invalid(op_name + ": no number column is left for features besides the time and "
                                                    "the event");
        return arrow::Status::OK();
    }
    for (const auto& name : features)
        if (name == time_col || name == event_col)
            return arrow::Status::Invalid(op_name + ": '" + name + "' is the time or the event, not a feature");
    return arrow::Status::OK();
}

arrow::Status ReadTimeToEventTargets(const arrow::Table& rows,
                                     const std::string& time_col,
                                     const std::string& event_col,
                                     bool train_rows,
                                     const std::string& op_name,
                                     TimeToEventTargets& targets) {
    TimeToEventCounts counts;
    std::string error;
    if (!CheckTimeToEventTable(rows, time_col, event_col, counts, error))
        return arrow::Status::Invalid(op_name + ": " + error);
    const TimeToEventCheck words(time_col, event_col);
    if (const std::string problem = words.Problem(counts, train_rows ? "the Train rows" : ""); !problem.empty())
        return arrow::Status::Invalid(op_name + ": " + problem);
    if (rows.num_rows() == 0)
        return arrow::Status::Invalid(op_name + ": " +
                                      (train_rows ? "the Train rows are empty" : "the table has no rows"));
    targets.times = NumbersOf(rows, time_col);
    targets.events = NumbersOf(rows, event_col);
    return arrow::Status::OK();
}

arrow::Result<PartScores> ScoreConcordanceOfEachPart(const std::shared_ptr<arrow::Table>& input,
                                                     const std::string& time_col,
                                                     const std::string& event_col,
                                                     const std::vector<double>& risk) {
    const std::vector<double> times = NumbersOf(*input, time_col);
    const std::vector<double> events = NumbersOf(*input, event_col);
    if (times.size() != risk.size() || events.size() != risk.size())
        return arrow::Status::Invalid("C-index: one time, one event and one risk a row are needed");
    return ScoreEachPart(input, "C-index", [&](const std::vector<int64_t>& rows) {
        std::vector<double> t, e, r;
        for (const int64_t row : rows) {
            const size_t i = static_cast<size_t>(row);
            if (!(times[i] > 0.0) || !std::isfinite(times[i]) || !std::isfinite(risk[i])) continue;
            if (events[i] != 0.0 && events[i] != 1.0) continue;
            t.push_back(times[i]);
            e.push_back(events[i]);
            r.push_back(risk[i]);
        }
        PartScore score;
        score.rows = t.size();
        if (t.empty()) return score;
        const ConcordanceResult result = ConcordanceIndex(t, e, r);
        score.value = result.index;
        score.text = DescribeConcordance(result);
        return score;
    });
}

}  // namespace cyxwiz
