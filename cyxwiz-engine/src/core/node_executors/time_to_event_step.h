#pragma once

// What a pipeline step that learns a risk from a time column and an event
// column does besides its fit: the Cox Model and Gradient Boosting with the
// time-to-event objective (TOFIX274 274.2b2) call it, so both check the same
// things, use the same words and score the same way. The checks of the values
// are TimeToEventCheck's (core/time_to_event_target.h).

#include "part_scores.h"

#include <arrow/api.h>

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// The two columns chosen, or what is wrong with the choice: "choose the Time
// column", "the Time and Event columns must differ". Empty when they are right.
std::string TimeToEventColumnsProblem(const std::string& time_col, const std::string& event_col);

// The step's feature columns. An empty `explicit_names` takes every number
// column but the time, the event, the run's own columns and those earlier
// model steps added; a list that names the time or the event is refused. Also
// refuses a risk column (`prediction_col`) the table already holds, before the
// step does any work.
arrow::Status ResolveTimeToEventFeatures(const std::shared_ptr<arrow::Table>& input,
                                         const std::vector<std::string>& explicit_names,
                                         const std::string& time_col,
                                         const std::string& event_col,
                                         const std::string& prediction_col,
                                         const std::string& op_name,
                                         std::vector<std::string>& features);

// One time and one event (0 / 1) per row, in the table's order.
struct TimeToEventTargets {
    std::vector<double> times;
    std::vector<double> events;
};

// The times and events the step learns from: `rows` is the whole table, or its
// Train rows (`train_rows`), which the refusals then name ("in the Train
// rows"). Refuses, in TimeToEventCheck's words, a column that is missing or no
// number, a row with no value, a time not above 0, an event other than 0 and
// 1, and rows with no event at all.
arrow::Status ReadTimeToEventTargets(const arrow::Table& rows,
                                     const std::string& time_col,
                                     const std::string& event_col,
                                     bool train_rows,
                                     const std::string& op_name,
                                     TimeToEventTargets& targets);

// The C-index of each part of `input` (part_scores.h), one risk per row in row
// order (higher = the event is expected sooner). A row a C-index cannot read
// (no time above 0, an event other than 0 and 1, a risk that is not finite) is
// not counted.
arrow::Result<PartScores> ScoreConcordanceOfEachPart(const std::shared_ptr<arrow::Table>& input,
                                                     const std::string& time_col,
                                                     const std::string& event_col,
                                                     const std::vector<double>& risk);

}  // namespace cyxwiz
