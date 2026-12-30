#pragma once

// The table of a run's own measure (RunMeasureTable, core/run_measure.h): how
// often each side finds the other, and what a guess gives. The Training Dashboard
// and Results > Test draw it alike.

namespace cyxwiz {
struct RunMeasureTable;
}

namespace cyxwiz::ui {

// Fills the line; the warning, if any, stands under it.
void MeasureTable(const char* id, const RunMeasureTable& table);

}  // namespace cyxwiz::ui
