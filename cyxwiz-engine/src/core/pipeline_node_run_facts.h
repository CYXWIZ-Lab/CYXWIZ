#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace cyxwiz {

// What one node produced in its latest run (TOFIX146: SQL step Properties,
// Workbench). Kept per node across runs; a cached node keeps its earlier facts.
struct PipelineNodeRunFacts {
    std::string output_dataset;   // registry name, e.g. "ds_sql_101"
    int64_t rows = -1;            // -1 when the output is not a registered table
    int64_t columns = -1;
    double seconds = 0.0;         // from start to completion of the node
    std::string outcome;          // operator summary, e.g. a Check's "passed: ..."
    std::string error;            // set when the node failed in its latest run
    std::string finished_at;      // local time "HH:MM:SS"
    int64_t finished_unix_ms = 0; // when it finished, to order runs (the clock text wraps at midnight)
    std::string written_path;     // the file an export node wrote ("" for other nodes)
    std::string fitted_state;     // the fitted values a fitting node saved or applied ("" for other nodes)
    // The tables of its other output pins, by pin index (a Cox Model's
    // Coefficients on pin 2: "ds_operator_..._pin2").
    std::map<int, std::string> pin_outputs;
    uint64_t completion_id = 0;  // Process-local, stable across cache hits. The clock is display-only.
    bool stale = false;  // A partial run replaced an input used by this result.
    std::string ResultStamp() const { return completion_id ? std::to_string(completion_id) : finished_at; }
};

}  // namespace cyxwiz
