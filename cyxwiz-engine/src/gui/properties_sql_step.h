#pragma once

// State of the SQL step Properties view (TOFIX146 board 1). Rendered by
// Properties::RenderSqlStep in properties_sql_step.cpp; one view follows the
// selected SQL step.

#include "../data/arrow_data_table.h"
#include "code_editor.h"
#include "node_editor.h"
#include "properties.h"
#include "properties_named_inputs.h"
#include "table_grid.h"

#include <string>
#include <utility>
#include <vector>

namespace gui {

struct Properties::SqlStepView {
    int node_id = -1;
    cyxwiz::CodeEditor editor;
    std::string loaded_query;  // the query text the editor last loaded or wrote
    int mode = 1;              // 0 Guided, 1 SQL
    int picked_part = -1;
    bool details_open = false;
    bool about_open = false;

    // Neighbours in the executable graph, refreshed every 2 s, after a run and
    // when a link to the step comes or goes.
    NodeEditor::DataStepContext context;
    double context_time = -1.0;
    bool was_running = false;
    std::vector<std::pair<int, int>> wires;  // source node, input pin id
    NamedInputsState inputs;

    // First rows of the output, read from the registry once per run.
    std::string preview_key;  // dataset + finish time
    cyxwiz::TableGrid preview;
    std::vector<std::string> input_columns;
    std::string input_columns_key;
};

// A node's latest run facts, null before its first run (or without an editor).
const cyxwiz::PipelineNodeRunFacts* FactsFor(const NodeEditor* editor, int node_id);

// The dataset's columns (no rows; cheap enough for every frame), in memory
// or on disk (TOFIX154); null when it is not registered. Also the Last run
// section's check that a run's table is still there to open.
std::shared_ptr<arrow::Table> RegisteredTable(const std::string& dataset);

}  // namespace gui
