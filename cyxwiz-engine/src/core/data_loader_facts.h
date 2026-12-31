#pragma once

// What the data that reaches a Data Loader is (loader_view::Facts), read from
// the graph and the loaded datasets. The types of a table's columns are found
// from a look at some of its cells, on a worker, once a table; until it is done
// the columns whose stored type says enough are known already. Called from the
// UI thread; kept by the screen that shows the node.

#include "data_loader_presentation.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

class DataLoaderFacts {
public:
    DataLoaderFacts();
    ~DataLoaderFacts();
    DataLoaderFacts(const DataLoaderFacts&) = delete;
    DataLoaderFacts& operator=(const DataLoaderFacts&) = delete;

    struct Graph {
        const std::vector<gui::MLNode>& nodes;
        const std::vector<gui::NodeLink>& links;
        // The graph as compiled; null: not compiled, or with errors.
        const TrainingConfiguration* compiled = nullptr;
        // The last compile, also of the graph before an edit or with errors:
        // what its loss reads is what the label is.
        const TrainingConfiguration* latest = nullptr;
        // The table a step made in its latest run ("": it has not run).
        std::function<std::string(int node_id)> step_result;
    };
    // Reads the graph and the registry again (a few locks): once a second is
    // enough. True when the facts are others than before.
    bool Refresh(const gui::MLNode& loader, const Graph& graph);

    const loader_view::Facts& Facts() const { return facts_; }
    // The columns of recordings with their texts, for the four fixed pins.
    const RecordingColumns& Recordings() const { return recordings_; }

private:
    struct Look;
    std::shared_ptr<Look> look_;
    std::string look_key_;
    bool look_read_ = false;  // its result is in facts_

    std::string key_;  // of what facts_ was made from
    loader_view::Facts facts_;
    RecordingColumns recordings_;
};

}  // namespace cyxwiz
