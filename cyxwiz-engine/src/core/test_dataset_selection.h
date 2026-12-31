#pragma once

#include "graph_compiler.h"
#include "role_transform.h"

namespace cyxwiz {

// Which rows a table test reads: its test part, or every row of it (a fold's
// rows, a table given as Test).
enum class TestDatasetScope {
    ConfiguredTestSplit,
    EntireProvidedDataset,
};

inline TrainingConfiguration ConfigureTestDatasetScope(
    TrainingConfiguration config,
    TestDatasetScope scope) {
    config.prefetch_factor = 0;
    if (scope != TestDatasetScope::EntireProvidedDataset) {
        return config;
    }

    // A dataset explicitly assigned to Test is already a semantic role, not a
    // source that should be partitioned again. Route every row through the
    // train phase internally because that phase has whole-dataset semantics.
    config.has_data_split = true;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.stratified = false;
    config.shuffle = false;
    config.drop_last = false;
    config.balance_classes = false;
    DropLoaderSettings(config);
    return config;
}

} // namespace cyxwiz
