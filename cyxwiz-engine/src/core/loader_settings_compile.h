#pragma once

// What Compile knows of a graph's rows that decides which of the Data Loader's
// settings can do something, for the screens that show them too.

#include <optional>
#include <string>

namespace cyxwiz {

struct TrainingConfiguration;

// Why no row of the run has a class; "" when it has one, or that is only known
// when the run reads the data.
std::string WhyNoClasses(const TrainingConfiguration& config);

// Whether a step of the graph changes a row at random, a layer of the model
// included; empty when an extension does not say.
std::optional<bool> RowsChangeAtRandom(const TrainingConfiguration& config);

}  // namespace cyxwiz
