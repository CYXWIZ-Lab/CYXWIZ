#pragma once

// The part of the graph's split each sample of a loaded set is in, as a
// category of Explore > Samples: the rule every training path uses
// (sample_split.h), so what is listed under "train" is what is trained on.

#include "sample_gallery_presentation.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// `config`: the graph's compile. `usable`: the samples training reads,
// ascending; the others are in no part. `labels`: every sample's class;
// `groups`: what stays together (a group column's values), or empty. Nothing
// when the graph does not read the set `dataset`.
std::optional<samples::Category> PartsOfSamples(const TrainingConfiguration& config, const std::string& dataset,
                                                const std::vector<size_t>& usable, const std::vector<int>& labels,
                                                const std::vector<int64_t>& groups = {});

// What of `config` the parts follow from: another key, other parts. Empty when
// the graph does not read the set.
std::string PartsKey(const TrainingConfiguration& config, const std::string& dataset);
// Which files the graph leaves out of the parts, as a key; "" for none. Reads
// every one of them: ask once a compile, not every frame.
std::string LeftOutKey(const TrainingConfiguration& config);

}  // namespace cyxwiz
