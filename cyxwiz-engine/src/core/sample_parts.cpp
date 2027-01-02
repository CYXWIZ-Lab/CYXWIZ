#include "sample_parts.h"

#include "graph_compiler.h"
#include "sample_split.h"

#include <cstdio>
#include <functional>

namespace cyxwiz {

namespace {

enum Part : int32_t { kTrain, kValidation, kTest };

// The part a set wired as Validation or Test is as a whole; -1: it is not.
int32_t WiredPart(const TrainingConfiguration& config, const std::string& dataset) {
    const auto& roles = config.dataset_roles;
    if (roles.dev.IsSupplied() && !roles.dev.joined_to_training && roles.dev.dataset_name == dataset) return kValidation;
    if (roles.test.IsSupplied() && !roles.test.joined_to_training && roles.test.dataset_name == dataset) return kTest;
    return -1;
}

}  // namespace

std::string PartsKey(const TrainingConfiguration& config, const std::string& dataset) {
    if (const int32_t part = WiredPart(config, dataset); part >= 0) return "wired " + std::to_string(part);
    if (config.dataset_name != dataset) return {};
    const SampleSplitSettings split = AudioTrainingSplit(config);
    char text[96];
    std::snprintf(text, sizeof(text), "%g %g %g %d %u %d %d", split.train, split.val, split.test, split.stratified ? 1 : 0,
                  split.seed, split.shuffle ? 1 : 0, split.whole_classes ? 1 : 0);
    return text;
}

std::string LeftOutKey(const TrainingConfiguration& config) {
    if (config.excluded_files.empty()) return {};
    uint64_t key = 0xCBF29CE484222325ull;
    for (const std::string& file : config.excluded_files) key = (key ^ std::hash<std::string>{}(file)) * 0x100000001B3ull;
    return std::to_string(config.excluded_files.size()) + " left out, " + std::to_string(key);
}

std::optional<samples::Category> PartsOfSamples(const TrainingConfiguration& config, const std::string& dataset,
                                                const std::vector<size_t>& usable, const std::vector<int>& labels,
                                                const std::vector<int64_t>& groups) {
    const int32_t wired = WiredPart(config, dataset);
    if (wired < 0 && config.dataset_name != dataset) return std::nullopt;
    samples::Category parts;
    parts.name = "part";
    parts.values = {"train", "validation", "test"};
    parts.of_row.assign(labels.size(), -1);
    const auto put = [&](const std::vector<size_t>& rows, int32_t part) {
        for (const size_t row : rows)
            if (row < parts.of_row.size()) parts.of_row[row] = part;
    };
    if (wired >= 0) {
        put(usable, wired);
        return parts;
    }
    const SampleSplitParts drawn = SplitSamples(usable, labels, AudioTrainingSplit(config), groups);
    put(drawn.train, kTrain);
    put(drawn.val, kValidation);
    put(drawn.test, kTest);
    return parts;
}

}  // namespace cyxwiz
