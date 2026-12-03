#include "legacy_dataset_batchers.h"

#include "classification_decision.h"

namespace cyxwiz {

DatasetBatcherAdapter::DatasetBatcherAdapter(std::unique_ptr<DatasetBatcher> batcher)
    : batcher_(std::move(batcher)) {}

namespace {

// Label and input settings of the test split.
void ApplyLegacyLabelAndInputSettings(const TrainingConfiguration& config, DatasetBatcher& batcher) {
    if (config.preprocessing.has_normalization) {
        batcher.SetLegacyNormalization(config.preprocessing.norm_mean, config.preprocessing.norm_std);
    }
    if (UsesScalarBinaryTargets(config.loss_type)) {
        batcher.SetLegacyScalarLabelMode(true);
    } else if (config.preprocessing.has_onehot) {
        batcher.SetLegacyOneHotEncoding(config.preprocessing.num_classes);
    }
    batcher.SetFlatten(true);
}

}  // namespace

std::unique_ptr<IBatcher> BuildLegacyTestBatcher(const TrainingConfiguration& config, const DatasetHandle& dataset,
                                                 int batch_size) {
    auto test = std::make_unique<DatasetBatcher>(dataset, batch_size, DatasetSplit::Test, false, false,
                                                 config.num_workers, static_cast<uint32_t>(config.dataloader_seed));
    ApplyLegacyLabelAndInputSettings(config, *test);
    return std::make_unique<DatasetBatcherAdapter>(std::move(test));
}

ExternalTestSource LegacyTestSource(DatasetHandle dataset) {
    ExternalTestSource source;
    source.make_batcher = [dataset = std::move(dataset)](const TrainingConfiguration& config, int batch_size) {
        return BuildLegacyTestBatcher(config, dataset, batch_size);
    };
    return source;
}

}  // namespace cyxwiz
