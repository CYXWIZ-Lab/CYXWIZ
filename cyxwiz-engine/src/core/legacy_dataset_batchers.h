#pragma once

// Engine-side batchers for the pre-Arrow DataRegistry DatasetHandle datasets.
// Only Run Test reads them now: training refuses a dataset no Data Input
// loaded (TOFIX242 2.3d, Q10). The test executor only runs IBatchers; this
// adapts the Engine's own dataset type to it (TOFIX118 P2), with the legacy
// normalization, label modes and flattening. Goes with Run Test's move onto
// the shared evaluation (TOFIX242 2.3e, F3).

#include "data_registry.h"
#include "dataset_batcher.h"
#include "graph_compiler.h"
#include "test_executor.h"

#include <memory>

namespace cyxwiz {

// IBatcher view of a DatasetBatcher (one fixed split).
class DatasetBatcherAdapter final : public IBatcher {
public:
    explicit DatasetBatcherAdapter(std::unique_ptr<DatasetBatcher> batcher);

    Batch GetNextBatch() override { return batcher_->GetNextBatch(); }
    void Reset() override { batcher_->Reset(); }
    bool IsEpochComplete() const override { return batcher_->IsEpochComplete(); }
    size_t GetNumBatches() const override { return batcher_->GetNumBatches(); }
    size_t GetNumSamples() const override { return batcher_->GetNumSamples(); }
    void SetNormalization(float mean, float std_dev) override { batcher_->SetLegacyNormalization(mean, std_dev); }
    void SetOneHotEncoding(size_t num_classes) override { batcher_->SetLegacyOneHotEncoding(num_classes); }
    void SetFlatten(bool flatten) override { batcher_->SetFlatten(flatten); }

    DatasetBatcher& Inner() { return *batcher_; }

private:
    std::unique_ptr<DatasetBatcher> batcher_;
};

// Test-split batcher for a DatasetHandle.
std::unique_ptr<IBatcher> BuildLegacyTestBatcher(const TrainingConfiguration& config, const DatasetHandle& dataset,
                                                 int batch_size);
ExternalTestSource LegacyTestSource(DatasetHandle dataset);

}  // namespace cyxwiz
