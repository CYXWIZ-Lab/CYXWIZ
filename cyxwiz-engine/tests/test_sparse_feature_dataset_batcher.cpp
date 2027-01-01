#include "oracle/oracle_test.h"
#include "core/model_input_normalization.h"
#include "role_transform_test_util.h"
#include "core/prefetch_batcher.h"
#include "core/sparse_feature_dataset.h"
#include "core/sparse_feature_dataset_batcher.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <limits>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::shared_ptr<cyxwiz::SparseFeatureDataset> MakeDataset(
    bool null_second_label = false) {
    arrow::Int32Builder labels_builder;
    Check(labels_builder.Append(0).ok(), "label append failed");
    if (null_second_label) {
        Check(labels_builder.AppendNull().ok(), "null label append failed");
    } else {
        Check(labels_builder.Append(0).ok(), "label append failed");
    }
    Check(labels_builder.AppendValues({0, 0, 1, 1}).ok(),
          "label append failed");
    auto labels = labels_builder.Finish();
    Check(labels.ok(), labels.status().ToString());

    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = null_second_label ? "sparse_null_label" : "sparse_batch";
    contents.num_rows = 6;
    contents.num_features = 4;
    contents.row_offsets = {0, 1, 2, 2, 3, 4, 6};
    contents.column_indices = {0, 1, 2, 3, 0, 3};
    contents.values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    contents.feature_names = {"alpha", "beta", "delta", "gamma"};
    contents.labels = std::make_shared<arrow::ChunkedArray>(
        labels.ValueOrDie());
    contents.label_name = "y";
    auto dataset = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
    Check(dataset.ok(), dataset.status().ToString());
    return dataset.ValueOrDie();
}

void CheckNear(float actual, float expected, const std::string& message) {
    Check(std::fabs(actual - expected) < 1e-6f, message);
}

void TestDenseBatchAndLabelModes() {
    auto dataset = MakeDataset();
    {
        // A label is never read in a guessed form: no role transform, no batch.
        cyxwiz::SparseFeatureDatasetBatcher unset(dataset, 2, false, 1.0f, true);
        std::string refusal;
        try {
            (void)unset.GetNextBatch();
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("target form") != std::string::npos,
              "a sparse batcher without a role transform refuses its first batch");
    }
    cyxwiz::SparseFeatureDatasetBatcher batcher(
        dataset, 2, false, 1.0f, true);
    batcher.SkipBatches(std::numeric_limits<size_t>::max() / 2 + 1);
    Check(batcher.IsEpochComplete(), "oversized sparse skip reaches the end");
    batcher.Reset();
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(batcher.GetNumSamples() == 6 && batcher.GetNumBatches() == 3,
          "full split shape mismatch");
    Check(batcher.GetDenseBatchMemoryEstimate().raw_output_bytes == 32 &&
              batcher.GetDenseBatchMemoryEstimate().estimated_peak_bytes == 64,
          "batch memory estimate must cover host and Tensor copies");
    batcher.SetBatchInspectionEnabled(true);
    auto batch = batcher.GetNextBatch();
    Check(batch.IsValid() && batch.size == 2,
          "first sparse batch should be valid");
    Check(batch.data.Shape() == std::vector<size_t>({2, 4}),
          "dense batch shape mismatch");
    const auto* data = batch.data.ReadData<float>();
    const std::vector<float> expected = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 2.0f, 0.0f, 0.0f,
    };
    for (size_t index = 0; index < expected.size(); ++index) {
        CheckNear(data[index], expected[index], "dense batch value mismatch");
    }
    Check(batch.inspection.available &&
              batch.inspection.feature_column_count == 4 &&
              batch.inspection.feature_columns_preview[0].name == "alpha" &&
              batch.inspection.feature_columns_preview[0].source_dtype ==
                  "float32 (CSR)",
          "sparse batch inspection truth mismatch");
    Check(batch.labels.Shape() == std::vector<size_t>({2}) &&
              batch.labels.GetDataType() == cyxwiz::DataType::Int32,
          "class-index label mode mismatch");

    batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
    batcher.Reset();
    batch = batcher.GetNextBatch();
    Check(batch.labels.Shape() == std::vector<size_t>({2, 2}),
          "one-hot label shape mismatch");
    const auto* one_hot = batch.labels.ReadData<float>();
    CheckNear(one_hot[0], 1.0f, "one-hot class zero mismatch");
    CheckNear(one_hot[1], 0.0f, "one-hot class one mismatch");

    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    batcher.Reset();
    batch = batcher.GetNextBatch();
    Check(batch.labels.GetDataType() == cyxwiz::DataType::Int32,
          "class-index labels must be int32");

    batcher.SetRoleTransform(cyxwiz::test::FloatTargets());
    batcher.Reset();
    batch = batcher.GetNextBatch();
    Check(batch.labels.Shape() == std::vector<size_t>({2, 1}) &&
              batch.labels.GetDataType() == cyxwiz::DataType::Float32,
          "scalar label mode mismatch");

    batcher.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::FloatTargets(), 1.0f, 2.0f));
    batcher.Reset();
    batch = batcher.GetNextBatch();
    data = batch.data.ReadData<float>();
    CheckNear(data[0], 0.0f, "nonzero normalization mismatch");
    CheckNear(data[1], -0.5f, "implicit zero normalization mismatch");

    // A std of 0: divided by 1, the mean still subtracted, as the helper
    // that scales raw rows outside training does (normalize_divisor.h).
    cyxwiz::SparseFeatureDatasetBatcher raw_rows(dataset, 2, false, 1.0f, true);
    raw_rows.SetRoleTransform(cyxwiz::test::FloatTargets());
    const auto raw_batch = raw_rows.GetNextBatch();
    cyxwiz::GraphPreprocessingConfig std_zero;
    std_zero.has_normalization = true;
    std_zero.norm_mean = 1.0f;
    std_zero.norm_std = 0.0f;
    const cyxwiz::Tensor want = cyxwiz::NormalizeModelInput(raw_batch.data, std_zero, {4});
    batcher.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::FloatTargets(), 1.0f, 0.0f));
    batcher.Reset();
    batch = batcher.GetNextBatch();
    data = batch.data.ReadData<float>();
    const float* want_data = want.ReadData<float>();
    Check(batch.data.NumElements() == want.NumElements(), "std 0: the same rows");
    for (size_t i = 0; i < want.NumElements(); ++i)
        CheckNear(data[i], want_data[i], "std 0: the sparse batcher and the helper scale alike");
    CheckNear(data[0], 0.0f, "std 0: (1 - 1) / 1");
    CheckNear(data[1], -1.0f, "std 0: (0 - 1) / 1");

    cyxwiz::SparseFeatureDatasetBatcher sparse_output(
        dataset, 2, false, 1.0f, true);

    sparse_output.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    sparse_output.SetSparseFeatureOutput(true);
    auto sparse_batch = sparse_output.GetNextBatch();
    Check(sparse_batch.HasSparseFeatures(),
          "direct sparse output must carry a typed CSR batch");
    Check(sparse_batch.data.Shape().empty(),
          "direct sparse output must not allocate a dense input Tensor");
    const auto& sparse = *sparse_batch.sparse_features;
    Check(sparse.rows == 2 && sparse.columns == 4 &&
              sparse.row_offsets == std::vector<int32_t>({0, 1, 2}) &&
              sparse.column_indices == std::vector<int32_t>({0, 1}) &&
              sparse.values == std::vector<float>({1.0f, 2.0f}),
          "direct sparse output CSR contents mismatch");

    cyxwiz::SparseFeatureDatasetBatcher zero_mean_normalized(
        dataset, 2, false, 1.0f, true);

    zero_mean_normalized.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    zero_mean_normalized.SetRoleTransform(
        cyxwiz::test::Normalized(cyxwiz::test::ClassIndexTargets(), 0.0f, 2.0f));
    zero_mean_normalized.SetSparseFeatureOutput(true);
    sparse_batch = zero_mean_normalized.GetNextBatch();
    Check(sparse_batch.HasSparseFeatures() &&
              sparse_batch.sparse_features->values ==
                  std::vector<float>({0.5f, 1.0f}),
          "zero-mean normalization must preserve CSR sparsity");

    cyxwiz::SparseFeatureDatasetBatcher nonzero_mean_normalized(
        dataset, 2, false, 1.0f, true);

    nonzero_mean_normalized.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    nonzero_mean_normalized.SetRoleTransform(
        cyxwiz::test::Normalized(cyxwiz::test::ClassIndexTargets(), 1.0f, 2.0f));
    nonzero_mean_normalized.SetSparseFeatureOutput(true);
    sparse_batch = nonzero_mean_normalized.GetNextBatch();
    Check(!sparse_batch.HasSparseFeatures() &&
              sparse_batch.data.Shape() == std::vector<size_t>({2, 4}),
          "non-zero mean normalization must preserve numerical truth via dense output");
}

void TestSplitsDropLastShuffleAndBalancing() {
    auto dataset = MakeDataset();
    cyxwiz::SparseFeatureDatasetBatcher train(
        dataset, 2, false, 0.5f, true, cyxwiz::BatcherPhase::Train, 0.33f);
    train.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::SparseFeatureDatasetBatcher val(
        dataset, 2, false, 0.5f, false, cyxwiz::BatcherPhase::Val, 0.33f);
    val.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::SparseFeatureDatasetBatcher test(
        dataset, 2, false, 0.5f, false, cyxwiz::BatcherPhase::Test, 0.33f);
    test.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(train.GetNumSamples() == 3 && val.GetNumSamples() == 1 &&
              test.GetNumSamples() == 2,
          "train/val/test split semantics mismatch");

    cyxwiz::SparseFeatureDatasetBatcher drop_last(
        dataset, 4, false, 1.0f, true);

    drop_last.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    drop_last.SetDropLast(true);
    Check(drop_last.GetNumBatches() == 1, "drop-last batch count mismatch");
    Check(drop_last.GetNextBatch().size == 4 && drop_last.IsEpochComplete(),
          "drop-last completion mismatch");

    cyxwiz::SparseFeatureDatasetBatcher first(
        dataset, 3, true, 1.0f, true,
        cyxwiz::BatcherPhase::Train, 0.0f, 77);

    first.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::SparseFeatureDatasetBatcher second(
        dataset, 3, true, 1.0f, true,
        cyxwiz::BatcherPhase::Train, 0.0f, 77);
    second.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto first_batch = first.GetNextBatch();
    const auto second_batch = second.GetNextBatch();
    const auto* first_data = first_batch.data.ReadData<float>();
    const auto* second_data = second_batch.data.ReadData<float>();
    for (size_t index = 0; index < 12; ++index) {
        CheckNear(first_data[index], second_data[index],
                  "equal shuffle seeds must reproduce order");
    }

    cyxwiz::SparseFeatureDatasetBatcher oversample(
        dataset, 2, false, 1.0f, true,
        cyxwiz::BatcherPhase::Train, 0.0f, 42,
        true, "oversample", "max", 91);

    oversample.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(oversample.GetNumSamples() == 8,
          "oversampling should match the majority class");
    cyxwiz::SparseFeatureDatasetBatcher weighted(
        dataset, 2, false, 1.0f, true,
        cyxwiz::BatcherPhase::Train, 0.0f, 42,
        true, "weighted_sampler", "max", 91);
    weighted.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(weighted.GetNumSamples() == 6,
          "weighted sampling must preserve epoch length");

    cyxwiz::SparseFeatureDatasetBatcher stratified(
        dataset, 6, true, 0.5f, true,
        cyxwiz::BatcherPhase::Train, 0.25f, 123,
        false, "none", "max", 42, {}, true);

    stratified.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    const auto stratified_batch = stratified.GetNextBatch();
    Check(stratified_batch.size == 3,
          "stratified train split size mismatch");
    const auto* stratified_labels =
        stratified_batch.labels.ReadData<int32_t>();
    size_t zeros = 0;
    size_t ones = 0;
    for (size_t row = 0; row < stratified_batch.size; ++row) {
        zeros += stratified_labels[row] == 0 ? 1 : 0;
        ones += stratified_labels[row] == 1 ? 1 : 0;
    }
    Check(zeros == 2 && ones == 1,
          "stratified split must preserve per-class proportions");
}

void TestFileOrderSplitRatios() {
    auto dataset = MakeDataset();
    const auto refuses = [&](float train, float val) {
        try {
            cyxwiz::SparseFeatureDatasetBatcher batcher(dataset, 2, false, train, true,
                cyxwiz::BatcherPhase::Train, val);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find("split ratios") != std::string::npos;
        }
        return false;
    };
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
        Check(refuses(invalid, 0.25f) && refuses(0.5f, invalid), "reject non-finite file-order split ratios");
    }
    cyxwiz::SparseFeatureDatasetBatcher full(dataset, 2, false, 2.0f, true);
    Check(full.PartRows() == std::vector<int64_t>({0, 1, 2, 3, 4, 5}),
          "finite file-order shares still clamp to the dataset");
}

void TestSparseBalanceRangeAndReplay() {
    auto dataset = MakeDataset();
    const auto make = [&](const std::string& mode, const std::string& target) {
        return cyxwiz::SparseFeatureDatasetBatcher(dataset, 8, false, 1.0f, true,
            cyxwiz::BatcherPhase::Train, 0.0f, 42, true, mode, target, 91);
    };
    const std::string limit = std::to_string((std::numeric_limits<size_t>::max)());
    for (const auto& target : {limit + "0", limit}) {
        bool overflow = false;
        try {
            (void)make("oversample", target);
        } catch (const std::overflow_error&) {
            overflow = true;
        }
        Check(overflow, "reject an unrepresentable balance target or epoch before drawing rows");
    }

    const auto draw = [&](const std::string& mode, const std::string& target, size_t count) {
        auto batcher = make(mode, target);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        batcher.BeginEpoch(707);
        auto rows = batcher.GetNextBatch().row_ids;
        Check(rows.size() == count && batcher.IsEpochComplete(), "balanced epoch length");
        batcher.BeginEpoch(708);
        (void)batcher.GetNextBatch();
        batcher.BeginEpoch(707);
        Check(batcher.GetNextBatch().row_ids == rows &&
                  batcher.PartRows() == std::vector<int64_t>({0, 1, 2, 3, 4, 5}),
              "seeded balancing replays the row order without changing the source partition");
        return rows;
    };
    const auto over = draw("oversample", "4", 8);
    const auto under = draw("undersample", "min", 4);
    Check(under == std::vector<int64_t>({over[0], over[1], over[4], over[5]}) &&
              over[4] == over[6] && over[5] == over[7],
          "under- and oversampling use the same ordered draws within each class");
    (void)draw("weighted_sampler", "max", 6);
}

void TestSparseRoleReplacement() {
    using namespace cyxwiz;
    SparseFeatureDatasetBatcher batcher(MakeDataset(), 4, false, 1.0f, true);
    batcher.SetSparseFeatureOutput(true);
    auto transformed = test::Normalized(test::FloatTargets(1), 1.0f, 2.0f);
    transformed.target_offsets = {-2.0};
    transformed.target_scales = {4.0};
    batcher.SetRoleTransform(transformed);
    auto batch = batcher.GetNextBatch();
    Check(!batch.HasSparseFeatures(), "centering requires a dense batch");
    CheckNear(batch.data.ReadData<float>()[1], -0.5f, "centered implicit zero");
    CheckNear(batch.labels.ReadData<float>()[0], 0.5f, "scaled target");

    batcher.SetRoleTransform(test::ClassIndexTargets());
    batcher.Reset();
    batch = batcher.GetNextBatch();
    Check(batch.HasSparseFeatures() && batch.sparse_features->values == std::vector<float>({1, 2, 3}),
          "clearing normalization restores the requested CSR features");
    Check(batch.labels.Shape() == std::vector<size_t>({4}) &&
              batch.labels.ReadData<int32_t>()[0] == 0, "changing roles removes the target transform");

    const auto reject = [&](const RoleTransform& bad) {
        try {
            batcher.SetRoleTransform(bad);
            Check(false, "invalid sparse role was accepted");
        } catch (const std::invalid_argument&) {
            Check(batcher.GetRoleTransform() && batcher.GetRoleTransform()->form == TargetForm::ClassIndex,
                  "a refused replacement must not publish the invalid role");
        }
    };
    reject(test::OneHotTargets(0));
    reject(test::Normalized(test::FloatTargets(), std::numeric_limits<float>::infinity(), 2.f));
    transformed.target_scales = {0.0};
    reject(transformed);
    transformed.target_scales.clear();
    reject(transformed);
    batch = batcher.GetNextBatch();
    Check(batch.last && batch.size == 2 && batch.HasSparseFeatures() &&
              batch.labels.ReadData<int32_t>()[1] == 1, "failed replacements preserve the partial batch");

    batcher.SetSparseFeatureOutput(false);
    batcher.SetRoleTransform(test::Normalized(test::FloatTargets(), 1.0f, 2.0f));
    batcher.SetRoleTransform(test::OneHotTargets(2));
    batcher.Reset();
    batch = batcher.GetNextBatch();
    Check(!batch.HasSparseFeatures() && batch.data.ReadData<float>()[0] == 1.0f &&
              batch.data.ReadData<float>()[1] == 0.0f, "an explicitly dense route returns raw values again");
    batch = batcher.GetNextBatch();
    const float* labels = batch.labels.ReadData<float>();
    Check(batch.last && batch.labels.Shape() == std::vector<size_t>({2, 2}) &&
              labels[0] == 0 && labels[1] == 1 && labels[2] == 0 && labels[3] == 1,
          "one-hot targets have zeroed inactive entries in a partial batch");
}

void TestSparseTargetRanges() {
    cyxwiz::SparseFeatureDatasetBatcher batcher(MakeDataset(), 2, false, 1.0f, true);
    for (const double offset : {(std::numeric_limits<double>::max)(), (std::numeric_limits<double>::min)()}) {
        auto transformed = cyxwiz::test::FloatTargets(1);
        transformed.target_offsets = {offset};
        transformed.target_scales = {1.0};
        batcher.SetRoleTransform(transformed);
        bool refused = false;
        try {
            (void)batcher.GetNextBatch();
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("Float32") != std::string::npos;
        }
        Check(refused, "a finite scaled target must not narrow to infinity or vanish");
    }
    batcher.SetRoleTransform(cyxwiz::test::OneHotTargets((std::numeric_limits<size_t>::max)() / sizeof(float)));
    bool overflow = false;
    try {
        (void)batcher.GetNextBatch();
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    Check(overflow, "one-hot byte count checked before allocating its output");
    batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    Check(batcher.GetNextBatch().row_ids == std::vector<int64_t>({0, 1}),
          "refused target conversions do not advance the batch cursor");
}

void TestMemoryAndFailurePropagation() {
    auto dataset = MakeDataset();
    cyxwiz::MaterializationMemoryContext context;
    context.snapshot_override = cyxwiz::MaterializationMemorySnapshot{
        1024, 1024, true};
    context.policy.hard_limit_bytes = 63;
    bool blocked = false;
    try {
        cyxwiz::SparseFeatureDatasetBatcher batcher(
            dataset, 2, false, 1.0f, true,
            cyxwiz::BatcherPhase::Train, 0.0f, 42,
            false, "none", "max", 42, context);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    } catch (const std::length_error& error) {
        blocked = std::string(error.what()).find("hard limit") !=
            std::string::npos;
    }
    Check(blocked, "unsafe dense batch memory must fail before allocation");

    cyxwiz::SparseFeatureDatasetBatcher direct_sparse(
        dataset, 2, false, 1.0f, true,
        cyxwiz::BatcherPhase::Train, 0.0f, 42,
        false, "none", "max", 42, context, false, false, true);

    direct_sparse.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    bool refused = false;
    try {
        direct_sparse.SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::FloatTargets(), 1.f, 1.f));
    } catch (const std::length_error&) {
        refused = true;
    }
    Check(refused && direct_sparse.GetRoleTransform()->form == cyxwiz::TargetForm::ClassIndex,
          "refused dense conversion preserves the active role");
    Check(direct_sparse.GetNextBatch().HasSparseFeatures(),
          "direct sparse batches must not be blocked by dense memory limits");

    auto prefetched_source =
        std::make_shared<cyxwiz::SparseFeatureDatasetBatcher>(
            dataset, 2, false, 1.0f, true);

    prefetched_source->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    cyxwiz::PrefetchBatcher sparse_prefetch(
        prefetched_source, 1, "sparse_direct");
    sparse_prefetch.SetSparseFeatureOutput(true);
    Check(sparse_prefetch.GetNextBatch().HasSparseFeatures(),
          "prefetch must propagate direct sparse output configuration");

    auto null_labels = MakeDataset(true);
    cyxwiz::SparseFeatureDatasetBatcher failing(
        null_labels, 2, false, 1.0f, true);
    failing.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
    auto source = std::make_shared<cyxwiz::SparseFeatureDatasetBatcher>(
        std::move(failing));
    cyxwiz::PrefetchBatcher prefetch(source, 1, "sparse_failure");
    bool propagated = false;
    try {
        (void)prefetch.GetNextBatch();
    } catch (const std::runtime_error& error) {
        propagated = std::string(error.what()).find("null label") !=
            std::string::npos;
    }
    Check(propagated,
          "prefetch must propagate sparse batch errors instead of ending epoch");
}

} // namespace

// One split for every phase (TOFIX178 S0-g1): the train batcher shuffles
// and the validation / test batchers do not, yet the split rule is the Data
// Split's, so the three hold disjoint rows that cover the table. (Each phase
// split with its own shuffle flag before, so they could overlap.) A row is
// known by its feature sum: 1, 2, 0, 3, 4, 11.
void TestOneSplitForEveryPhase() {
    auto dataset = MakeDataset();
    const cyxwiz::SparseSplitRule rule{true, true, 17, 0.3f};
    const auto rows_of = [&](bool shuffle, bool training, cyxwiz::BatcherPhase phase) {
        cyxwiz::SparseFeatureDatasetBatcher batcher(dataset, 1, shuffle, 0.5f, training, phase, 0.2f, 99, false,
                                                    "none", "max", 42, {}, false, false, false, rule);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        std::vector<int> sums;
        while (!batcher.IsEpochComplete()) {
            auto batch = batcher.GetNextBatch();
            if (!batch.IsValid()) break;
            const auto* data = batch.data.ReadData<float>();
            float sum = 0.0f;
            for (size_t i = 0; i < 4; ++i) sum += data[i];
            sums.push_back(static_cast<int>(std::lround(sum)));
        }
        return sums;
    };
    auto train = rows_of(true, true, cyxwiz::BatcherPhase::Train);
    const auto val = rows_of(false, false, cyxwiz::BatcherPhase::Val);
    const auto test = rows_of(false, false, cyxwiz::BatcherPhase::Test);
    Check(train.size() == 3 && val.size() == 1 && test.size() == 2, "the split shares are 3 / 1 / 2 rows");
    std::vector<int> all = train;
    all.insert(all.end(), val.begin(), val.end());
    all.insert(all.end(), test.begin(), test.end());
    std::sort(all.begin(), all.end());
    Check(all == std::vector<int>({0, 1, 2, 3, 4, 11}), "train, validation and test are disjoint and cover every row");
}

// Rows by number (TOFIX178 6.0b, Local Debug's picked sample): any row, from
// any phase's batcher, read as validation reads it, with the part it is in.
void TestPickedRows() {
    auto dataset = MakeDataset();
    const cyxwiz::SparseSplitRule rule{true, true, 17, 0.3f};
    const auto make = [&](bool training, cyxwiz::BatcherPhase phase) {
        auto batcher = std::make_unique<cyxwiz::SparseFeatureDatasetBatcher>(
            dataset, 1, false, 0.5f, training, phase, 0.2f, 99, false, "none", "max", 42,
            cyxwiz::MaterializationMemoryContext{}, false, false, false, rule);
        batcher->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        return batcher;
    };
    auto train = make(true, cyxwiz::BatcherPhase::Train);
    auto val = make(false, cyxwiz::BatcherPhase::Val);
    auto test = make(false, cyxwiz::BatcherPhase::Test);
    const std::vector<float> row_sums{1.0f, 2.0f, 0.0f, 3.0f, 4.0f, 11.0f};
    const std::vector<float> labels{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    std::vector<int> per_part(3, 0);
    for (size_t row = 0; row < row_sums.size(); ++row) {
        const auto picked = val->GetSourceSamples({row});
        Check(picked && picked->size == 1 && picked->data.Shape() == std::vector<size_t>({1, 4}),
              "a sparse row is picked by number");
        const auto* data = picked->data.ReadData<float>();
        CheckNear(data[0] + data[1] + data[2] + data[3], row_sums[row], "a picked sparse row holds that row");
        CheckNear(static_cast<float>(picked->labels.ReadData<int32_t>()[0]), labels[row],
                  "a picked sparse row carries its label");
        int parts = 0;
        for (const auto* batcher : {train.get(), val.get(), test.get()}) {
            if (const auto part = batcher->SourceSamplePart(row)) {
                ++parts;
                ++per_part[static_cast<size_t>(*part)];
            }
        }
        Check(parts == 1, "a sparse row is in exactly one part");
    }
    Check(per_part == std::vector<int>({3, 1, 2}), "the picked rows' parts are the split's 3 / 1 / 2");
    bool refused = false;
    try {
        val->GetSourceSamples({row_sums.size()});
    } catch (const std::out_of_range&) {
        refused = true;
    }
    Check(refused, "a row past the dataset is refused");
}

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_sparse_feature_dataset_batcher")) return 1;
    TestDenseBatchAndLabelModes();
    TestSplitsDropLastShuffleAndBalancing();
    TestFileOrderSplitRatios();
    TestSparseBalanceRangeAndReplay();
    TestSparseRoleReplacement();
    TestSparseTargetRanges();
    TestMemoryAndFailurePropagation();
    TestOneSplitForEveryPhase();
    TestPickedRows();
    std::cout << "Sparse feature dataset batcher tests passed\n";
    return 0;
}
