// Device-resident training features (TOFIX178 S0-b): a batcher that keeps its
// converted, normalised rows on the device gives exactly the batches of one
// that prepares every batch on the host - same rows, same order, same values,
// same labels - over shuffled epochs, for training and validation splits, with
// class balancing, mixed column types and a column in several chunks.
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "core/arrow_dataset.h"
#include "role_transform_test_util.h"
#include "core/dataset_batcher.h"
#include "core/parquet_arrow_batcher.h"
#include "core/parquet_backed_dataset.h"
#include "core/prefetch_batcher.h"
#include "oracle/oracle_test.h"

#include <cyxwiz/memory_manager.h>

#include <stdexcept>
#include <arrayfire.h>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

template <typename Builder, typename T>
std::shared_ptr<arrow::Array> Column(const std::vector<T>& values) {
    Builder builder;
    for (const T& v : values) (void)builder.Append(v);
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return out;
}

std::shared_ptr<arrow::Table> MakeTable(int64_t rows) {
    std::mt19937 rng(1782);
    std::uniform_int_distribution<int> pixel(0, 255), offset(-50, 50);
    std::normal_distribution<double> normal(0.0, 3.0);
    std::vector<uint8_t> a(rows);
    std::vector<int64_t> b(rows), label(rows);
    std::vector<float> c(rows);
    std::vector<double> d(rows);
    for (int64_t r = 0; r < rows; ++r) {
        a[r] = static_cast<uint8_t>(pixel(rng));
        b[r] = offset(rng);
        c[r] = static_cast<float>(normal(rng));
        d[r] = normal(rng) * 10.0;
        label[r] = r % 7 == 0 ? 2 : (r % 3 == 0 ? 1 : 0);  // imbalanced classes
    }
    // Column `d` in three chunks (the CSV reader splits large files).
    const int64_t third = rows / 3;
    std::vector<std::shared_ptr<arrow::Array>> d_chunks;
    for (int part = 0; part < 3; ++part) {
        const int64_t begin = part * third, end = part == 2 ? rows : begin + third;
        d_chunks.push_back(Column<arrow::DoubleBuilder>(std::vector<double>(d.begin() + begin, d.begin() + end)));
    }
    auto schema = arrow::schema({arrow::field("a", arrow::uint8()), arrow::field("b", arrow::int64()),
                                 arrow::field("c", arrow::float32()), arrow::field("d", arrow::float64()),
                                 arrow::field("label", arrow::int64())});
    return arrow::Table::Make(schema, {std::make_shared<arrow::ChunkedArray>(Column<arrow::UInt8Builder>(a)),
                                       std::make_shared<arrow::ChunkedArray>(Column<arrow::Int64Builder>(b)),
                                       std::make_shared<arrow::ChunkedArray>(Column<arrow::FloatBuilder>(c)),
                                       std::make_shared<arrow::ChunkedArray>(d_chunks),
                                       std::make_shared<arrow::ChunkedArray>(Column<arrow::Int64Builder>(label))});
}

void CompareTensors(const cyxwiz::Tensor& resident, const cyxwiz::Tensor& host, const std::string& what) {
    Check(resident.Shape() == host.Shape(), what + ": shape");
    if (resident.Shape() != host.Shape()) return;
    const float* r = resident.ReadData<float>();
    const float* h = host.ReadData<float>();
    size_t differ = 0;
    for (size_t i = 0; i < host.NumElements(); ++i) differ += r[i] != h[i] ? 1 : 0;  // bit-identical
    Check(differ == 0, what + ": " + std::to_string(differ) + " values differ");
}

void CompareRuns(const std::shared_ptr<cyxwiz::ArrowDataset>& dataset, bool training, float val_split,
                 bool balance, const std::string& name) {
    const auto make = [&](bool resident) {
        auto batcher = std::make_unique<cyxwiz::ArrowDatasetBatcher>(
            dataset, "label", 64, true, 0.7f, training, "", 0, 0,
            training ? cyxwiz::BatcherPhase::Train : cyxwiz::BatcherPhase::Val, val_split, 1234u, balance,
            balance ? "oversample" : "none", "max", 99u);
        batcher->SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::OneHotTargets(3), 3.5f, 17.25f));
        batcher->SetDeviceResidentFeatures(resident);
        return batcher;
    };
    auto resident = make(true);
    auto host = make(false);
    for (int epoch = 0; epoch < 2; ++epoch) {
        resident->Reset();
        host->Reset();
        size_t batches = 0;
        while (!host->IsEpochComplete()) {
            Check(!resident->IsEpochComplete(), name + ": the resident batcher ended early");
            const cyxwiz::Batch r = resident->GetNextBatch();
            const cyxwiz::Batch h = host->GetNextBatch();
            const std::string what = name + " epoch " + std::to_string(epoch) + " batch " + std::to_string(batches);
            Check(r.size == h.size && r.size > 0, what + ": size");
            Check(r.row_ids == h.row_ids, what + ": rows and order");
            CompareTensors(r.data, h.data, what + " data");
            CompareTensors(r.labels, h.labels, what + " labels");
            ++batches;
        }
        Check(resident->IsEpochComplete(), name + ": the resident batcher has more batches");
        Check(batches > 1, name + ": several batches per epoch");
    }
}

void CheckParquetResume(bool benchmark) {
    const auto file = std::filesystem::temp_directory_path() /
                      ("resume_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet");
    auto table = MakeTable(301);
    {
        auto output = arrow::io::FileOutputStream::Open(file.string());
        if (!output.ok() || !parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 13).ok() ||
            !(*output)->Close().ok()) {
            Check(false, "write multi-group Parquet fixture");
            return;
        }
    }
    const auto limit = std::numeric_limits<size_t>::max();
    auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "resume_memory");
    cyxwiz::ArrowDatasetBatcher huge(memory, "label", limit, false, 1.0f);
    Check(huge.GetNumBatches() == 1, "in-memory ceiling division with a very large batch");
    cyxwiz::ArrowDatasetBatcher cursor(memory, "label", 8, false, 1.0f);
    cursor.SkipBatches(limit / 8 + 1);
    Check(cursor.IsEpochComplete(), "oversized in-memory skip saturates at epoch end");

    auto disk = cyxwiz::ParquetBackedDataset::Open(file.string(), "resume_disk");
    Check(disk && disk->GetNumRowGroups() == 24, "24 row groups including a partial tail");
    if (disk) {
        using Reader = cyxwiz::ParquetArrowBatcher;
        Reader big(disk, "label", limit, false, 1.0f);
        Check(big.GetNumBatches() == 1, "streamed ceiling division with a very large batch");
        for (const std::string mode : {"ordered", "shuffle", "oversample", "undersample", "weighted_sampler"}) {
            const auto make = [&] {
                auto src = std::make_unique<Reader>(disk, "label", 8, mode != "ordered", 1.0f);
                src->SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::OneHotTargets(3), 3.5f, 17.25f));
                if (mode != "ordered" && mode != "shuffle")
                    src->SetClassBalancing(mode, mode == "undersample" ? "min" : "max", 99u);
                return src;
            };
            auto full = make();
            auto resumed = make();
            resumed->BeginEpoch(5678);
            (void)resumed->GetNextBatch();
            full->BeginEpoch(1234);
            resumed->BeginEpoch(1234);
            constexpr size_t skip = 7;
            for (size_t i = 0; i < skip; ++i) (void)full->GetNextBatch();
            resumed->SkipBatches(skip);
            size_t batches = skip, rows = skip * 8;
            while (!full->IsEpochComplete()) {
                const auto a = full->GetNextBatch();
                const auto b = resumed->GetNextBatch();
                const auto tag = mode + " after resume, batch " + std::to_string(batches);
                Check(a.size && a.size == b.size && a.last == b.last && a.row_ids == b.row_ids, tag);
                if (!a.size || a.size != b.size) break;
                CompareTensors(a.data, b.data, tag + " features");
                CompareTensors(a.labels, b.labels, tag + " labels");
                rows += a.size;
                ++batches;
            }
            Check(batches == full->GetNumBatches() && rows == full->GetNumSamples() && resumed->IsEpochComplete(),
                  mode + " accounts for the final batch");
            resumed->SetDropLast(true);
            resumed->BeginEpoch(1234);
            resumed->SkipBatches(limit);
            Check(resumed->IsEpochComplete(), mode + " skip past last full batch");
        }
        Reader invalid(disk, "label", 8, false, 1.0f);
        invalid.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
        bool rejected = false;
        try { invalid.SkipBatches(1); } catch (const std::exception&) { rejected = true; }
        Check(rejected, "a skipped batch must still check the target width");
        if (benchmark) {
            Reader src(disk, "label", 4, true, 1.0f);
            src.SetRoleTransform(cyxwiz::test::OneHotTargets(3));
            for (int i = 0; i < 12; ++i) {
                src.BeginEpoch(31);
                const auto start = std::chrono::steady_clock::now();
                if (i % 2) src.SkipBatches(68);
                else for (int j = 0; j < 68; ++j) (void)src.GetNextBatch();
                const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
                std::cout << (i % 2 ? "skip" : "read") << " 68 batches ms " << ms.count() << '\n';
            }
        }
    }
    disk.reset();
    std::filesystem::remove(file);
}

void CheckBalanceLimits() {
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(MakeTable(21), "balance_limits");
    const auto file = std::filesystem::temp_directory_path() /
                      ("balance_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet");
    if (!dataset->ExportParquet(file.string(), false)) {
        Check(false, "write the balance fixture");
        return;
    }
    {
        auto disk = cyxwiz::ParquetBackedDataset::Open(file.string(), "balance_on_disk");
        Check(disk != nullptr, "open balance fixture");
        if (disk) {
            cyxwiz::ParquetArrowBatcher source(disk, "label", 8, false, 1.0f);
            source.SetClassBalancing("oversample", "12", 99u);
            Check(source.GetNumSamples() == 36, "Parquet counts 12 draws per class");
            const auto limit = std::to_string(std::numeric_limits<size_t>::max());
            for (const auto& target : {limit, limit + "0"}) {
                bool rejected = false;
                try {
                    cyxwiz::ArrowDatasetBatcher bad(dataset, "label", 8, false, 1.0f, true, "", 0, 0,
                                                    cyxwiz::BatcherPhase::Train, 0.0f, 1234u, true, "oversample",
                                                    target, 99u);
                } catch (const std::overflow_error&) {
                    rejected = true;
                }
                Check(rejected, "Arrow refuses an overflowing balance target or epoch");
                rejected = false;
                try {
                    source.SetClassBalancing("oversample", target, 99u);
                } catch (const std::overflow_error&) {
                    rejected = true;
                }
                Check(rejected, "Parquet refuses an overflowing balance target or epoch");
            }
        }
    }
    std::filesystem::remove(file);
}

void CheckBalance(bool benchmark) {
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(MakeTable(benchmark ? 250000 : 21), "balance_test");
    for (const std::string mode : {"oversample", "undersample", "weighted_sampler"}) {
        cyxwiz::ArrowDatasetBatcher source(dataset, "label", 8, false, 1.0f, true, "", 0, 0,
                                          cyxwiz::BatcherPhase::Train, 0.0f, 1234u, true, mode,
                                          mode == "undersample" ? "min" : "max", 99u);
        source.SetDeviceResidentFeatures(false);
        source.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        if (benchmark) {
            source.BeginEpoch(33);
            for (int i = 0; i < 7; ++i) {
                const auto start = std::chrono::steady_clock::now();
                source.BeginEpoch(34 + i);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                std::printf("balance mode=%s samples=%zu ms=%.3f\n", mode.c_str(), source.GetNumSamples(),
                            std::chrono::duration<double, std::milli>(elapsed).count());
            }
            continue;
        }
        const auto order = [&](uint64_t seed) {
            source.BeginEpoch(seed);
            std::vector<int64_t> ids;
            while (!source.IsEpochComplete()) {
                const auto batch = source.GetNextBatch();
                ids.insert(ids.end(), batch.row_ids.begin(), batch.row_ids.end());
            }
            return ids;
        };
        const auto ids = order(34);
        Check(ids.size() == (mode == "oversample" ? 36 : mode == "undersample" ? 9 : 21), mode + " epoch size");
        Check(ids != order(35) && ids == order(34), mode + " must replay the same epoch after another draw");
        std::cout << "replay " << mode;
        for (auto row : ids) std::cout << ' ' << row;
        std::cout << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_arrow_batcher_resident")) {
        std::cerr << "the requested device could not be activated\n";
        return 1;
    }
    CheckParquetResume(argc == 2 && std::string(argv[1]) == "--benchmark-resume");
    CheckBalanceLimits();
    CheckBalance(argc == 2 && std::string(argv[1]) == "--benchmark-balance");
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(MakeTable(1000), "resident_test");
    CompareRuns(dataset, true, 0.0f, false, "train");
    CompareRuns(dataset, true, 0.15f, false, "train with a validation share");
    CompareRuns(dataset, false, 0.15f, false, "validation");
    CompareRuns(dataset, true, 0.0f, true, "train, classes balanced");

    // On a GPU the resident rows are on the device only: the batcher keeps no
    // copy of them in host memory for the run (it kept one as large as the
    // data). ArrayFire's CPU backend keeps them in memory by design.
    if (af::getActiveBackend() != AF_BACKEND_CPU) {
        const auto kept_after_a_batch = [&](bool resident) {
            auto batcher = std::make_unique<cyxwiz::ArrowDatasetBatcher>(
                dataset, "label", 64, true, 0.7f, true, "", 0, 0, cyxwiz::BatcherPhase::Train, 0.0f, 1234u, false,
                "none", "max", 99u);
            batcher->SetDeviceResidentFeatures(resident);
            batcher->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            const size_t before = cyxwiz::MemoryManager::GetAllocatedBytes();
            batcher->Reset();
            { const cyxwiz::Batch first = batcher->GetNextBatch(); }
            return std::make_pair(cyxwiz::MemoryManager::GetAllocatedBytes() - before, std::move(batcher));
        };
        const auto resident = kept_after_a_batch(true);
        const auto host = kept_after_a_batch(false);
        const size_t least_data_bytes = 600 * 4 * sizeof(float);  // 700 training rows of 4 features
        Check(resident.first < host.first + least_data_bytes,
              "the resident rows have no copy in host memory for the run (the resident batcher holds " +
                  std::to_string(resident.first) + " bytes, the per-batch one " + std::to_string(host.first) + ")");
    }

    // Local Debug's picked row (TOFIX178 6.0b): row N as validation sees it,
    // whatever the batcher's part or shuffle - the same values as that row in
    // its validation batch - with the part it falls in.
    {
        const auto make = [&](bool training, bool balance) {
            auto batcher = std::make_unique<cyxwiz::ArrowDatasetBatcher>(
                dataset, "label", 64, true, 0.7f, training, "", 0, 0,
                training ? cyxwiz::BatcherPhase::Train : cyxwiz::BatcherPhase::Val, 0.15f, 1234u, balance,
                balance ? "oversample" : "none", "max", 99u);
            batcher->SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::OneHotTargets(3), 3.5f, 17.25f));
            batcher->Reset();
            return batcher;
        };
        auto val = make(false, false);
        auto train = make(true, true);
        const cyxwiz::Batch batch = val->GetNextBatch();
        const size_t row = static_cast<size_t>(batch.row_ids[3]);
        const size_t width = batch.data.Shape()[1], classes = batch.labels.Shape()[1];
        for (cyxwiz::ArrowDatasetBatcher* source : {val.get(), train.get()}) {
            const auto picked = source->GetSourceSamples({row});
            Check(picked && picked->size == 1 && picked->data.Shape() == std::vector<size_t>({1, width}),
                  "a picked row is one [1, features] sample");
            if (!picked) continue;
            const float* p = picked->data.ReadData<float>();
            const float* v = batch.data.ReadData<float>() + 3 * width;
            const float* pl = picked->labels.ReadData<float>();
            const float* vl = batch.labels.ReadData<float>() + 3 * classes;
            bool same = picked->row_ids == std::vector<int64_t>{static_cast<int64_t>(row)};
            for (size_t i = 0; i < width; ++i) same = same && p[i] == v[i];
            for (size_t i = 0; i < classes; ++i) same = same && pl[i] == vl[i];
            Check(same, "a picked row has its validation batch values, from either part's batcher");
        }
        Check(val->SourceSamplePart(row) == cyxwiz::BatcherPhase::Val, "the picked row is in validation");
        Check(!train->SourceSamplePart(row).has_value(), "the train batcher does not hold it");
        bool refused = false;
        try {
            val->GetSourceSamples({1000});
        } catch (const std::out_of_range&) {
            refused = true;
        }
        Check(refused, "a row past the table is refused");
    }

    // Training prefetches batches on a worker thread (PrefetchBatcher): the
    // resident features are built and looked up there, on the training device.
    {
        auto resident = std::make_shared<cyxwiz::ArrowDatasetBatcher>(dataset, "label", 64, true, 0.7f, true, "", 0, 0,
                                                                      cyxwiz::BatcherPhase::Train, 0.0f, 77u);
        resident->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        auto host = std::make_unique<cyxwiz::ArrowDatasetBatcher>(dataset, "label", 64, true, 0.7f, true, "", 0, 0,
                                                                  cyxwiz::BatcherPhase::Train, 0.0f, 77u);
        host->SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        for (cyxwiz::ArrowDatasetBatcher* b : {resident.get(), host.get()}) {
            b->SetRoleTransform(cyxwiz::test::Normalized(cyxwiz::test::OneHotTargets(3), 3.5f, 17.25f));
        }
        host->SetDeviceResidentFeatures(false);
        cyxwiz::PrefetchBatcher prefetched(resident, 3, "resident test");
        for (int epoch = 0; epoch < 2; ++epoch) {
            prefetched.Reset();
            host->Reset();
            size_t batches = 0;
            while (!host->IsEpochComplete()) {
                const cyxwiz::Batch r = prefetched.GetNextBatch();
                const cyxwiz::Batch h = host->GetNextBatch();
                const std::string what = "prefetched epoch " + std::to_string(epoch) + " batch " + std::to_string(batches++);
                Check(r.row_ids == h.row_ids, what + ": rows and order");
                // The queue passes on the source's mark (TOFIX242 2.1c): the
                // worker may not have reached the end when the last one is taken.
                Check(r.last == h.last && h.last == host->IsEpochComplete(), what + ": only the final batch is last");
                CompareTensors(r.data, h.data, what + " data");
                CompareTensors(r.labels, h.labels, what + " labels");
            }
            Check(batches > 1, "prefetched: several batches");
        }
    }
    // Column roles keep columns out of the features (TOFIX129 D7a G1): with
    // `b` an ID and `d` ignored, a batch is 2 wide; the label and an unknown
    // name change nothing.
    {
        auto kept = std::make_unique<cyxwiz::ArrowDatasetBatcher>(dataset, "label", 64, false, 0.7f, true, "", 0, 0,
                                                                  cyxwiz::BatcherPhase::Train, 0.0f, 77u);
        kept->SetDeviceResidentFeatures(false);
        kept->SetRoleTransform(cyxwiz::test::Excluding(cyxwiz::test::OneHotTargets(3), {"b", "d", "label", "nope"}));
        kept->Reset();
        const cyxwiz::Batch batch = kept->GetNextBatch();
        const auto& shape = batch.data.Shape();
        Check(shape.size() == 2 && shape[1] == 2, "excluded columns leave a 2-wide feature batch (got " +
                                                      std::to_string(shape.size() > 1 ? shape[1] : 0) + ")");
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "resident features give the host batches exactly: train, validation, balanced, prefetched, 2 epochs each; "
                 "roles keep columns out\n";
    return 0;
}
