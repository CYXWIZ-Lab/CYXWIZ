// The Data Loader's settings on tables: in memory, on disk (Parquet), sparse,
// as token sequences and as windows of a time series. With none of them set,
// the rows of every batch are the ones recorded before the settings were read
// here; and each setting does what it says, or is refused in words that say
// what to change.

#include "oracle/training_oracle_test.h"
#include "role_transform_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/batch_size_try.h"
#include "../src/core/parquet_arrow_batcher.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/sequence_arrow_batcher.h"
#include "../src/core/sparse_feature_dataset.h"
#include "../src/core/split_row_order.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace test = cyxwiz::test;
using cyxwiz::Batch;
using cyxwiz::BatcherPhase;
using cyxwiz::IBatcher;
using cyxwiz::LoaderSettings;
using cyxwiz::RowOrderSettings;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::string Refusal(const std::function<void()>& act) {
    try {
        act();
    } catch (const std::exception& refused) {
        return refused.what();
    }
    return {};
}

void CheckRefused(const std::function<void()>& act, const std::string& words, const std::string& what) {
    const std::string said = Refusal(act);
    Check(said.find(words) != std::string::npos, what + ": " + (said.empty() ? "not refused" : said));
}

template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> Numbers(int64_t rows, Value value) {
    Builder builder;
    for (int64_t r = 0; r < rows; ++r) (void)builder.Append(static_cast<typename Builder::value_type>(value(r)));
    return builder.Finish().ValueOrDie();
}

int ClassOf(int64_t row) { return row % 7 == 0 ? 2 : row % 3 == 0 ? 1 : 0; }
int PartOf(int64_t row) { return row % 5 == 3 ? 1 : row % 5 == 4 ? 2 : 0; }

// x, the row's number; its class (2 and 1 rare, 0 common); the parts 0 0 0 1 2
// in turn; and, when asked for, how often a row is drawn.
std::shared_ptr<arrow::Table> Rows(int64_t rows, const std::function<double(int64_t)>& weight = {}) {
    arrow::FieldVector fields = {arrow::field("x", arrow::float32()), arrow::field("label", arrow::int64()),
                                 arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8())};
    arrow::ArrayVector columns = {Numbers<arrow::FloatBuilder>(rows, [](int64_t r) { return r; }),
                                  Numbers<arrow::Int64Builder>(rows, ClassOf), Numbers<arrow::Int8Builder>(rows, PartOf)};
    if (weight) {
        fields.push_back(arrow::field("w", arrow::float64()));
        columns.push_back(Numbers<arrow::DoubleBuilder>(rows, weight));
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

// A file of its own each time: an open one is mapped and cannot be written over.
std::shared_ptr<cyxwiz::ParquetBackedDataset> OnDisk(const arrow::Table& table, const fs::path& root, int64_t rows_a_group) {
    static int files = 0;
    const fs::path path = root / ("table_" + std::to_string(++files) + ".parquet");
    auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    const auto written = parquet::arrow::WriteTable(table, arrow::default_memory_pool(), out, rows_a_group,
                                                    parquet::default_writer_properties(),
                                                    parquet::ArrowWriterProperties::Builder().store_schema()->build());
    if (!written.ok()) throw std::runtime_error(written.ToString());
    (void)out->Close();
    return cyxwiz::ParquetBackedDataset::Open(path.string(), path.stem().string());
}

std::shared_ptr<const cyxwiz::SparseFeatureDataset> Sparse(int64_t rows) {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = "sparse";
    contents.num_rows = rows;
    contents.num_features = 1;
    contents.row_offsets.resize(static_cast<size_t>(rows) + 1, 0);
    contents.feature_names = {"x"};
    contents.labels = Rows(rows)->GetColumnByName("label");
    contents.label_name = "label";
    return cyxwiz::SparseFeatureDataset::Create(std::move(contents)).ValueOrDie();
}

using Batches = std::vector<std::vector<int64_t>>;

Batches Pass(IBatcher& batcher) {
    Batches batches;
    while (!batcher.IsEpochComplete()) {
        const Batch batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        batches.push_back(batch.row_ids);
        if (batch.last != batcher.IsEpochComplete()) throw std::logic_error("a batch says wrongly that it is the last");
    }
    return batches;
}

Batches Epoch(IBatcher& batcher, uint64_t seed) {
    if (!batcher.BeginEpoch(seed)) throw std::logic_error("the epoch is not begun from its seed");
    return Pass(batcher);
}

std::string Text(const Batches& batches) {
    std::string text;
    for (const auto& batch : batches) {
        if (!text.empty()) text += '|';
        for (size_t i = 0; i < batch.size(); ++i) text += (i ? " " : "") + std::to_string(batch[i]);
    }
    return text;
}

uint64_t Digest(const Batches& batches) {  // FNV-1a
    uint64_t hash = 14695981039346656037ull;
    for (const unsigned char c : Text(batches)) hash = (hash ^ c) * 1099511628211ull;
    return hash;
}

std::vector<int64_t> Flat(const Batches& batches) {
    std::vector<int64_t> rows;
    for (const auto& batch : batches) rows.insert(rows.end(), batch.begin(), batch.end());
    return rows;
}

std::set<int64_t> Distinct(const Batches& batches) {
    const auto rows = Flat(batches);
    return {rows.begin(), rows.end()};
}

// ---------------------------------------------------------------------------
// As before the settings.

constexpr uint64_t kSeeds[2] = {1234, 9876543210123ull};

// Recorded from the batchers' own orders (commit 218f27465): the 60 rows above
// in batches of 7, seed 11, balance seed 99; the two seeded epochs' rows, and
// one of them written out.
struct Recorded {
    const char* name;
    uint64_t epochs[2];
};
const char* const kFirstRows = "32 46 26 17 20 16 51|2 15 21 50 12 52 41|0 7 1 25 40 31 45|56 6 57 5 11 47 55|36 37 30 22 42 35 27|10";

enum class Kind { Memory, Disk, Sparse, Sequences };

struct Case {
    Recorded recorded;
    Kind kind;
    bool shuffle;
    const char* balance;  // null: off
    const char* target;
    bool drop_last;
    BatcherPhase phase;
};
constexpr auto kTrain = BatcherPhase::Train;
constexpr auto kVal = BatcherPhase::Val;
constexpr auto kTest = BatcherPhase::Test;
const Case kCases[] = {
    {{"in memory, shuffled", {0x1df7b2aeb76e302full, 0xc383a2d78161a6dbull}}, Kind::Memory, true, nullptr, "", false, kTrain},
    {{"in memory, in order", {0xec41c628d727d1fdull, 0xec41c628d727d1fdull}}, Kind::Memory, false, nullptr, "", false, kTrain},
    {{"in memory, Drop last", {0xf43899ad2710c7ceull, 0x66becb0b4bfd8865ull}}, Kind::Memory, true, nullptr, "", true, kTrain},
    {{"in memory, oversampled", {0x17bd1e141e5d93fdull, 0xb8e3e52ab560d58eull}}, Kind::Memory, true, "oversample", "max", false, kTrain},
    {{"in memory, undersampled to the median, Drop last", {0x21669c98c817ac98ull, 0xc30d14f375df4d30ull}}, Kind::Memory, true, "undersample", "median", true, kTrain},
    {{"in memory, weighted by class", {0x21714789820547aaull, 0xf46440565e7b94a9ull}}, Kind::Memory, true, "weighted_sampler", "max", false, kTrain},
    {{"in memory, Validation", {0x7ab97ad51f2110e7ull, 0x7ab97ad51f2110e7ull}}, Kind::Memory, false, nullptr, "", false, kVal},
    {{"in memory, Test", {0xcf2d99c866dbb551ull, 0xcf2d99c866dbb551ull}}, Kind::Memory, false, nullptr, "", false, kTest},
    {{"on disk, shuffled, Drop last", {0xaada82d0bfd2ee12ull, 0x419b91927bfb10dbull}}, Kind::Disk, true, nullptr, "", true, kTrain},
    {{"on disk, oversampled", {0x95cd6ae4420efe44ull, 0x14a3a40d7ec492b6ull}}, Kind::Disk, true, "oversample", "max", false, kTrain},
    {{"on disk, undersampled to the median, Drop last", {0x5d50a65c1b764899ull, 0x74857e5af8588903ull}}, Kind::Disk, true, "undersample", "median", true, kTrain},
    {{"on disk, weighted by class", {0xfdd46c1bb2f2eebfull, 0xb9c05996cfc11861ull}}, Kind::Disk, true, "weighted_sampler", "max", false, kTrain},
    {{"on disk, Validation", {0x7ab97ad51f2110e7ull, 0x7ab97ad51f2110e7ull}}, Kind::Disk, false, nullptr, "", false, kVal},
    {{"token sequences, shuffled", {0x1df7b2aeb76e302full, 0xc383a2d78161a6dbull}}, Kind::Sequences, true, nullptr, "", false, kTrain},
    {{"token sequences, in order", {0xec41c628d727d1fdull, 0xec41c628d727d1fdull}}, Kind::Sequences, false, nullptr, "", false, kTrain},
    {{"token sequences, Validation", {0x7ab97ad51f2110e7ull, 0x7ab97ad51f2110e7ull}}, Kind::Sequences, true, nullptr, "", false, kVal},
};
// Sparse rows: the first 70% train, the next 20% validate; then by class.
const Recorded kSparseShuffled = {"sparse, shuffled", {0x8cb5c659b23ad45aull, 0xfcab025004ed0e12ull}};
const Recorded kSparseByClass[] = {{"none", {0x202eac84d91caeaaull, 0x594e5551a5d71e04ull}},  // Drop last
                                   {"oversample", {0x08de2ff5babc736full, 0x1dd24cd1cfb4e0e3ull}},
                                   {"undersample", {0x5d8adf7b650ecff9ull, 0x3c5567344c7bf9a6ull}},
                                   {"weighted_sampler", {0x41f2ff9245b55d16ull, 0xa169a81e822937b4ull}}};
const Recorded kSparseValidation = {"sparse, Validation", {0xf932e7e6c8240ba2ull, 0xf932e7e6c8240ba2ull}};
// A time series' windows on disk, marked with their part.
const Recorded kSeriesOnDisk = {"a time series on disk, shuffled", {0x6a20c5d2479571b1ull, 0xaa5d55aa8e78a30full}};

// The run of a saved graph on the rows above, their parts marked.
cyxwiz::TrainingConfiguration Run() {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "table_loader";
    config.output_size = 3;
    config.batch_size = 7;
    config.shuffle = true;
    config.dataloader_seed = 11;
    config.balance_seed = 99;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.train_ratio = 0.6f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.2f;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.target.width = 1;
    return config;
}

std::vector<cyxwiz::SequenceSample> Sequences(int64_t rows) {
    std::vector<cyxwiz::SequenceSample> made(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) {
        auto& sample = made[static_cast<size_t>(r)];
        sample.word_ids.assign(static_cast<size_t>(1 + r * 7 % 13), r + 1);
        sample.tag_ids = sample.word_ids;
        sample.row = r;
    }
    return made;
}

std::unique_ptr<cyxwiz::SequenceBatcher> SequencesByPart(int64_t rows) {
    cyxwiz::SequenceBatcherConfig config;
    config.pad_to_longest_row = true;
    for (int64_t r = 0; r < rows; ++r)
        (PartOf(r) == 1 ? config.val_indices : PartOf(r) == 2 ? config.test_indices : config.train_indices).push_back(static_cast<size_t>(r));
    return std::make_unique<cyxwiz::SequenceBatcher>(Sequences(rows), config);
}

void TestAsBefore(const fs::path& root) {
    const auto table = Rows(60);
    const auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "rows");
    const auto disk = OnDisk(*table, root, 6);
    const auto as_recorded = [](IBatcher& batcher, const Recorded& recorded, const std::string& name) {
        bool same = true;
        for (size_t e = 0; e < 2; ++e) same = Digest(Epoch(batcher, kSeeds[e])) == recorded.epochs[e] && same;
        Check(same, name + ": the rows and batches of before");
    };
    for (const Case& c : kCases) {
        auto config = Run();
        config.shuffle = c.shuffle;
        config.drop_last = c.drop_last;
        config.balance_classes = c.balance != nullptr;
        if (c.balance) {
            config.balance_mode = c.balance;
            config.balance_target = c.target;
        }
        if (c.kind == Kind::Sequences) {
            const auto batcher = SequencesByPart(60);
            batcher->SetLoader(cyxwiz::LoaderRowOrder(config, 7));
            batcher->SetPhase(c.phase);
            as_recorded(*batcher, c.recorded, c.recorded.name);
            continue;
        }
        const auto set = c.kind == Kind::Memory ? cyxwiz::BuildArrowTrainingBatchers(config, memory, "label", 7)
                                                : cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 7);
        as_recorded(*(c.phase == kTrain ? set.train : c.phase == kVal ? set.val : set.test), c.recorded, c.recorded.name);
    }
    const auto set = cyxwiz::BuildArrowTrainingBatchers(Run(), memory, "label", 7);
    Check(Text(Epoch(*set.train, 1234)) == kFirstRows, "and written out: " + std::string(kFirstRows));

    const auto rows = Sparse(60);
    const auto sparse = [&](bool shuffle, const char* mode, const char* target, bool drop_last, bool by_class, BatcherPhase phase) {
        auto batcher = std::make_unique<cyxwiz::SparseFeatureDatasetBatcher>(
            rows, 7, false, 0.7f, phase == kTrain, phase, 0.2f, 11u, false, "none", "max", 99u, cyxwiz::MaterializationMemoryContext{}, by_class);
        batcher->SetRoleTransform(test::ClassIndexTargets());
        auto config = Run();
        config.shuffle = shuffle;
        config.drop_last = drop_last;
        config.balance_classes = std::string(mode) != "none";
        config.balance_mode = mode;
        config.balance_target = target;
        const RowOrderSettings order = cyxwiz::TableLoaderOrder(config, 7);
        batcher->SetLoader(phase == kTrain ? order : cyxwiz::HeldOutOrder(order));
        return batcher;
    };
    as_recorded(*sparse(true, "none", "max", false, false, kTrain), kSparseShuffled, kSparseShuffled.name);
    for (const Recorded& r : kSparseByClass) {
        const std::string mode = r.name;
        as_recorded(*sparse(true, r.name, mode == "undersample" ? "median" : "max", mode == "none", true, kTrain), r,
                    "sparse, split by class, balance " + mode);
    }
    as_recorded(*sparse(true, "none", "max", false, true, kVal), kSparseValidation, kSparseValidation.name);

    // The windows of a time series: a table with their part in a column.
    auto series = Run();
    series.is_time_series = true;
    const auto in_memory = cyxwiz::BuildArrowTrainingBatchers(series, memory, "label", 7);
    as_recorded(*in_memory.train, kCases[0].recorded, "a time series in memory, shuffled");
    as_recorded(*in_memory.test, kCases[7].recorded, "a time series in memory, Test");
    const auto on_disk = cyxwiz::BuildParquetTrainingBatchers(series, disk, "label", 7);
    as_recorded(*on_disk.train, kSeriesOnDisk, kSeriesOnDisk.name);
    as_recorded(*on_disk.test, kCases[7].recorded, "a time series on disk, Test");
}

// ---------------------------------------------------------------------------
// Each setting.

struct Source {
    std::string name;
    // The run's three parts of `rows` rows, by `config`.
    std::function<cyxwiz::TrainingBatcherSet(const cyxwiz::TrainingConfiguration&, int64_t)> build;
};

std::vector<Source> Tables(const fs::path& root) {
    return {{"in memory",
             [](const cyxwiz::TrainingConfiguration& config, int64_t rows) {
                 return cyxwiz::BuildArrowTrainingBatchers(config, std::make_shared<cyxwiz::ArrowDataset>(Rows(rows), "rows"),
                                                           "label", config.batch_size);
             }},
            {"on disk",
             [root](const cyxwiz::TrainingConfiguration& config, int64_t rows) {
                 return cyxwiz::BuildParquetTrainingBatchers(config, OnDisk(*Rows(rows), root, 50), "label",
                                                             config.batch_size);
             }},
            {"sparse", [](const cyxwiz::TrainingConfiguration& config, int64_t rows) {
                 return cyxwiz::BuildSparseTrainingBatchers(config, Sparse(rows), config.batch_size);
             }}};
}

// Batch k onwards after passing over k batches is what the straight run read.
bool Resumes(IBatcher& batcher, uint64_t seed) {
    const Batches straight = Epoch(batcher, seed);
    for (const size_t k : {size_t{1}, straight.size() / 2, straight.size()}) {
        (void)batcher.BeginEpoch(seed);
        batcher.SkipBatches(k);
        const Batches rest = Pass(batcher);
        if (rest != Batches(straight.begin() + static_cast<std::ptrdiff_t>(std::min(k, straight.size())), straight.end())) return false;
    }
    return true;
}

void TestRowsToUse(const std::vector<Source>& tables) {
    std::map<std::string, std::set<int64_t>> shares, batches;
    for (const Source& table : tables) {
        auto config = Run();
        config.loader.rows = LoaderSettings::Rows::Share;
        config.loader.rows_share = 0.25;
        const auto whole = table.build(Run(), 700);
        const auto set = table.build(config, 700);
        const Batches first = Epoch(*set.train, 1), second = Epoch(*set.train, 2);
        const auto train = Distinct(Epoch(*whole.train, 1)), used = Distinct(first);
        std::map<int, size_t> all_of, used_of;
        for (const int64_t row : train) ++all_of[ClassOf(row)];
        for (const int64_t row : used) ++used_of[ClassOf(row)];
        bool a_quarter = true;
        for (const auto& [c, n] : all_of) a_quarter = a_quarter && used_of[c] == static_cast<size_t>(std::llround(n * 0.25));
        Check(a_quarter && std::includes(train.begin(), train.end(), used.begin(), used.end()),
              table.name + ", a share of 0.25: a quarter of the Train rows of each class (" + std::to_string(used.size()) + " of " +
                  std::to_string(train.size()) + ")");
        Check(Distinct(second) == used && first != second && Flat(first).size() == used.size() && set.num_train_samples == used.size(),
              table.name + ": the same rows every epoch, each once, in a new order");
        Check(Pass(*set.val) == Pass(*whole.val) && Pass(*set.test) == Pass(*whole.test), table.name + ": Validation and Test keep all of theirs");
        Check(Resumes(*set.train, 3), table.name + ": a run resumed inside such an epoch reads on");
        shares[table.name] = used;

        config.loader.rows = LoaderSettings::Rows::OneBatch;
        config.drop_last = true;
        const auto one = table.build(config, 700);
        const Batches again = Epoch(*one.train, 1);
        Check(again.size() == 1 && again[0].size() == 7 && Distinct(Epoch(*one.train, 2)) == Distinct(again) &&
                  one.train->GetNumBatches() == 1,
              table.name + ", one batch: the same 7 rows every epoch, and no more");
        batches[table.name] = Distinct(again);
        config.batch_size = 5000;
        Check(Distinct(Epoch(*table.build(config, 700).train, 1)) == train, table.name + ", one batch larger than the set: every Train row");
    }
    Check(shares["in memory"] == shares["on disk"] && batches["in memory"] == batches["on disk"],
          "a table on disk uses the rows that it would use in memory");
}

void TestBatchesAnEpoch(const std::vector<Source>& tables) {
    for (const Source& table : tables) {
        auto config = Run();
        const auto plain = table.build(config, 60);
        const size_t round = plain.train->GetNumBatches(), rows = plain.num_train_samples;
        config.loader.batches_per_epoch = 3;
        const auto fewer = table.build(config, 60);
        const Batches three = Epoch(*fewer.train, 5);
        const Batches straight = Epoch(*plain.train, 5);
        Check(three == Batches(straight.begin(), straight.begin() + 3) && fewer.train->GetNumBatches() == 3,
              table.name + ", 3 batches an epoch: the first 3 of the " + std::to_string(round));
        config.loader.batches_per_epoch = static_cast<int>(3 * round);
        const auto more = table.build(config, 60);
        const Batches rounds = Epoch(*more.train, 5);
        std::map<int64_t, int> times;
        for (const int64_t row : Flat(rounds)) ++times[row];
        const bool thrice = std::all_of(times.begin(), times.end(), [](const auto& t) { return t.second == 3; });
        Check(rounds.size() == 3 * round && times.size() == rows && thrice &&
                  Batches(rounds.begin(), rounds.begin() + static_cast<std::ptrdiff_t>(round)) !=
                      Batches(rounds.begin() + static_cast<std::ptrdiff_t>(round), rounds.begin() + static_cast<std::ptrdiff_t>(2 * round)),
              table.name + ", " + std::to_string(3 * round) + " batches an epoch: every row three times, in another order each time");
        Check(Resumes(*more.train, 6), table.name + ": and a run resumed inside one reads on");
        Check(Pass(*more.val) == Pass(*plain.val), table.name + ": Validation is read once");
    }
}

void TestValidationBatchSize(const std::vector<Source>& tables) {
    for (const Source& table : tables) {
        auto config = Run();
        config.loader.validation_batch_size = 5;
        const auto set = table.build(config, 60);
        const auto plain = table.build(Run(), 60);
        const Batches val = Pass(*set.val);
        Check(val.front().size() == 5 && Flat(val) == Flat(Pass(*plain.val)) && Pass(*set.test).front().size() == 5 &&
                  Epoch(*set.train, 1) == Epoch(*plain.train, 1),
              table.name + ", Batch size to validate 5: Validation and Test in fives, Train as before");
    }
}

void TestViews(const std::vector<Source>& tables) {
    for (const Source& table : tables) {
        auto config = Run();
        const auto plain = table.build(config, 60);
        config.loader.views_per_row = 3;
        const auto set = table.build(config, 60);
        (void)set.train->BeginEpoch(1);
        const Batch batch = set.train->GetNextBatch();
        std::vector<int64_t> expected;
        const Batches once = Epoch(*plain.train, 1);
        for (const int64_t row : once[0]) expected.insert(expected.end(), 3, row);
        Check(batch.size == 21 && batch.row_ids == expected && batch.labels.Shape()[0] == 21 &&
                  set.train->GetNumBatches() == plain.train->GetNumBatches() && Pass(*set.val) == Pass(*plain.val),
              table.name + ", 3 views of a row: the 7 rows of a batch three times each, side by side");
    }
}

void TestRowsPerClass(const std::vector<Source>& tables) {
    auto config = Run();
    config.batch_size = 6;
    config.loader.rows_per_class = 2;
    for (const Source& table : tables) {
        if (table.name == "on disk") {
            CheckRefused([&] { (void)table.build(config, 200); }, "raise the data budget", table.name + ", 2 rows per class");
            continue;
        }
        const Batches batches = Epoch(*table.build(config, 200).train, 1);
        const bool two_each = std::all_of(batches.begin(), batches.end(), [](const std::vector<int64_t>& batch) {
            std::map<int, int> of;
            for (const int64_t row : batch) ++of[ClassOf(row)];
            return of == std::map<int, int>{{0, 2}, {1, 2}, {2, 2}};
        });
        Check(!batches.empty() && two_each, table.name + ", 2 rows per class: 2 of each of 3 classes in every batch");
    }
    // No row of class 2 trains: every batch is made of the other two.
    const auto table = Rows(200);
    const auto parts = Numbers<arrow::Int8Builder>(200, [](int64_t r) { return ClassOf(r) == 2 ? 1 : 0; });
    const auto two = table->SetColumn(2, table->field(2), std::make_shared<arrow::ChunkedArray>(parts)).ValueOrDie();
    auto absent = Run();
    absent.batch_size = 6;
    absent.loader.rows_per_class = 3;
    const auto set = cyxwiz::BuildArrowTrainingBatchers(absent, std::make_shared<cyxwiz::ArrowDataset>(two, "rows"), "label", 6);
    const Batches batches = Epoch(*set.train, 1);
    Check(!batches.empty() && std::all_of(batches.begin(), batches.end(), [](const auto& batch) {
              return std::count_if(batch.begin(), batch.end(), [](int64_t r) { return ClassOf(r) == 1; }) == 3 && batch.size() == 6;
          }), "a class with no Train rows takes no place in a batch");
}

// ---------------------------------------------------------------------------
// The same rows on disk as in memory.

// x, the row's number; a label of any numbers; the parts as in Rows when
// `marked`, else the run splits it; and a weight when asked for.
std::shared_ptr<arrow::Table> Labelled(int64_t rows, const std::function<double(int64_t)>& label, bool marked,
                                       const std::function<double(int64_t)>& weight = {}) {
    arrow::FieldVector fields = {arrow::field("x", arrow::float32()), arrow::field("label", arrow::float64())};
    arrow::ArrayVector columns = {Numbers<arrow::FloatBuilder>(rows, [](int64_t r) { return r; }),
                                  Numbers<arrow::DoubleBuilder>(rows, label)};
    if (marked) {
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(Numbers<arrow::Int8Builder>(rows, PartOf));
    }
    if (weight) {
        fields.push_back(arrow::field("w", arrow::float64()));
        columns.push_back(Numbers<arrow::DoubleBuilder>(rows, weight));
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

std::shared_ptr<const cyxwiz::SparseFeatureDataset> SparseOf(const arrow::Table& table) {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = "sparse";
    contents.num_rows = table.num_rows();
    contents.num_features = 1;
    contents.row_offsets.resize(static_cast<size_t>(table.num_rows()) + 1, 0);
    contents.feature_names = {"x"};
    contents.labels = table.GetColumnByName("label");
    contents.label_name = "label";
    return cyxwiz::SparseFeatureDataset::Create(std::move(contents)).ValueOrDie();
}

// The rows of 60 epochs: a row drawn by weight has come by then.
std::set<int64_t> RowsOfARun(IBatcher& batcher) {
    std::set<int64_t> rows;
    for (uint64_t e = 0; e < 60; ++e) rows.merge(Distinct(Epoch(batcher, e)));
    return rows;
}

void TestSameRowsEverywhere(const fs::path& root) {
    constexpr int64_t kRows = 700;
    auto binary = Run();
    binary.loss_type = gui::NodeType::BCEWithLogits;
    binary.output_size = 1;
    struct Labels {
        const char* name;
        std::function<double(int64_t)> of;
    };
    // No label policy is made for these. As many Train rows of 0 as of 1, a 1
    // first: One batch of 7 gives the row over to one of them.
    const Labels labels[] = {{"targets 0 and 1", [](int64_t r) { return (r / 5 * 3 + r % 5 + 1) % 2; }},
                             {"targets between 0 and 1", [](int64_t r) { return static_cast<double>(r) / kRows; }}};
    for (const Labels& label : labels) {
        for (const bool marked : {true, false}) {
            const auto table = Labelled(kRows, label.of, marked);
            const auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "rows");
            const auto disk = OnDisk(*table, root, 50);
            bool same = true, sparse_too = true;
            size_t share = 0;
            for (const int seed : {11, 12, 13}) {
                for (const bool one_batch : {false, true}) {
                    auto config = binary;
                    config.dataloader_seed = seed;
                    config.loader.rows = one_batch ? LoaderSettings::Rows::OneBatch : LoaderSettings::Rows::Share;
                    config.loader.rows_share = 0.1;
                    const auto rows = Distinct(Epoch(*cyxwiz::BuildArrowTrainingBatchers(config, memory, "label", 7).train, 1));
                    same = same && rows == Distinct(Epoch(*cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 7).train, 1));
                    if (!marked)
                        sparse_too = sparse_too && rows == Distinct(Epoch(*cyxwiz::BuildSparseTrainingBatchers(config, SparseOf(*table), 7).train, 1));
                    if (!one_batch) share = rows.size();
                }
            }
            const std::string name = std::string(label.name) + (marked ? ", parts marked" : ", split by the run");
            Check(same && share == 42, name + ": a share and one batch take the same rows on disk as in memory (" + std::to_string(share) + ")");
            if (!marked) Check(sparse_too, name + ": and of sparse rows");
        }
    }

    // An empty label of a row that Validation or Test holds is not Train's.
    auto balanced = Run();
    balanced.balance_classes = true;
    balanced.balance_mode = "oversample";
    const auto train = Epoch(*cyxwiz::BuildSparseTrainingBatchers(balanced, SparseOf(*Labelled(kRows, ClassOf, false)), 7).train, 1);
    const auto in_train = Distinct(train);
    int64_t held_out = 0;
    while (in_train.count(held_out)) ++held_out;
    const auto one_empty = [&](int64_t r) { return r == held_out ? std::numeric_limits<double>::quiet_NaN() : ClassOf(r); };
    Check(Flat(train).size() > in_train.size() &&
              Epoch(*cyxwiz::BuildSparseTrainingBatchers(balanced, SparseOf(*Labelled(kRows, one_empty, false)), 7).train, 1) == train,
          "sparse, a held-out row without a label: Train is balanced as with it");

    // With weights, by class and for a time series.
    const auto weight = [](int64_t r) { return r % 10 == 0 ? 0.0 : r % 3 == 0 ? 2.5 : 1.0; };
    for (const bool series : {false, true}) {
        const auto table = Rows(kRows, weight);
        const auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "rows");
        const auto disk = OnDisk(*table, root, 50);
        bool same = true;
        for (const int seed : {21, 22}) {
            for (const bool one_batch : {false, true}) {
                auto config = Run();
                config.is_time_series = series;
                config.dataloader_seed = seed;
                config.loader.rows = one_batch ? LoaderSettings::Rows::OneBatch : LoaderSettings::Rows::Share;
                config.loader.rows_share = 0.1;
                config.loader.weight_column = "w";
                config.excluded_feature_columns = {"w"};
                const auto rows = RowsOfARun(*cyxwiz::BuildArrowTrainingBatchers(config, memory, "label", 7).train);
                same = same && rows == RowsOfARun(*cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 7).train) &&
                       std::none_of(rows.begin(), rows.end(), [&](int64_t row) { return weight(row) == 0.0; });
            }
        }
        Check(same, std::string(series ? "a time series" : "a table") + " with weights: the same rows on disk as in memory");
    }
}

// What Compile makes of the Weight column: the rows are drawn by it, and it is
// kept out of the inputs.
void DrawBy(cyxwiz::TrainingConfiguration& config, const char* column) {
    config.loader.weight_column = column;
    config.excluded_feature_columns = {column};
}

void TestWeights(const fs::path& root) {
    const auto weight = [](int64_t row) { return row % 10 == 0 ? 0.0 : row % 2 ? 1.0 : 3.0; };
    const auto table = Rows(1000, weight);
    const auto build = [&](const cyxwiz::TrainingConfiguration& config, const arrow::Table& of, bool disk) {
        return disk ? cyxwiz::BuildParquetTrainingBatchers(config, OnDisk(of, root, 70), "label", 7)
                    : cyxwiz::BuildArrowTrainingBatchers(
                          config, std::make_shared<cyxwiz::ArrowDataset>(of.Slice(0), "weights"), "label", 7);
    };
    auto config = Run();
    DrawBy(config, "w");
    for (const bool disk : {false, true}) {
        const std::string name = disk ? "on disk" : "in memory";
        const auto set = build(config, *table, disk);
        std::map<double, double> drawn, rows;
        size_t length = 0;
        constexpr int kEpochs = 20;
        for (int e = 0; e < kEpochs; ++e) {
            const auto epoch = Flat(Epoch(*set.train, static_cast<uint64_t>(e)));
            length += epoch.size();
            for (const int64_t row : epoch) ++drawn[weight(row)];
        }
        for (int64_t r = 0; r < 1000; ++r)
            if (PartOf(r) == 0) ++rows[weight(r)];
        const double often = drawn[3.0] / rows[3.0], seldom = drawn[1.0] / rows[1.0];
        Check(length == 600 * kEpochs && drawn[0.0] == 0 && std::fabs(often / seldom - 3.0) < 0.3,
              name + ", a Weight column: a row of weight 3 comes " + std::to_string(often / seldom) +
                  " times as often as one of 1, a row of 0 never, and an epoch keeps its 600 rows");
        Check(Resumes(*set.train, 4), name + ": and a run resumed inside such an epoch reads on");
        const auto features = set.train->FeatureColumnNames();
        Check(features == std::vector<std::string>{"x"} && cyxwiz::TrainingFeatureColumnNames(config, table->schema(), "label") == features,
              name + ": the Weight column is no input of the model");
        config.loader.rows = LoaderSettings::Rows::OneBatch;
        const Batches one = Epoch(*build(config, *table, disk).train, 1);
        Check(one.size() == 1 && Distinct(one).size() == 7, name + ": one batch of a weighed table holds each of its rows once");
        config.loader.rows = LoaderSettings::Rows::All;

        const auto with = [&](double value) {
            return Rows(1000, [&, value](int64_t row) { return row == 121 ? value : row == 123 ? value : 1.0; });
        };
        CheckRefused([&] { (void)build(config, *with(-2.0), disk); }, "the Weight column 'w' holds -2.000000 in row 121", name + ", a negative weight");
        CheckRefused([&] { (void)build(config, *with(std::numeric_limits<double>::quiet_NaN()), disk); },
                     "the Weight column 'w' holds no number in row 121", name + ", no number");
        CheckRefused([&] { (void)build(config, *Rows(1000, [](int64_t) { return 0.0; }), disk); }, "is 0 for every Train row", name + ", nothing but 0");
        auto missing = config;
        missing.loader.weight_column = "weight";
        CheckRefused([&] { (void)build(missing, *table, disk); }, "the Weight column 'weight' is not in the table (columns: x, label",
                     name + ", a column that is not there");
    }
    CheckRefused([&] { (void)cyxwiz::BuildSparseTrainingBatchers(config, Sparse(60), 7); }, "Clear the Weight column",
                 "sparse rows have no column to weigh them by");
}

// Which weights are refused does not depend on where the table is.
void TestOddWeights(const fs::path& root) {
    constexpr int64_t kRows = 700;
    auto config = Run();
    DrawBy(config, "w");
    config.loader.rows = LoaderSettings::Rows::Share;
    config.loader.rows_share = 0.1;
    const auto build = [&](const std::function<double(int64_t)>& weight, bool disk) {
        const auto table = Rows(kRows, weight);
        return disk ? cyxwiz::BuildParquetTrainingBatchers(config, OnDisk(*table, root, 50), "label", 7)
                    : cyxwiz::BuildArrowTrainingBatchers(config, std::make_shared<cyxwiz::ArrowDataset>(table, "rows"), "label", 7);
    };
    const auto used = RowsOfARun(*build([](int64_t) { return 1.0; }, false).train);
    int64_t unused = 0;
    while (PartOf(unused) != 0 || used.count(unused)) ++unused;
    const auto at = [](int64_t odd, double value) {
        return [odd, value](int64_t row) { return row == odd ? value : 1.0; };
    };
    constexpr double kNone = std::numeric_limits<double>::quiet_NaN(), kInfinite = std::numeric_limits<double>::infinity();
    for (const bool disk : {false, true}) {
        const std::string name = disk ? "on disk" : "in memory";
        config.loader.rows = LoaderSettings::Rows::Share;
        Check(Refusal([&] { (void)build(at(unused, kNone), disk); }).empty() && Refusal([&] { (void)build(at(3, -1.0), disk); }).empty(),
              name + ": a weight of a row that a share or Validation keeps out is not asked for");
        for (const double odd : {kNone, -1.0, kInfinite, 1e300})
            CheckRefused([&] { (void)build(at(*used.begin(), odd), disk); }, " in row " + std::to_string(*used.begin()), name + ", weight " + std::to_string(odd).substr(0, 6));
        CheckRefused([&] { (void)build([](int64_t) { return 1e-60; }, disk); }, "is 0 for every Train row", name + ", weights too small to tell from 0");
        config.loader.rows = LoaderSettings::Rows::OneBatch;
        const auto rows = RowsOfARun(*build([](int64_t row) { return row % 2 ? kInfinite : row % 4 ? kNone : -1.0; }, disk).train);
        Check(rows.size() == 7 && std::all_of(rows.begin(), rows.end(), [](int64_t row) { return row % 2; }),
              name + ", one batch: a row without a weight above 0 is not in it");
    }
}

// Each row comes as often as its weight says: over many epochs its count is
// within the chance of so many draws, the last row group's rows too.
void TestDraws(const fs::path& root) {
    constexpr double kWeights[] = {0.1, 0.7, 0.0, 2.9, 1.3, 0.1, 5.0};
    constexpr int kEpochs = 1500;
    const auto weight = [&](int64_t row) { return kWeights[row % 7]; };
    const auto table = Rows(60, weight);
    double sum = 0.0;
    for (int64_t r = 0; r < 60; ++r) sum += PartOf(r) == 0 ? weight(r) : 0.0;
    auto config = Run();
    DrawBy(config, "w");
    for (const bool shuffle : {true, false}) {
        config.shuffle = shuffle;
        for (const bool disk : {false, true}) {
            const auto set = disk ? cyxwiz::BuildParquetTrainingBatchers(config, OnDisk(*table, root, 7), "label", 7)
                                  : cyxwiz::BuildArrowTrainingBatchers(config, std::make_shared<cyxwiz::ArrowDataset>(table, "rows"), "label", 7);
            std::map<int64_t, double> times;
            bool whole = true;
            for (uint64_t e = 0; e < kEpochs; ++e) {
                const auto rows = Flat(Epoch(*set.train, e));
                whole = whole && rows.size() == 36;
                for (const int64_t row : rows) ++times[row];
            }
            double worst = 0.0, spread = 0.0;
            int rows = 0;
            for (int64_t r = 0; r < 60; ++r) {
                if (PartOf(r) != 0) continue;
                const double chance = weight(r) / sum, draws = 36.0 * kEpochs;
                if (chance == 0.0) {
                    whole = whole && !times.count(r);
                    continue;
                }
                const double off = (times[r] - draws * chance) / std::sqrt(draws * chance * (1.0 - chance));
                worst = std::max(worst, std::fabs(off));
                spread += off * off;
                ++rows;
            }
            spread /= rows;
            Check(whole && worst < 4.0 && spread > 0.4 && spread < 1.8,
                  std::string(disk ? "on disk" : "in memory") + (shuffle ? "" : ", not shuffled") + ", 36 draws an epoch: each of " + std::to_string(rows) +
                      " rows as often as its weight says (off by at most " + std::to_string(worst) + " times what chance gives, " + std::to_string(spread) + " on average)");
        }
    }
}

// ---------------------------------------------------------------------------
// A batcher in use.

void ApplyOrder(cyxwiz::TrainingBatcherSet& set, const RowOrderSettings& order) {
    if (set.arrow_train) set.arrow_train->SetLoader(order);
    if (set.parquet_train) set.parquet_train->SetLoader(order);
    if (set.sparse_train) set.sparse_train->SetLoader(order);
}

void TestInUse(const std::vector<Source>& tables) {
    for (const Source& table : tables) {
        auto plain = Run();
        auto share = Run();
        share.loader.rows = LoaderSettings::Rows::Share;
        share.loader.rows_share = 0.1;
        const Batches all = Epoch(*table.build(plain, 700).train, 3), some = Epoch(*table.build(share, 700).train, 3);
        auto set = table.build(share, 700);
        (void)Epoch(*set.train, 1);
        ApplyOrder(set, cyxwiz::TableLoaderOrder(plain, 7));
        const bool wide = Epoch(*set.train, 3) == all;
        if (set.arrow_train) {
            (void)set.train->BeginEpoch(4);
            bool kept = true;
            while (!set.train->IsEpochComplete()) kept = set.train->GetNextBatch().loader.resident && kept;
            Check(kept, table.name + ", all rows after a share: every batch comes from the converted rows");
        }
        ApplyOrder(set, cyxwiz::TableLoaderOrder(share, 7));
        Check(wide && Epoch(*set.train, 3) == some && Distinct(some).size() < 60, table.name + ": other settings in place of the first, and back");

        // Rows by number, those a share leaves out too.
        const auto picked = set.train->GetSourceSamples({5, 1, 699, 1});
        bool read = picked && picked->size == 4;
        if (read && table.name != "sparse") {
            const float* x = picked->data.ReadData<float>();
            read = x[0] == 5.0f && x[1] == 1.0f && x[2] == 699.0f && x[3] == 1.0f;
        }
        size_t train = 0;
        for (size_t row = 0; row < 700; ++row) train += set.train->SourceSamplePart(row) == kTrain;
        Check(read && train == table.build(plain, 700).num_train_samples && Epoch(*set.train, 3) == some,
              table.name + ", a share: any row can be read by its number");

        // See a batch sets Drop last once more.
        auto one = Run();
        one.batch_size = 5000;
        one.loader.rows = LoaderSettings::Rows::OneBatch;
        const auto single = table.build(one, 60);
        const Batches whole = Epoch(*single.train, 1);
        single.train->SetDropLast(true);
        Check(whole.size() == 1 && Epoch(*single.train, 1) == whole && single.train->GetNumBatches() == 1,
              table.name + ", one batch: Drop last set again does not drop it");

        const auto dropping = table.build(plain, 700);
        (void)dropping.train->BeginEpoch(3);
        Batches begun = {dropping.train->GetNextBatch().row_ids};
        dropping.train->SetDropLast(true);
        while (!dropping.train->IsEpochComplete()) begun.push_back(dropping.train->GetNextBatch().row_ids);
        plain.drop_last = true;
        Check(begun == Epoch(*table.build(plain, 700).train, 3), table.name + ", Drop last set inside an epoch: the short batch is left out");

        // Made ahead on a thread: the same batches, resumed too.
        auto ahead = share;
        ahead.loader.batches_per_epoch = 40;
        ahead.loader.views_per_row = 2;
        const Batches expected = Epoch(*table.build(ahead, 700).train, 9);
        ahead.prefetch_factor = 3;
        const auto prefetched = table.build(ahead, 700);
        Check(expected.size() == 40 && Epoch(*prefetched.train, 9) == expected && Resumes(*prefetched.train, 10),
              table.name + ", with Prefetch: the same batches, and a run resumed among them reads on");
    }
    // A part that no row is in, with settings that need rows.
    const auto unmarked = [](int64_t row) { return static_cast<double>(row % 2); };
    const auto rows = Labelled(20, unmarked, true, [](int64_t) { return 0.0; });
    const auto parts = Numbers<arrow::Int8Builder>(20, [](int64_t) { return 1; });
    const auto held_out = rows->SetColumn(2, rows->field(2), std::make_shared<arrow::ChunkedArray>(parts)).ValueOrDie();
    for (const auto kept : {LoaderSettings::Rows::All, LoaderSettings::Rows::Share, LoaderSettings::Rows::OneBatch}) {
        auto config = Run();
        config.loader.rows = kept;
        config.loader.batches_per_epoch = 5;
        DrawBy(config, "w");
        const auto set = cyxwiz::BuildArrowTrainingBatchers(config, std::make_shared<cyxwiz::ArrowDataset>(held_out, "rows"), "label", 7);
        Check(Epoch(*set.train, 1).empty() && Flat(Pass(*set.val)).size() == 20, "no Train rows in memory: no batches, and Validation is read");
    }
}

// ---------------------------------------------------------------------------
// Lengths.

void TestLengths(const std::vector<Source>& tables) {
    auto config = Run();
    config.loader.batch_by = LoaderSettings::CountBy::Length;
    config.loader.batch_length = 40;
    for (const Source& table : tables) {
        const auto by_length = table.build(config, 60), by_rows = table.build(Run(), 60);
        Check(Epoch(*by_length.train, 1) == Epoch(*by_rows.train, 1) && Epoch(*by_length.val, 1) == Epoch(*by_rows.val, 1),
              table.name + ", batches by length: rows of one size are counted, so nothing changes");
    }
    config.token_padding.emplace();
    const auto padded = std::make_shared<cyxwiz::ArrowDataset>(Rows(60, [](int64_t) { return 1.0; }), "padded");
    CheckRefused([&] { (void)cyxwiz::BuildArrowTrainingBatchers(config, padded, "label", 7); }, "set Count by to Rows",
                 "a table of padded tokens, batches by length");

    const auto length = [](int64_t row) { return 1 + row * 7 % 13; };
    const auto filler = [&](const Batches& batches) {
        double cells = 0, tokens = 0;
        for (const auto& batch : batches) {
            int64_t longest = 0;
            for (const int64_t row : batch) {
                longest = std::max(longest, length(row));
                tokens += static_cast<double>(length(row));
            }
            cells += static_cast<double>(longest * static_cast<int64_t>(batch.size()));
        }
        return 1.0 - tokens / cells;
    };
    const auto sequences = SequencesByPart(1000);
    RowOrderSettings order;
    order.batch_size = 16;
    order.seed = 11;
    sequences->SetLoader(order);
    const Batches mixed = Epoch(*sequences, 1);
    order.loader.similar_lengths = true;
    sequences->SetLoader(order);
    const Batches similar = Epoch(*sequences, 1);
    Check(Distinct(similar) == Distinct(mixed) && filler(similar) < 0.3 * filler(mixed),
          "token sequences, Similar lengths together: filler " + std::to_string(filler(mixed)) + " before, " + std::to_string(filler(similar)));
    Check(Resumes(*sequences, 2), "and a run resumed inside such an epoch reads on");

    order.loader.batch_by = LoaderSettings::CountBy::Length;
    order.loader.batch_length = 60;
    order.batch_size = 12;
    sequences->SetLoader(order);
    bool within = true;
    size_t most = 0;
    (void)sequences->BeginEpoch(3);
    Batches by_length;
    while (!sequences->IsEpochComplete()) {
        const Batch batch = sequences->GetNextBatch();
        within = within && batch.data.Shape()[0] * batch.data.Shape()[1] <= 60;
        most = std::max(most, batch.size);
        by_length.push_back(batch.row_ids);
    }
    Check(within && most == 12 && Distinct(by_length) == Distinct(mixed) && by_length.size() == sequences->GetNumBatches(),
          "batches of at most 60 tokens and 12 rows: every row in one, none past either (" + std::to_string(by_length.size()) + " batches)");

    RowOrderSettings views;
    views.batch_size = 5;
    views.loader.views_per_row = 2;
    views.loader.validation_batch_size = 9;
    sequences->SetLoader(views);
    (void)sequences->BeginEpoch(1);
    const Batch pair = sequences->GetNextBatch();
    sequences->SetPhase(kVal);
    sequences->Reset();
    Check(pair.size == 10 && pair.row_ids[0] == pair.row_ids[1] && sequences->GetNextBatch().size == 9,
          "token sequences: 2 views of a row, and Validation in batches of its own size");
    // Train left in the middle for Validation, and begun again.
    const Batches straight = Epoch(*SequencesByPart(1000), 5);
    const auto phases = SequencesByPart(1000);
    (void)phases->BeginEpoch(5);
    (void)phases->GetNextBatch();
    phases->SetPhase(kVal);
    const size_t held_out = phases->GetNumSamples();  // asked before the pass begins
    phases->Reset();
    const bool val = held_out == 200 && Flat(Pass(*phases)).size() == 200;
    phases->SetPhase(kTrain);
    Check(val && phases->IsEpochComplete() && phases->GetNumBatches() == straight.size() && Epoch(*phases, 5) == straight,
          "token sequences: Train after Validation, from its seed, as if there had been none");
    RowOrderSettings classes;
    classes.loader.rows_per_class = 2;
    CheckRefused([&] { sequences->SetLoader(classes); }, "set Rows per class to 0", "token sequences, 2 rows per class");
}

// Windows of 2 to 5 tokens, as the Text Tokenizer writes them.
std::shared_ptr<arrow::Table> TokenWindows(int64_t rows) {
    const auto length = [](int64_t r) { return 2 + r * 7 % 4; };
    arrow::ListBuilder windows(arrow::default_memory_pool(), std::make_shared<arrow::Int64Builder>());
    auto& ids = static_cast<arrow::Int64Builder&>(*windows.value_builder());
    for (int64_t r = 0; r < rows; ++r) {
        (void)windows.Append();
        for (int64_t t = 0; t < length(r); ++t) (void)ids.Append(1 + (r + t) % 9);
    }
    const auto column = windows.Finish().ValueOrDie();
    return arrow::Table::Make(
        arrow::schema({arrow::field("tokens", column->type()), arrow::field("__token_start", arrow::int64()),
                       arrow::field("__token_end", arrow::int64()), arrow::field("__valid_targets", arrow::int64())},
                      arrow::key_value_metadata({"cyxwiz.token_windows.version"}, {"1"})),
        {column, Numbers<arrow::Int64Builder>(rows, [](int64_t) { return 0; }), Numbers<arrow::Int64Builder>(rows, length),
         Numbers<arrow::Int64Builder>(rows, [&](int64_t r) { return length(r) - 1; })});
}

// Token windows read from disk a part at a time, and the same ones in memory.
void TestTokenWindows(const fs::path& root) {
    constexpr int64_t kRows = 600;
    const auto few = OnDisk(*TokenWindows(60), root, 6);
    const auto many = OnDisk(*TokenWindows(kRows), root, 60);
    const auto stream = [&](const RowOrderSettings& order, const std::shared_ptr<cyxwiz::ParquetBackedDataset>& file) {
        std::array<cyxwiz::SequenceWindowSource, 3> parts;
        parts[0].file = parts[1].file = file;
        cyxwiz::SequenceBatcherConfig config;
        config.create_causal_lm_targets = true;
        config.max_sequence_length = 4;
        config.pad_to_longest_row = true;
        auto batcher = std::make_unique<cyxwiz::ParquetSequenceBatcher>(parts, "tokens", 4, config, 100, std::vector<cyxwiz::SequenceSample>{});
        batcher->SetLoader(order);
        return batcher;
    };
    RowOrderSettings order;
    order.batch_size = 7;
    order.seed = 11;
    // Recorded as the others above, the 60 windows in row groups of 6.
    const uint64_t recorded[2][2] = {{0xbdfe675b716bd5e9ull, 0x9fde143acf9e823dull}, {0x9e08dea9310342fcull, 0xa566bf4b41cc8b85ull}};
    for (const bool drop_last : {false, true}) {
        order.drop_last = drop_last;
        const auto batcher = stream(order, few);
        const bool train = Digest(Epoch(*batcher, kSeeds[0])) == recorded[drop_last][0] && Digest(Epoch(*batcher, kSeeds[1])) == recorded[drop_last][1];
        batcher->SetPhase(kVal);
        Check(train && Digest(Pass(*batcher)) == 0x361c4c8e7314b7d9ull,
              std::string("token windows on disk") + (drop_last ? ", Drop last" : "") + ": the rows and batches of before");
    }
    order.drop_last = false;
    // A writer may leave row groups without a row: they are passed over.
    const auto windows = TokenWindows(60);
    const fs::path gaps = root / "windows_with_gaps.parquet";
    auto out = arrow::io::FileOutputStream::Open(gaps.string()).ValueOrDie();
    auto writer = parquet::arrow::FileWriter::Open(*windows->schema(), arrow::default_memory_pool(), out, parquet::default_writer_properties(),
                                                   parquet::ArrowWriterProperties::Builder().store_schema()->build()).ValueOrDie();
    for (const auto& [first, rows] : {std::pair<int64_t, int64_t>{0, 6}, {6, 0}, {6, 20}, {26, 34}, {60, 0}})
        if (const auto wrote = writer->WriteTable(*windows->Slice(first, rows), 60); !wrote.ok()) throw std::runtime_error(wrote.ToString());
    (void)writer->Close();
    (void)out->Close();
    const auto file = cyxwiz::ParquetBackedDataset::Open(gaps.string(), "gaps");
    const auto passing = stream(order, file);
    const Batches read = Epoch(*passing, 1);
    Check(file->GetNumRowGroups() == 5 && Flat(read).size() == 60 && Distinct(read).size() == 60 && Resumes(*passing, 2),
          "token windows on disk: row groups without a row are passed over");
    order.loader.rows = LoaderSettings::Rows::Share;
    order.loader.rows_share = 0.1;
    const auto share = stream(order, many);
    std::vector<cyxwiz::SequenceSample> samples(static_cast<size_t>(kRows));
    for (int64_t r = 0; r < kRows; ++r) samples[static_cast<size_t>(r)].word_ids.assign(3, 1);
    cyxwiz::SequenceBatcher memory(std::move(samples), {});
    memory.SetLoader(order);
    const Batches used = Epoch(*share, 1);
    Check(Distinct(used).size() == 60 && Distinct(used) == Distinct(Epoch(memory, 1)) && Distinct(Epoch(*share, 2)) == Distinct(used) &&
              share->GetNumSamples() == 60 && memory.GetNumSamples() == 60 && used.size() == share->GetNumBatches(),
          "token windows on disk, a share of 0.1: the 60 windows that memory would use, every epoch");
    order.loader = {};
    order.loader.batches_per_epoch = 200;
    order.loader.similar_lengths = true;
    order.loader.validation_batch_size = 13;
    for (const bool drop_last : {false, true}) {
        order.drop_last = drop_last;
        const auto rounds = stream(order, many);
        const Batches epoch = Epoch(*rounds, 4);
        Check(epoch.size() == 200 && Resumes(*rounds, 4) &&
                  (!drop_last || std::all_of(epoch.begin(), epoch.end(), [](const auto& batch) { return batch.size() == 7; })),
              std::string("token windows on disk, 200 batches an epoch") + (drop_last ? ", every one full" : "") + ", and resumed inside one");
        rounds->SetPhase(kVal);
        const Batches val = Pass(*rounds);
        Check(val.front().size() == 13 && Flat(val).size() == static_cast<size_t>(kRows), "and Validation once, in batches of 13");
    }
    order.loader.weight_column = "w";
    CheckRefused([&] { (void)stream(order, many); }, "clear the Weight column", "token windows on disk, a Weight column");
    order.loader = {};
    order.loader.batch_by = LoaderSettings::CountBy::Length;
    order.loader.batch_length = 20;
    CheckRefused([&] { (void)stream(order, many); }, "raise the data budget", "token windows on disk, batches by length");
}

// ---------------------------------------------------------------------------
// Small sets, and whole runs.

void TestSmallSets(const std::vector<Source>& tables) {
    for (const Source& table : tables) {
        if (table.name == "sparse") continue;  // its parts are shares, not marks
        const auto none = table.build(Run(), 0);
        Check(Epoch(*none.train, 1).empty() && none.train->GetNumBatches() == 0, table.name + ", no rows: no batches");
        auto config = Run();
        config.loader.rows = LoaderSettings::Rows::Share;
        config.loader.batches_per_epoch = 4;
        const auto one = table.build(config, 1);
        Check(Epoch(*one.train, 1) == Batches(4, {0}), table.name + ", one row, 4 batches an epoch: that row four times");
        config = Run();
        config.batch_size = 1000;
        const auto large = table.build(config, 60);
        Check(Epoch(*large.train, 1).size() == 1 && large.train->GetNumBatches() == 1, table.name + ", a batch larger than the set: one batch");
    }
}

void TestRuns(const fs::path& root) {
    const auto table = Rows(60, [](int64_t row) { return row % 2 ? 2.0 : 1.0; });
    const auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "runs");
    const auto disk = OnDisk(*table, root, 6);
    const auto prepared = [&](cyxwiz::TrainingConfiguration config, size_t inputs) {
        config.input_size = inputs;
        config.input_shape = {inputs};
        config.loss_type = gui::NodeType::CrossEntropyLoss;
        config.optimizer_type = gui::NodeType::SGD;
        config.learning_rate = 0.001f;
        config.save_best_checkpoint = false;
        config.early_stopping_patience = 0;
        config.checkpoint_dir = (root / "runs").string();
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.units = 3;
        config.layers.push_back(dense);
        return config;
    };
    const auto train = [&](const cyxwiz::TrainingConfiguration& run, bool on_disk) {
        const auto config = prepared(run, run.excluded_feature_columns.empty() ? 2 : 1);  // x, and w unless it weighs the rows
        cyxwiz::TrainingExecutor executor(config, on_disk ? cyxwiz::RunBatchers::Table(disk, "label") : cyxwiz::RunBatchers::Table(memory, "label"));
        size_t batches = 0;
        executor.Train(2, config.batch_size, [&](int, int, int, float, float) { ++batches; }, nullptr, nullptr);
        const auto metrics = executor.GetMetrics();
        return std::pair<size_t, std::string>(batches, metrics.terminal_status + ": " + metrics.terminal_reason);
    };
    for (const bool on_disk : {false, true}) {
        const std::string name = on_disk ? "a run on disk" : "a run in memory";
        Check(train(Run(), on_disk).first == 12, name + ": 6 batches an epoch");
        auto config = Run();
        config.loader.rows = LoaderSettings::Rows::OneBatch;
        Check(train(config, on_disk).first == 2, name + ", one batch: 1 an epoch");
        config = Run();
        config.loader.batches_per_epoch = 10;
        DrawBy(config, "w");
        const auto weighed = train(config, on_disk);
        Check(weighed.first == 20, name + ", weighed, 10 batches an epoch: 20 in two, on one input column (" + weighed.second + ")");
        config = Run();
        config.loader.batch_by = LoaderSettings::CountBy::Length;
        config.loader.batch_length = 10;
        Check(train(config, on_disk).first == 12, name + ", batches by length: 6 batches an epoch too");
        config.loader = {};
        config.loader.rows_per_class = 2;
        const auto classes = train(config, on_disk);
        Check(on_disk ? classes.first == 0 && classes.second.find("set Rows per class to 0") != std::string::npos : classes.first > 0,
              name + ", 2 rows per class: " + (on_disk ? "refused before it trains (" : "it trains (") + classes.second + ")");
    }

    // The search for the largest batch trains on the inputs of the run.
    auto weighed = Run();
    DrawBy(weighed, "w");
    cyxwiz::TrainingRecipe recipe;
    recipe.make = [&](cyxwiz::TrainingConfiguration config, int, std::string&) {
        return std::make_unique<cyxwiz::TrainingExecutor>(prepared(config, 1), cyxwiz::RunBatchers::Table(memory, "label"));
    };
    const cyxwiz::LargestBatchOutcome found = cyxwiz::FindLargestBatch(recipe, weighed, 8, {});
    Check(found.end == cyxwiz::LargestBatchOutcome::End::EveryRow && found.batch_size == 36,
          "the largest batch of a weighed table: tried on one input column (" + cyxwiz::LargestBatchWords(found) + ")");
}

}  // namespace

int main() {
    if (!test::BeginTrainingOracleTest("test_table_loader")) return 1;
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_table_loader";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::create_directories(root);
    // One that ends early leaves the others to be read.
    const auto run = [](const auto& test) {
        try {
            test();
        } catch (const std::exception& e) {
            Check(false, std::string("no exception: ") + e.what());
        }
    };
    std::vector<Source> tables;
    run([&] { tables = Tables(root); });
    for (const auto test : {TestAsBefore, TestSameRowsEverywhere, TestWeights, TestOddWeights, TestDraws, TestTokenWindows, TestRuns})
        run([&] { test(root); });
    for (const auto test : {TestRowsToUse, TestBatchesAnEpoch, TestValidationBatchSize, TestViews, TestRowsPerClass, TestInUse, TestLengths, TestSmallSets})
        run([&] { test(tables); });
    fs::remove_all(root, ignored);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
