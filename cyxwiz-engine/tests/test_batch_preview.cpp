// See a batch (core/batch_view_presentation.h, core/batch_preview_source.h):
// how much of a batch is filler, a reader that works beside the screen and can
// be stopped, and that the rows shown are the ones a run reads: its batcher, its
// seed, its order, for a table and for recordings with their texts.

#include "matching_pairs_run_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/batch_preview_source.h"
#include "../src/core/gcc_diagnostics.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_checkpoint.h"

#include <arrow/api.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <thread>

namespace {
std::atomic<std::size_t> largest_block{0};
}

void* operator new(std::size_t bytes) {
    std::size_t largest = largest_block.load();
    while (bytes > largest && !largest_block.compare_exchange_weak(largest, bytes)) {
    }
    if (void* memory = std::malloc(bytes ? bytes : 1)) return memory;
    throw std::bad_alloc();
}
// GCC sees the free of the one and not the malloc of the other.
CYXWIZ_GCC_IGNORE_BEGIN("-Wmismatched-new-delete")
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
CYXWIZ_GCC_IGNORE_END

namespace {

namespace fs = std::filesystem;
namespace runs = cyxwiz::test::pair_runs;
using namespace cyxwiz::batch_view;

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << "\n";
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const BatchPreviewSource::Stopped kNever = [] { return false; };

Part Filled(const std::string& name, size_t steps, size_t values, std::vector<int32_t> lengths) {
    Part part;
    part.name = name;
    part.steps = steps;
    part.values_a_step = values;
    part.lengths = std::move(lengths);
    return part;
}

void TestFiller() {
    std::cout << "How much of a batch is filler\n";
    PreviewBatch batch;
    batch.batches = 3;
    batch.rows = 2;
    batch.parts = {Filled("text", 10, 1, {10, 10}), Filled("audio", 8, 40, {8, 4})};
    Check(FilledPart(batch) == &batch.parts[1], "the largest part counts");
    Filler filler;
    filler.Add(batch);
    Check(filler.Share() == 0.25, "4 of its 16 steps are filler");
    const BatchView view = BuildBatchView(batch, filler, false);
    Check(view.title == "Batch 1 of 3, training, 2 rows" && !view.previous && view.next, view.title);
    Check(view.tiles.size() == 2 && view.tiles[0].value == "25.0 %" && Has(view.tiles[1].note, "after 1 of 3"),
          "in this batch, and over the set as far as it was read: " + view.tiles[1].note);
    batch.parts[1].lengths.clear();
    batch.parts[0].lengths.clear();
    const BatchView flat = BuildBatchView(batch, {}, true);
    Check(flat.tiles.empty() && Has(flat.note, "one size"), "rows of one size have none");
}

// A source of three batches whose rows are as long as their batch's number.
class Three final : public BatchPreviewSource {
public:
    explicit Three(std::atomic<int>& reads, std::string refuse = {}) : reads_(reads), refuse_(std::move(refuse)) {}
    bool Open(const Stopped&, std::string& why) override {
        why = refuse_;
        return why.empty();
    }
    bool Read(size_t number, bool cells, PreviewBatch& batch, const Stopped&, std::string& why) override {
        ++reads_;
        if (number >= 3) {
            why = "The epoch has 3 batches.";
            return false;
        }
        batch.number = number;
        batch.batches = 3;
        batch.rows = 2;
        batch.parts = {Filled("text", 4, 1, {4, static_cast<int32_t>(number + 1)})};
        if (cells) batch.parts[0].cells = {{"a", {}}, {"b", {}}};
        return true;
    }

private:
    std::atomic<int>& reads_;
    std::string refuse_;
};

template <typename Done>
bool WaitFor(const BatchPreview& preview, Done&& done) {
    for (int i = 0; i < 1000; ++i) {
        if (done(preview.Now())) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

void TestReadingBesideTheScreen() {
    std::cout << "A reader beside the screen\n";
    std::atomic<int> reads{0};
    BatchPreview preview;
    Check(!preview.IsOpen() && !preview.Now().batch, "nothing is read before it is asked for");
    preview.Open([&reads] { return std::make_unique<Three>(reads); });
    Check(WaitFor(preview, [](const auto& s) { return s.batch && s.whole_done; }), "the first batch comes, then the filler of the whole epoch");
    BatchPreview::State state = preview.Now();
    Check(state.batch->number == 0 && state.batch->parts[0].cells.size() == 2 && !state.reading, "with its cells");
    Check(state.whole.batches == 3 && state.whole.filler == 6.0 && state.whole.all == 24.0, "every batch is counted once");
    preview.Go(2);
    Check(WaitFor(preview, [](const auto& s) { return s.batch->number == 2 && !s.reading; }), "another one comes when asked for");
    preview.Go(9);
    Check(WaitFor(preview, [](const auto& s) { return !s.problem.empty(); }) && preview.Now().batch->number == 2,
          "past the end it says so and keeps what it had: " + preview.Now().problem);
    preview.Go(1);
    Check(WaitFor(preview, [](const auto& s) { return s.batch->number == 1 && s.problem.empty(); }), "and reads on after that");
    const int read = reads;
    preview.Close();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Check(!preview.IsOpen() && reads == read, "closed, it reads no more");
    preview.Open([&reads] { return std::make_unique<Three>(reads, "The data is not loaded."); });
    Check(WaitFor(preview, [](const auto& s) { return !s.reading; }) && preview.Now().problem == "The data is not loaded.",
          "a source that cannot open says why");
}

// 20 rows: x is 0 to 19, the label "even" or "odd".
cyxwiz::TrainingConfiguration TableConfig(const std::string& name) {
    arrow::DoubleBuilder x;
    arrow::StringBuilder y;
    for (int i = 0; i < 20; ++i) {
        if (!x.Append(i).ok() || !y.Append(i % 2 ? "odd" : "even").ok()) throw std::runtime_error("the table");
    }
    const auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("kind", arrow::utf8())});
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(arrow::Table::Make(schema, {*x.Finish(), *y.Finish()}), name);
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = config.dataset_roles.train.dataset_name = name;
    config.dataset_roles.train.label_column = "kind";
    config.has_data_split = true;
    config.train_ratio = 0.8f;
    config.val_ratio = config.test_ratio = 0.1f;
    config.input_shape = {1};
    config.input_size = 1;
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.batch_size = 6;
    config.dataloader_seed = 7;
    return config;
}

void TestATable() {
    std::cout << "The rows of a table\n";
    const std::string name = "batch_preview_table";
    const cyxwiz::TrainingConfiguration config = TableConfig(name);
    // As a run reads them.
    auto run = config;
    auto set = cyxwiz::BuildArrowTrainingBatchers(run, cyxwiz::DataRegistry::Instance().GetArrowDataset(name), "kind", 6);
    set.train->BeginEpoch(cyxwiz::TrainingEpochSeed(7, 1));
    std::vector<std::vector<int64_t>> expected;
    for (auto batch = set.train->GetNextBatch(); batch.IsValid(); batch = set.train->GetNextBatch()) expected.push_back(batch.row_ids);

    cyxwiz::BatchPreviewRequest request;
    request.config = config;
    request.pins = {{"values", cyxwiz::kNumbersType, cyxwiz::DataPin::From::Together}, {"answer", cyxwiz::kCategoryType, cyxwiz::DataPin::From::Label}};
    const auto source = cyxwiz::MakeBatchPreviewSource(request);
    std::string why;
    if (!source->Open(kNever, why)) return Check(false, "it opens: " + why);
    std::vector<std::vector<int64_t>> shown;
    PreviewBatch batch;
    for (size_t b = 0; b < expected.size(); ++b) {
        batch = {};
        if (!source->Read(b, true, batch, kNever, why)) return Check(false, "batch " + std::to_string(b) + ": " + why);
        shown.push_back(batch.row_ids);
    }
    Check(expected.size() == 3 && batch.batches == 3 && shown == expected, "are the run's: its batches, in its order");
    batch = {};
    Check(source->Read(1, true, batch, kNever, why) && batch.row_ids == expected[1], "going back gives the same batch again");
    const int64_t row = batch.row_ids[0];
    Check(batch.parts.size() == 2 && batch.parts[0].name == "values" && batch.parts[0].cells[0].text == std::to_string(row) &&
              batch.parts[1].name == "answer" && batch.parts[1].cells[0].text == (row % 2 ? "odd" : "even"),
          "a cell a pin, by its name: " + batch.parts[0].cells[0].text + ", " + batch.parts[1].cells[0].text);
    Check(batch.parts[0].shape == "Float32 [6, 1]" && !FilledPart(batch), "with its shape, and nothing filled up: " + batch.parts[0].shape);
    Check(!source->Read(3, true, batch, kNever, why) && Has(why, "3 batches"), "there is no fourth: " + why);

    auto larger = config;
    Check(cyxwiz::UseLoaderSettings(larger, {{"batch_size", "100"}, {"seed", "7"}}).empty() && larger.batch_size == 100, "a batch size not applied yet");
    const auto one = cyxwiz::MakeBatchPreviewSource({larger, {}, {}, request.pins, {}, {}});
    batch = {};
    Check(one->Open(kNever, why) && one->Read(0, true, batch, kNever, why) && batch.rows == 16 && batch.batches == 1 &&
              batch.row_ids.size() == kShownRows, "is what the batch shows: every Train row, and 8 of them on the screen " + why);
    Check(!cyxwiz::UseLoaderSettings(larger, {{"views_per_row", "x"}}).empty(), "a setting that is no number is refused");
    auto balanced = config;
    Check(cyxwiz::UseLoaderSettings(balanced, {{"balance_classes", "true"}, {"balance_target", "12"}}).empty() && balanced.balance_classes &&
              balanced.balance_mode == "oversample" && balanced.balance_target == "12",
          "balancing on without a mode is oversampling, as a run takes it");

    // x of the 16 Train rows, less their mean and by their spread.
    auto normalized = config;
    normalized.preprocessing.has_normalization = true;
    normalized.preprocessing.norm_statistics = "training";
    const auto scaled = cyxwiz::MakeBatchPreviewSource({normalized, {}, {}, {}, {}, {}});
    double sum = 0.0, squares = 0.0;
    for (size_t b = 0; b < 3; ++b) {
        batch = {};
        if (!(b == 0 ? scaled->Open(kNever, why) : true) || !scaled->Read(b, true, batch, kNever, why)) return Check(false, "normalized batch: " + why);
        for (const auto& cell : batch.parts[0].cells) sum += std::stod(cell.text), squares += std::stod(cell.text) * std::stod(cell.text);
    }
    Check(shown[2] == batch.row_ids && std::abs(sum / 16.0) < 0.01 && std::abs(squares / 16.0 - 1.0) < 0.1,
          "Normalize from the training rows is on the values, as in a run: mean " + std::to_string(sum / 16.0) + ", squares " + std::to_string(squares / 16.0));

    auto nothing = config;
    nothing.dataset_name = nothing.dataset_roles.train.dataset_name = "batch_preview_nothing";
    const auto none = cyxwiz::MakeBatchPreviewSource({nothing, {}, {}, {}, {}, {}});
    Check(!none->Open(kNever, why) && !why.empty(), "data that is not there says what to do: " + why);
}

// 4,000 rows of 200 numbers: a run converts the 2.4 MB of its Train rows at once.
void TestAWideTable() {
    std::cout << "A few rows of a large table\n";
    const std::string name = "batch_preview_wide";
    const cyxwiz::TrainingConfiguration like = TableConfig(name);
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    arrow::DoubleBuilder numbers;
    arrow::StringBuilder kinds;
    for (int i = 0; i < 4000; ++i)
        if (!numbers.Append(i).ok() || !kinds.Append(i % 2 ? "odd" : "even").ok()) throw std::runtime_error("the table");
    const auto values = *numbers.Finish();
    for (int c = 0; c < 200; ++c) fields.push_back(arrow::field("x" + std::to_string(c), arrow::float64())), columns.push_back(values);
    fields.push_back(arrow::field("kind", arrow::utf8())), columns.push_back(*kinds.Finish());
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(arrow::Table::Make(arrow::schema(fields), columns), name);
    const auto source = cyxwiz::MakeBatchPreviewSource({like, {}, {}, {}, {}, {}});
    std::string why;
    PreviewBatch batch;
    largest_block = 0;
    const bool read = source->Open(kNever, why) && source->Read(0, true, batch, kNever, why);
    const std::size_t largest = largest_block.load();
    Check(read && batch.parts.at(0).shape == "Float32 [6, 200]" && largest < 1000000,
          "are read without converting all of it: at most " + std::to_string(largest) + " bytes at once " + why);
}

void TestSounds() {
    std::cout << "Sounds and texts\n";
    const auto graph = runs::PairsGraph("softmax", 1, 8);
    const auto config = runs::paired::Compile(graph.g);
    if (config.HasErrors()) return Check(false, "the graph compiles: " + runs::paired::ErrorsOf(config));
    const auto source = cyxwiz::MakeBatchPreviewSource({config, graph.g.nodes, graph.g.links, {}, {}, {}});
    std::string why;
    PreviewBatch batch;
    if (!source->Open(kNever, why) || !source->Read(0, true, batch, kNever, why)) return Check(false, "a batch comes: " + why);
    const auto part = [&](const std::string& name) -> const Part& {
        for (const Part& p : batch.parts)
            if (p.name == name) return p;
        throw std::runtime_error("no part " + name);
    };
    const Part& text = part("text");
    const Part& audio = part("audio");
    const auto row = static_cast<size_t>(batch.row_ids.at(0));
    Check(batch.rows == 8 && text.preview == cyxwiz::TypeOfData::Preview::Text && text.cells[0].text == runs::TextOf(row),
          "the text of a row is its recording's: " + text.cells[0].text);
    Check(audio.preview == cyxwiz::TypeOfData::Preview::Sound && fs::exists(audio.cells[0].file) &&
              audio.cells[0].text == "wavs/r" + std::to_string(row) + ".wav",
          "and its sound can be played from its file: " + audio.cells[0].text);
    int32_t longest = 0;
    for (const int32_t length : audio.lengths) longest = std::max(longest, length);
    Check(audio.lengths.size() == 8 && longest > 0 && static_cast<size_t>(longest) <= audio.steps && FilledPart(batch) == &audio,
          "each with its own steps, filled up to " + std::to_string(audio.steps));
    Filler filler;
    filler.Add(batch);
    Check(filler.Share() > 0.0 && filler.Share() < 1.0, "so " + std::to_string(filler.Share()) + " of the batch is filler");
    batch = {};
    Check(source->Read(1, false, batch, kNever, why) && part("audio").cells.empty() && part("audio").lengths.size() == 8, "only its lengths when they are all that is asked");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_batch_preview")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_batch_preview_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        TestFiller();
        TestReadingBesideTheScreen();
        TestATable();
        TestAWideTable();
        const runs::Registered speech("speech", runs::WritePairs(root / "pairs"));
        TestSounds();
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::cout << (failures ? "FAIL" : "PASS") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
