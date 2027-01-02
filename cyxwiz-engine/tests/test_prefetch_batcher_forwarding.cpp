// A prefetching batcher answers the item lookups as its source does (Engine
// 2.0 core, TOFIX242 2.3d, TRN-15): items by number, how many there are, the
// part and name of an item, and the class names. Before, PrefetchBatcher fell
// back to the IBatcher defaults, so layer snapshots and sample lookups
// switched off whenever prefetch was on. The lookups also work while the
// worker is filling the queue, and leave the epoch's batches as they were.
#include "oracle/training_oracle_test.h"
#include "../src/core/prefetch_batcher.h"
#include "../src/core/training_pass.h"
#include <chrono>
#include <thread>

#include <iostream>
#include <atomic>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

// Six named items in two classes; items 0-3 are Train, 4 Val, 5 in no part.
// Batches carry row ids and two named fields (a padded one with lengths and
// one without): the wrapper's forwarding is under test, not a real batcher's
// features.
class KnownSource final : public cyxwiz::IBatcher {
public:
    cyxwiz::Batch GetNextBatch() override {
        if (++reads == fail_at) throw std::runtime_error("later source read failed");
        backend = af::getActiveBackend();
        device = af::getDevice();
        // Force execution on the worker, independently of the row-only batch.
        if (af::constant(7.0f, 1, 1, f32).scalar<float>() != 7.0f)
            throw std::runtime_error("worker device probe failed");
        if (cursor_ >= 4) return {};
        cyxwiz::Batch batch;
        batch.size = 2;
        batch.row_ids = {static_cast<int64_t>(cursor_), static_cast<int64_t>(cursor_ + 1)};
        // Row r's text is r + 1 ids of value r (padded with 0), its speaker r.
        const int64_t r0 = static_cast<int64_t>(cursor_), r1 = r0 + 1;
        const int64_t width = r1 + 1;
        std::vector<int64_t> text(static_cast<size_t>(2 * width), 0);
        for (int64_t i = 0; i < r0 + 1; ++i) text[static_cast<size_t>(i)] = r0;
        for (int64_t i = 0; i < r1 + 1; ++i) text[static_cast<size_t>(width + i)] = r1;
        const std::vector<int32_t> lengths = {static_cast<int32_t>(r0 + 1), static_cast<int32_t>(r1 + 1)};
        const std::vector<int64_t> speakers = {r0, r1};
        batch.fields.push_back({"text", cyxwiz::Tensor({2, static_cast<size_t>(width)}, text.data(), cyxwiz::DataType::Int64),
                                cyxwiz::Tensor({2}, lengths.data(), cyxwiz::DataType::Int32)});
        batch.fields.push_back({"speaker", cyxwiz::Tensor({2}, speakers.data(), cyxwiz::DataType::Int64), {}});
        cursor_ += 2;
        batch.last = cursor_ >= 4 && !fail_at;
        return batch;
    }
    void Reset() override { cursor_ = 0; }
    bool IsEpochComplete() const override { return cursor_ >= 4; }
    size_t GetNumBatches() const override { return 2; }
    size_t GetNumSamples() const override { return 4; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

    std::optional<cyxwiz::Batch> GetSourceSamples(const std::vector<size_t>& indices) override {
        cyxwiz::Batch batch;
        for (size_t index : indices) {
            if (index >= kCount) throw std::out_of_range("item " + std::to_string(index) + " is past the data");
            batch.row_ids.push_back(static_cast<int64_t>(index));
        }
        batch.size = indices.size();
        return batch;
    }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase != cyxwiz::BatcherPhase::Val; }
    size_t SourceSampleCount() const override { return kCount; }
    std::optional<cyxwiz::BatcherPhase> SourceSamplePart(size_t index) const override {
        if (index < 4) return cyxwiz::BatcherPhase::Train;
        if (index == 4) return cyxwiz::BatcherPhase::Val;
        return std::nullopt;
    }
    std::string SourceSampleName(size_t index) const override { return "item" + std::to_string(index) + ".png"; }
    std::vector<std::string> ClassNames() const override { return {"cat", "dog"}; }
    // Two items after one another say the same.
    bool ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows, std::vector<int32_t>& items,
                           std::string& error) const override {
        if (part != "text") {
            error = "no such part";
            return false;
        }
        items.clear();
        for (const int64_t row : rows) items.push_back(static_cast<int32_t>(row / 2));
        return true;
    }
    // One step fitted on the four Train items, or the one given; a stop asked
    // before fitting ends it.
    std::vector<cyxwiz::FittedStep> PrepareFittedSteps(const std::vector<cyxwiz::FittedStep>& given, bool may_fit,
                                                       const std::function<bool()>& stopped = {}) override {
        if (!given.empty()) return given;
        if (!may_fit) throw std::runtime_error("no step given");
        if (stopped && stopped()) throw std::runtime_error("stopped");
        cyxwiz::FittedStep step;
        step.kind = "test";
        step.fitted_on = 4;
        return {step};
    }
    // Counts its preparations; a stop asked ends one.
    void PrepareData(const std::function<bool()>& stopped = {}) override {
        if (stopped && stopped()) throw std::runtime_error("stopped");
        ++prepared;
    }
    int prepared = 0;

    int fail_at = 0;
    std::atomic<int> reads{0};
    std::atomic<int> backend{0};
    std::atomic<int> device{-1};

private:
    static constexpr size_t kCount = 6;
    size_t cursor_ = 0;
};

void CheckLookups(cyxwiz::IBatcher& prefetch, cyxwiz::IBatcher& source, const std::string& when) {
    const auto picked = prefetch.GetSourceSamples({1, 4});
    const auto expected = source.GetSourceSamples({1, 4});
    Check(picked.has_value() && expected.has_value() && picked->size == expected->size &&
              picked->row_ids == expected->row_ids,
          when + ": items by number are the source's");
    Check(prefetch.SourceSampleCount() == source.SourceSampleCount() && prefetch.SourceSampleCount() == 6,
          when + ": the item count is the source's");
    bool same_parts = true;
    for (size_t i = 0; i < 6; ++i) same_parts = same_parts && prefetch.SourceSamplePart(i) == source.SourceSamplePart(i);
    Check(same_parts, when + ": every item's part is the source's (none for an item left out)");
    Check(prefetch.HasPhase(cyxwiz::BatcherPhase::Test) && !prefetch.HasPhase(cyxwiz::BatcherPhase::Val),
          when + ": the parts it can read are the source's");
    Check(prefetch.SourceSampleName(4) == "item4.png", when + ": an item's name is the source's");
    Check(prefetch.ClassNames() == std::vector<std::string>({"cat", "dog"}), when + ": the class names are the source's");
    std::vector<int32_t> items;
    std::string why;
    Check(prefetch.ItemNumbersAtRows("text", {0, 1, 4}, items, why) && items == std::vector<int32_t>({0, 0, 2}) &&
              !prefetch.ItemNumbersAtRows("speaker", {0}, items, why) && why == "no such part",
          when + ": which rows are the same item is the source's, and so is why it does not say");
    bool refused = false;
    try {
        prefetch.GetSourceSamples({6});
    } catch (const std::out_of_range&) {
        refused = true;
    }
    Check(refused, when + ": an item past the data is refused, as the source refuses it");
}

// Each named field of a batch as its source made it: names in order, values,
// lengths (and none where there were none).
bool FieldsAsMade(const cyxwiz::Batch& batch) {
    if (batch.fields.size() != 2 || !batch.HasFields()) return false;
    const auto* text = batch.FindField("text");
    const auto* speaker = batch.FindField("speaker");
    if (!text || !speaker || batch.fields[0].name != "text" || batch.fields[1].name != "speaker" ||
        batch.FindField("audio") != nullptr)
        return false;
    if (!text->HasLengths() || speaker->HasLengths() || batch.row_ids.size() != 2) return false;
    const int64_t r0 = batch.row_ids[0];
    const auto shape = text->values.Shape();
    if (shape != std::vector<size_t>({2, static_cast<size_t>(r0 + 2)})) return false;
    const int64_t* ids = text->values.ReadData<int64_t>();
    const int32_t* lengths = text->lengths.ReadData<int32_t>();
    const int64_t* speakers = speaker->values.ReadData<int64_t>();
    for (size_t row = 0; row < 2; ++row) {
        const int64_t r = batch.row_ids[row];
        if (lengths[row] != r + 1 || speakers[row] != r) return false;
        for (size_t i = 0; i < shape[1]; ++i)
            if (ids[row * shape[1] + i] != (static_cast<int64_t>(i) < r + 1 ? r : 0)) return false;
    }
    return batch.data.Shape().empty() && batch.labels.Shape().empty() && !batch.HasLengths();
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_prefetch_batcher_forwarding")) return 1;
    const auto requested = cyxwiz::test::TrainingTestDevice();
    const auto route = cyxwiz::PrepareExecutionDeviceForRun(cyxwiz::ExecutionPolicy::Strict);
    Check(route.valid && route.execution_validated && !route.selection_fallback_applied &&
              route.requested_backend == cyxwiz::ExecutionDeviceSelectionBackendName(requested.type) &&
              route.requested_device_id == requested.id, "strict prefetch route matches the test request");

    auto source = std::make_shared<KnownSource>();
    KnownSource reference;
    cyxwiz::PrefetchBatcher prefetch(source, 2, "forwarding test");

    CheckLookups(prefetch, reference, "before the first batch");

    // With the worker running: the lookups answer and the epoch keeps its batches.
    prefetch.Reset();
    std::vector<int64_t> rows;
    cyxwiz::Batch first = prefetch.GetNextBatch();
    rows.insert(rows.end(), first.row_ids.begin(), first.row_ids.end());
    bool fields_kept = FieldsAsMade(first);
    CheckLookups(prefetch, reference, "mid-epoch");
    while (!prefetch.IsEpochComplete()) {
        const cyxwiz::Batch batch = prefetch.GetNextBatch();
        if (!batch.IsValid()) break;
        rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
        fields_kept = fields_kept && FieldsAsMade(batch);
    }
    Check(rows == std::vector<int64_t>({0, 1, 2, 3}), "a lookup mid-epoch leaves the epoch's batches as they were");
    Check(fields_kept, "each batch's named fields come through the queue as made: names, values, lengths");
    Check(source->reads == 2, "the producer stops at the marked last batch without an extra source read");
    prefetch.BeginEpoch(27);
    prefetch.SkipBatches(1);
    const auto tail = prefetch.GetNextBatch();
    Check(tail.row_ids == std::vector<int64_t>({2, 3}) && FieldsAsMade(tail) && tail.last &&
              prefetch.IsEpochComplete(), "resuming to the last batch finishes without a second consumer poll");
    prefetch.BeginEpoch(27);
    Check(prefetch.GetNextBatch().row_ids == std::vector<int64_t>({0, 1}), "new epoch discards previous state");
    prefetch.SkipBatches(1);
    Check(!prefetch.GetNextBatch().IsValid(), "skip while queued consumes the correct tail");

    bool null_refused = false;
    try {
        cyxwiz::PrefetchBatcher invalid(std::shared_ptr<cyxwiz::IBatcher>{}, 1, "null");
    } catch (const std::invalid_argument&) {
        null_refused = true;
    }
    Check(null_refused, "a null prefetch source is refused at construction");

    KnownSource replay;
    cyxwiz::PrefetchBatcher wrapped(replay, 1, "replay stop");
    cyxwiz::TrainingPassBatches pass(wrapped);
    wrapped.BeginEpoch(13);
    Check(!pass.Skip(2, [&] { return replay.reads.load() >= 1; }) && replay.reads == 1,
          "stop during checkpoint replay leaves the next source draw untouched");
    wrapped.BeginEpoch(13);
    Check(pass.Skip(1, [] { return false; }) && FieldsAsMade(wrapped.GetNextBatch()),
          "retry after cancellation replays a fresh epoch");
    wrapped.BeginEpoch(13);
    bool short_source = false;
    try { (void)pass.Skip(3, [] { return false; }); } catch (const std::runtime_error&) { short_source = true; }
    Check(short_source, "a checkpoint beyond the available data is refused");

    KnownSource delayed;
    delayed.fail_at = 3;
    cyxwiz::PrefetchBatcher ahead(delayed, 2, "queued error");
    const auto before = ahead.GetNextBatch();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (delayed.reads < 3 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto second = ahead.GetNextBatch();
    bool late_error = false;
    try { (void)ahead.GetNextBatch(); } catch (const std::runtime_error& e) {
        late_error = std::string(e.what()) == "later source read failed";
    }
    Check(before.row_ids == std::vector<int64_t>({0, 1}) && second.row_ids == std::vector<int64_t>({2, 3}) && late_error,
          "queued batches precede a later source failure");
    ahead.Reset();
    Check(ahead.GetNextBatch().row_ids == std::vector<int64_t>({0, 1}), "reset clears a late source error");
    Check(source->backend.load() == static_cast<int>(af::getActiveBackend()) &&
              source->device.load() == af::getDevice(),
          "worker source reads use the consumer's actual backend and device");

    // Failed activation reaches the consumer before any source work. Reset
    // clears the failure and a new worker can activate the same captured route.
    KnownSource activation_source;
    int activations = 0;
    cyxwiz::PrefetchBatcher activation(activation_source, 1, "activation test",
        [&](af::Backend backend, int device) {
            if (++activations == 1) throw std::runtime_error("test device activation failed");
            af::setBackend(backend);
            af::setDevice(device);
        });
    bool reported = false;
    try {
        (void)activation.GetNextBatch();
    } catch (const std::runtime_error& e) {
        reported = std::string(e.what()) == "test device activation failed";
    }
    Check(reported && activation_source.reads.load() == 0,
          "activation failure is reported with no source reads");
    Check(!activation.IsEpochComplete(), "activation failure is not a successful empty epoch");
    activation.Reset();
    Check(activation.GetNextBatch().row_ids == std::vector<int64_t>({0, 1}),
          "reset after activation failure starts a fresh worker successfully");

    // The steps fitted on the Train items are the source's.
    const auto fitted = prefetch.PrepareFittedSteps({}, true);
    cyxwiz::FittedStep given;
    given.kind = "given";
    const auto taken = prefetch.PrepareFittedSteps({given}, false);
    bool refused = false;
    try {
        prefetch.PrepareFittedSteps({}, false);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    Check(fitted.size() == 1 && fitted[0].fitted_on == 4 && taken.size() == 1 && taken[0].kind == "given" && refused,
          "the steps fitted on the Train items, a given step and a refusal are the source's");
    bool stopped = false;
    try {
        prefetch.PrepareFittedSteps({}, true, [] { return true; });
    } catch (const std::runtime_error&) {
        stopped = true;
    }
    Check(stopped, "the stop check reaches the source");
    prefetch.PrepareData();
    bool data_stopped = false;
    try {
        prefetch.PrepareData([] { return true; });
    } catch (const std::runtime_error&) {
        data_stopped = true;
    }
    Check(source->prepared == 1 && data_stopped, "preparing the data, and its stop check, reach the source");

    // The same answers when the wrapper borrows its source.
    KnownSource borrowed;
    cyxwiz::PrefetchBatcher borrowing(borrowed, 1, "forwarding test, borrowed source");
    CheckLookups(borrowing, reference, "borrowed source");

    if (g_failures) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "a prefetching batcher answers item lookups as its source does\n";
    return 0;
}
