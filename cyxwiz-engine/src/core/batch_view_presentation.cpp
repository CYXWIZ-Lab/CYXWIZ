#include "batch_view_presentation.h"

#include "async_task_manager.h"
#include "count_text.h"

#include <cyxwiz/device.h>

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <utility>

namespace cyxwiz::batch_view {

namespace {

// How long the rest of the epoch is read for its filler: a large set is
// measured over its first batches.
constexpr std::chrono::seconds kMeasured{20};

double RealSteps(const Part& part) {
    double steps = 0.0;
    for (const int32_t length : part.lengths) steps += static_cast<double>(std::clamp<int64_t>(length, 0, static_cast<int64_t>(part.steps)));
    return steps;
}

std::string Percent(double share) { return fmt::format("{:.1f} %", share * 100.0); }

}  // namespace

const Part* FilledPart(const PreviewBatch& batch) {
    const Part* largest = nullptr;
    for (const Part& part : batch.parts)
        if (!part.lengths.empty() && (!largest || part.steps * part.values_a_step > largest->steps * largest->values_a_step))
            largest = &part;
    return largest;
}

void Filler::Add(const PreviewBatch& batch) {
    ++batches;
    const Part* part = FilledPart(batch);
    if (!part) return;
    const double steps = static_cast<double>(part->lengths.size()) * static_cast<double>(part->steps);
    all += steps;
    filler += steps - RealSteps(*part);
}

// What the worker and the screen share. The source is the worker's.
struct BatchPreview::Run {
    Make make;
    std::unique_ptr<BatchPreviewSource> source;
    std::atomic<bool> stop{false};

    std::mutex mutex;  // guards all below
    size_t wanted = 0;
    bool asked = true;  // for `wanted`, which the worker has not taken
    bool working = false;
    State state;
    size_t measured = 0;  // the epoch's batches in state.whole
};

void BatchPreview::Open(Make make, size_t number) {
    Close();
    run_ = std::make_shared<Run>();
    run_->make = std::move(make);
    run_->wanted = number;
    run_->state.reading = true;
    Start();
}

void BatchPreview::Go(size_t number) {
    if (!run_) return;
    {
        const std::lock_guard lock(run_->mutex);
        run_->wanted = number;
        run_->state.reading = true;
        run_->asked = true;
        if (run_->working) return;
    }
    Start();
}

void BatchPreview::Close() {
    if (run_) run_->stop = true;
    run_.reset();
}

BatchPreview::State BatchPreview::Now() const {
    if (!run_) return {};
    const std::lock_guard lock(run_->mutex);
    return run_->state;
}

void BatchPreview::Start() {
    run_->working = true;
    AsyncTaskManager::Instance().RunAsync("Reading a batch as training reads it", [run = run_](LambdaTask& task) {
        Device::ActivateProcessDeviceOnThisThread();
        Work(*run, [&] { return run->stop.load() || task.ShouldStop(); });
    });
}

void BatchPreview::Work(Run& run, const BatchPreviewSource::Stopped& stopped) {
    using Clock = std::chrono::steady_clock;
    const auto read = [&](size_t number, bool cells, PreviewBatch& batch, std::string& why) {
        try {
            if (!run.source) {
                auto source = run.make();
                if (!source->Open(stopped, why)) return false;
                run.source = std::move(source);
            }
            return run.source->Read(number, cells, batch, stopped, why);
        } catch (const std::exception& e) {
            why = e.what();
            return false;
        }
    };
    Clock::duration measuring{};
    for (;;) {
        size_t number = 0;
        bool shown = false;
        {
            const std::lock_guard lock(run.mutex);
            shown = std::exchange(run.asked, false);
            number = shown ? run.wanted : run.measured;
            const bool nothing_left = run.state.whole_done || !run.state.problem.empty() || measuring > kMeasured;
            if (stopped() || (!shown && nothing_left)) {
                // Stopped from the Tasks panel: the screen is still there.
                if (shown) run.state.problem = "Reading was stopped.";
                run.state.reading = false;
                run.working = false;
                return;
            }
        }
        const auto began = Clock::now();
        PreviewBatch batch;
        std::string why;
        const bool came = read(number, shown, batch, why);
        if (!shown) measuring += Clock::now() - began;
        const std::lock_guard lock(run.mutex);
        State& state = run.state;
        if (shown) {
            state.reading = run.asked;
            state.problem = came ? std::string() : !why.empty() ? why : stopped() ? "Reading was stopped." : "The batch could not be read.";
            if (came) state.batch = std::make_shared<const PreviewBatch>(std::move(batch));
            // Rows of one size are not filled up: there is nothing to measure.
            if (came && !FilledPart(*state.batch)) state.whole_done = true;
            continue;
        }
        if (came) state.whole.Add(batch);
        run.measured = number + 1;
        state.whole_done = !came || run.measured >= batch.batches;
    }
}

BatchView BuildBatchView(const PreviewBatch& batch, const Filler& whole, bool whole_done) {
    BatchView view;
    view.title = "Batch " + CountText(batch.number + 1) + " of " + CountText(batch.batches) + ", training, " + CountText(batch.rows) +
                 (batch.rows == 1 ? " row" : " rows");
    view.previous = batch.number > 0;
    view.next = batch.number + 1 < batch.batches;
    size_t shown = 0;
    for (size_t i = 0; i < batch.parts.size(); ++i) {
        const Part& part = batch.parts[i];
        view.columns.push_back({part.name, part.shape, part.preview, i});
        shown = std::max(shown, part.cells.size());
    }
    for (size_t r = 0; r < shown; ++r) {
        RowView row;
        if (r < batch.row_ids.size()) row.row = batch.row_ids[r];
        for (const Part& part : batch.parts) {
            CellView cell;
            if (r < part.cells.size()) {
                cell.text = part.cells[r].text;
                cell.file = part.cells[r].file;
            }
            if (r < part.lengths.size()) {
                cell.length = part.lengths[r];
                cell.real = part.steps > 0 ? std::clamp(static_cast<float>(part.lengths[r]) / static_cast<float>(part.steps), 0.0f, 1.0f) : 1.0f;
            }
            row.cells.push_back(std::move(cell));
        }
        view.rows.push_back(std::move(row));
    }
    if (shown < batch.rows) view.more = "The first " + CountText(shown) + " rows of " + CountText(batch.rows) + ".";

    const Part* filled = FilledPart(batch);
    if (!filled) {
        view.note = "Every row has one size, so nothing is filled up.";
        return view;
    }
    Filler here;
    here.Add(batch);
    view.tiles.push_back({"Filler in this batch", Percent(here.Share()), "of " + filled->name});
    const std::string of = whole.batches == 0   ? std::string("being measured")
                           : whole_done         ? "of " + filled->name + ", " + CountText(whole.batches) + (whole.batches == 1 ? " batch" : " batches")
                                                : "after " + CountText(whole.batches) + " of " + CountText(batch.batches) + " batches";
    view.tiles.push_back({"Filler over the whole set", whole.batches == 0 ? "..." : Percent(whole.Share()), of});
    view.note = "A batch is a block: short rows are filled up to the longest one, and the model works on the filler too.";
    return view;
}

}  // namespace cyxwiz::batch_view
