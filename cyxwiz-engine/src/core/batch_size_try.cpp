#include "batch_size_try.h"

#include "probe_diagnostics.h"
#include "role_transform.h"
#include "training_activity.h"
#include "training_failure.h"
#include "training_recipe.h"
#include "training_scratch_directory.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace cyxwiz {
namespace {

size_t StepsOf(const Tensor& tensor) { return tensor.Shape().size() > 1 ? tensor.Shape()[1] : 0; }

// The padded steps of each part whose rows have lengths, always in one order.
std::vector<size_t> PaddedParts(const Batch& batch) {
    std::vector<size_t> steps;
    if (batch.HasLengths()) steps.push_back(StepsOf(batch.data));
    if (batch.HasPair()) steps.push_back(StepsOf(batch.paired_data));
    for (const BatchField& field : batch.fields)
        if (field.HasLengths()) steps.push_back(StepsOf(field.values));
    return steps;
}

size_t Elements(const Batch& batch) {
    const auto of = [](const Tensor& tensor) { return TensorHasValues(tensor) ? tensor.NumElements() : size_t{0}; };
    size_t elements = of(batch.data) + of(batch.paired_data);
    for (const BatchField& field : batch.fields) elements += of(field.values);
    return elements;
}

// A run as the graph sets it, but for what ends it, scores it, saves it or
// takes some of its rows.
TrainingConfiguration TryConfiguration(TrainingConfiguration config, const std::string& scratch) {
    config.loader.rows = LoaderSettings::Rows::All;
    config.loader.batch_by = LoaderSettings::CountBy::Rows;
    config.loader.batches_per_epoch = 0;
    config.loader.stop_after_steps = 0;
    config.loader.stop_after_minutes = 0;
    // Every row once, and as many in a batch as were asked for: Rows per class
    // holds a batch to the classes there are, and drawn rows may miss the longest.
    config.loader.rows_per_class = 0;
    config.excluded_feature_columns = KeptOutColumns(config);  // the Weight column is no input of a try either
    config.loader.weight_column.clear();
    config.balance_classes = false;
    config.drop_last = false;
    // Gradients added up beside a batch's own: the second batch has both.
    config.grad_accum_steps = std::min(config.grad_accum_steps, 2);
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.generation_preview.enabled = false;
    config.learning_rate_range.enabled = false;
    config.checkpoint_dir = scratch;
    return config;
}

bool RanOutOfMemory(const std::string& error) {
    if (ClassifyTrainingFailure(error) == TrainingFailureKind::OutOfMemory) return true;
    std::string text = error;
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // How an OpenCL driver and the neural providers say it.
    for (const char* words : {"out of resources", "out_of_resources", "invalid buffer size", "invalid_buffer_size",
                              "alloc_failed", "memory object allocation"})
        if (text.find(words) != std::string::npos) return true;
    return false;
}

// Stops `executor` once `stop` is true, whatever it is at: preparing its data,
// waiting for the device, training.
class StopsWith {
public:
    StopsWith(TrainingExecutor& executor, const std::function<bool()>& stop)
        : thread_([this, &executor, &stop] {
              std::unique_lock lock(mutex_);
              while (!wake_.wait_for(lock, std::chrono::milliseconds(50), [this] { return ended_; }))
                  if (stop()) executor.Stop();
          }) {}
    ~StopsWith() {
        {
            const std::lock_guard lock(mutex_);
            ended_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }
    StopsWith(const StopsWith&) = delete;
    StopsWith& operator=(const StopsWith&) = delete;

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool ended_ = false;
    std::thread thread_;  // last: it reads the others
};

}  // namespace

Batch TakeLargestBatch(IBatcher& source, TriedRows& rows, const std::function<bool()>& enough) {
    rows.every_row = 0;
    rows.took_longest = false;
    Batch largest = source.GetNextBatch();
    if (!largest.IsValid()) throw std::runtime_error("the training data has no rows to try");
    if (largest.last || source.IsEpochComplete()) rows.every_row = source.GetNumSamples();
    std::vector<size_t> steps = PaddedParts(largest);
    const bool lengths_differ = !steps.empty();
    rows.longest.resize(steps.size(), 0);
    size_t elements = Elements(largest);
    const auto note = [&rows](const std::vector<size_t>& of) {
        for (size_t i = 0; i < of.size() && i < rows.longest.size(); ++i)
            rows.longest[i] = std::max(rows.longest[i], of[i]);
    };
    note(steps);
    while (lengths_differ && !(rows.all_read && steps == rows.longest)) {
        Batch next;
        if (!source.IsEpochComplete()) {
            if (enough()) return largest;
            next = source.GetNextBatch();
        }
        if (!next.IsValid()) {
            rows.all_read = true;
            break;
        }
        std::vector<size_t> next_steps = PaddedParts(next);
        note(next_steps);
        if (const size_t next_elements = Elements(next); next_elements > elements) {
            largest = std::move(next);
            steps = std::move(next_steps);
            elements = next_elements;
        }
    }
    rows.took_longest = true;
    return largest;
}

RepeatedBatch::RepeatedBatch(const IBatcher& source, Batch batch, size_t times, size_t ahead)
    : source_(source), batch_(std::move(batch)), times_(times) {
    const auto hold = [this](const Tensor& tensor) {
        if (TensorHasValues(tensor)) ahead_.emplace_back(static_cast<dim_t>(tensor.NumBytes()), u8);
    };
    for (; ahead > 0; --ahead) {
        hold(batch_.data);
        hold(batch_.labels);
        hold(batch_.paired_data);
        for (const BatchField& field : batch_.fields) hold(field.values);
    }
}

LargestBatchOutcome FindLargestBatch(const TrainingRecipe& recipe, TrainingConfiguration config, int first,
                                     const LargestBatchHooks& hooks) {
    LargestBatchOutcome refused;
    if (!recipe) {
        refused.error = recipe.error.empty() ? "this graph's data has no training run" : recipe.error;
        return refused;
    }
    const TrainingActivity activity(TrainingActivity::Kind::Probe);
    if (!activity) {
        refused.error = "a run or a memory estimate is using the device; search again when it has ended";
        return refused;
    }
    const TrainingScratchDirectory scratch;
    if (scratch.path().empty()) {
        refused.error = "no folder could be made for the tries' files; check that the temporary folder can be written";
        return refused;
    }
    const TrainingConfiguration settings = TryConfiguration(std::move(config), scratch.path().string());
    TriedRows rows;

    LargestBatchSearch search;
    search.first = first;
    search.seconds = hooks.seconds;
    search.cancelled = hooks.cancelled;
    search.on_try = hooks.on_try;
    search.step = [&](int batch_size, const std::function<bool()>& stop) {
        const ScopedProbeDiagnostics diagnostics(scratch.path());
        BatchTry tried;
        TrainingConfiguration run = settings;
        run.batch_size = batch_size;
        std::string error;
        const std::unique_ptr<TrainingExecutor> executor = recipe.make(std::move(run), batch_size, error);
        if (!executor) {
            tried.error = error.empty() ? "the run could not be built" : error;
            return tried;
        }
        TrainingExecutor::RoundRunResult trained;
        {
            const StopsWith stops(*executor, stop);
            trained = executor->TryBatchSize(batch_size, rows);
        }
        tried.every_row = static_cast<int>(rows.every_row);
        tried.longest_read = rows.took_longest;
        tried.error = trained.error;
        tried.result = trained.ok                      ? BatchTry::Result::Fits
                       : trained.cancelled             ? BatchTry::Result::Stopped
                       : RanOutOfMemory(trained.error) ? BatchTry::Result::TooLarge
                                                       : BatchTry::Result::Failed;
        return tried;
    };
    return SearchLargestBatch(search);
}

}  // namespace cyxwiz
