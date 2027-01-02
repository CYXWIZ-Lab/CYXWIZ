// Where a training run ends before its epochs do (TOFIX222: the Data Loader's
// Stop after steps and Stop after minutes), and one try of a batch size.
//
//   - a run that stops after steps or minutes ends as its last epoch does: on a
//     whole optimizer step, inside a window of accumulated gradients too, with
//     its last validation, its best and its resume checkpoint, and says why;
//   - resumed with a larger limit it ends on the weights of the run that was
//     never cut, bit for bit; with the same limit it trains nothing more;
//   - a schedule laid over the run ends with its steps;
//   - the minutes are training alone, read from a clock the test turns;
//   - a run without the settings trains as it did before they were there;
//   - a try of a batch size trains a model of its own on the longest rows,
//     gives the device its memory back, and the search over tries survives an
//     out-of-memory error.

#include "../src/core/arrow_dataset.h"
#include "../src/core/batch_size_try.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/executable_model.h"
#include "../src/core/run_limit.h"
#include "../src/core/training_activity.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "oracle/training_oracle_test.h"

#include <arrayfire.h>
#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using cyxwiz::Batch;
using cyxwiz::BatchTry;
using cyxwiz::TrainingExecutor;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 48 rows of noise, two classes; 36 to train: 6 batches of 6 an epoch.
std::shared_ptr<cyxwiz::ArrowDataset> Rows() {
    arrow::FloatBuilder x0, x1;
    arrow::Int32Builder label;
    uint32_t state = 12345u;
    const auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (int i = 0; i < 48; ++i) {
        (void)x0.Append(static_cast<float>(next() % 1000) / 1000.0f);
        (void)x1.Append(static_cast<float>(next() % 1000) / 1000.0f);
        (void)label.Append(static_cast<int32_t>(next() % 2));
    }
    std::vector<std::shared_ptr<arrow::Array>> columns(3);
    (void)x0.Finish(&columns[0]);
    (void)x1.Finish(&columns[1]);
    (void)label.Finish(&columns[2]);
    const auto schema = arrow::schema(
        {arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()), arrow::field("label", arrow::int32())});
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(schema, columns, 48), "run_ends");
}

cyxwiz::TrainingConfiguration Config() {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = "run_ends";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.05f;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.model_seed = 9;
    config.dataloader_seed = 4;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 6;
    config.epochs = 3;
    config.log_interval = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.dataset_roles.train = {"run_ends", "label", 1, true};
    const auto layer = [&config](gui::NodeType type, int units) {
        cyxwiz::CompiledLayer compiled;
        compiled.type = type;
        compiled.units = units;
        config.layers.push_back(compiled);
    };
    layer(gui::NodeType::Dense, 16);
    layer(gui::NodeType::ReLU, 0);
    layer(gui::NodeType::Dense, 2);
    return config;
}

using Weights = std::map<std::string, std::vector<float>>;
Weights WeightsOf(TrainingExecutor& executor) {
    Weights values;
    if (!executor.GetModel()) return values;
    for (const auto& [name, tensor] : executor.GetModel()->GetParameters()) {
        const float* data = tensor.Data<float>();
        values[name].assign(data, data + tensor.NumElements());
    }
    return values;
}

struct Run {
    cyxwiz::TrainingMetrics metrics;
    Weights weights;
    std::vector<float> losses;  // the training loss of each epoch
    int batches = 0;            // trained by this part of the run
};

// Trains `config`; into `folder` when it is given, from checkpoint `from` when
// that is.
Run Train(const cyxwiz::TrainingConfiguration& config, const fs::path& folder = {}, const fs::path& from = {},
          const std::function<void(TrainingExecutor&)>& prepare = {}, const std::function<void(int batch)>& on_batch = {}) {
    TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(Rows(), "label"));
    if (!folder.empty() || !from.empty()) {
        if (from.empty()) executor.SetRunFolder(folder);
        else executor.SetResumeFrom(from);
        executor.EnableResumeCheckpoints({"run_ends"}, 100);
    }
    if (prepare) prepare(executor);
    Run run;
    try {
        executor.Train(
            config.epochs, config.batch_size,
            [&](int, int batch, int, float, float) {
                ++run.batches;
                if (on_batch) on_batch(batch);
            },
            [&](int, float train_loss, float, float, float, float) { run.losses.push_back(train_loss); });
    } catch (const std::exception& e) {
        std::printf("       %s\n", e.what());
    }
    run.metrics = executor.GetMetrics();
    run.weights = WeightsOf(executor);
    return run;
}

std::string Ended(const Run& run) {
    return " (" + run.metrics.terminal_status + " " + run.metrics.terminal_reason + " after " +
           std::to_string(run.metrics.optimizer_step_count) + " steps, " + std::to_string(run.batches) + " batches)";
}

fs::path Checkpoint(const fs::path& folder, int epoch, int batch) {
    return folder / cyxwiz::TrainingResumeCheckpointName(epoch, batch);
}

// The losses the engine gave for this run before the settings existed.
void TestWithoutTheSettings() {
    const Run plain = Train(Config());
    const std::vector<float> before = {0.741335154f, 0.689298034f, 0.719604194f};
    bool same = plain.losses.size() == before.size();
    for (size_t i = 0; same && i < before.size(); ++i) same = std::abs(plain.losses[i] - before[i]) <= 1e-5f;
    std::string got;
    char text[32];
    for (const float loss : plain.losses) {
        std::snprintf(text, sizeof(text), " %.9g", loss);
        got += text;
    }
    Check(same && plain.metrics.terminal_reason == "completed_all_epochs",
          "a run without the settings has the losses it had before them:" + got);
    auto config = Config();
    config.loader.stop_after_steps = 1000;
    config.loader.stop_after_minutes = 1000;
    const Run unreached = Train(config);
    Check(unreached.weights == plain.weights && unreached.losses == plain.losses &&
              unreached.metrics.terminal_reason == "completed_all_epochs",
          "limits it never reaches change nothing, bit for bit" + Ended(unreached));
    Check(plain.metrics.data_wait_share >= 0.0f && plain.metrics.data_wait_share <= 1.0f && plain.metrics.try_note.empty(),
          "its share of time spent waiting for data is known");
}

void TestStopAfterSteps(const fs::path& work) {
    auto whole = Config();  // 18 steps
    const Run straight = Train(whole);
    auto config = Config();
    config.loader.stop_after_steps = 8;
    const fs::path folder = work / "steps";
    const Run cut = Train(config, folder);
    Check(cut.metrics.terminal_status == "completed" && cut.metrics.terminal_reason == "stop_after_steps_8" &&
              cut.metrics.optimizer_step_count == 8 && cut.batches == 8,
          "the run trains its 8 steps and no more" + Ended(cut));
    Check(cut.metrics.last_validated_epoch == 2 && cut.losses.size() == 2,
          "its cut epoch ends as an epoch does, with its validation");
    Check(cut.metrics.status_message.find("8 optimizer steps of Stop after steps") != std::string::npos,
          "it says why it ended: " + cut.metrics.status_message);
    Check(fs::exists(Checkpoint(folder, 2, 2) / "manifest.json"), "a resume checkpoint holds the step it ended on");

    config.loader.stop_after_steps = 0;
    const Run gone_on = Train(config, {}, Checkpoint(folder, 2, 2));
    Check(gone_on.batches == 10 && !gone_on.weights.empty() && gone_on.weights == straight.weights,
          "resumed without the limit it ends on the weights of the run that was never cut, bit for bit" + Ended(gone_on));
    config.loader.stop_after_steps = 8;
    const Run again = Train(config, {}, Checkpoint(folder, 2, 2));
    Check(again.batches == 0 && again.metrics.terminal_reason == "stop_after_steps_8" &&
              again.metrics.terminal_status == "completed" && again.weights == cut.weights,
          "resumed with the same limit it is complete and trains nothing" + Ended(again));
}

void TestStepsAtAnEpochEnd(const fs::path& work) {
    auto config = Config();
    config.loader.stop_after_steps = 6;
    const fs::path folder = work / "epoch_end";
    const Run cut = Train(config, folder);
    Check(cut.metrics.terminal_reason == "stop_after_steps_6" && cut.batches == 6 && cut.losses.size() == 1 &&
              fs::exists(Checkpoint(folder, 2, 0) / "manifest.json"),
          "steps that end with an epoch end the run there, the epoch whole" + Ended(cut));
    const Run again = Train(config, {}, Checkpoint(folder, 2, 0));
    Check(again.batches == 0 && again.metrics.terminal_reason == "stop_after_steps_6" && again.weights == cut.weights,
          "and it is complete when resumed" + Ended(again));
    config.epochs = 1;
    const Run epochs = Train(config);
    Check(epochs.metrics.terminal_reason == "completed_all_epochs", "epochs that end with the limit are the reason given");
}

void TestOneStep(const fs::path& work) {
    auto config = Config();
    config.loader.stop_after_steps = 1;
    config.save_best_checkpoint = true;
    const fs::path folder = work / "one";
    const Run one = Train(config, folder);
    Check(one.batches == 1 && one.metrics.optimizer_step_count == 1 && one.metrics.last_validated_epoch == 1 &&
              fs::exists(folder / cyxwiz::TrainingBestCheckpointName(1) / "manifest.json"),
          "a run of one step is validated and keeps its best" + Ended(one));
}

// Windows of 4 batches: an epoch of 6 has a step after 4 and one after 6.
void TestAccumulation(const fs::path& work) {
    auto config = Config();
    config.grad_accum_steps = 4;
    const Run straight = Train(config);
    config.loader.stop_after_steps = 3;
    const fs::path folder = work / "window";
    const Run cut = Train(config, folder);
    Check(cut.metrics.optimizer_step_count == 3 && cut.batches == 10 && cut.metrics.terminal_reason == "stop_after_steps_3" &&
              fs::exists(Checkpoint(folder, 2, 4) / "manifest.json"),
          "a limit ends the run when its window of batches is stepped, not inside one" + Ended(cut));
    config.loader.stop_after_steps = 0;
    const Run gone_on = Train(config, {}, Checkpoint(folder, 2, 4));
    Check(!gone_on.weights.empty() && gone_on.weights == straight.weights,
          "no gradient is lost or used twice: resumed, it ends on the uncut run's weights" + Ended(gone_on));
}

// 60 batches at most: on OpenCL a run of more than 64 multiplies with BLAS, which
// rounds otherwise (ScopedLinearExecution::ShortRun).
void TestSchedule() {
    for (const std::string& schedule : {std::string("warmup_cosine"), std::string("one_cycle"), std::string("warmup_linear")}) {
        auto short_run = Config();
        short_run.epochs = 1;
        short_run.lr_schedule = schedule;
        auto config = short_run;
        config.epochs = 10;
        config.loader.stop_after_steps = 6;
        const Run cut = Train(config), whole = Train(short_run);
        Check(cut.batches == 6 && !cut.weights.empty() && cut.weights == whole.weights,
              schedule + ": 10 epochs stopped after 6 steps are scheduled as a run of 6 steps, bit for bit" + Ended(cut));
    }
}

void TestEarlyStopping() {
    auto config = Config();
    config.epochs = 40;
    config.early_stopping_patience = 2;
    const Run alone = Train(config);
    config.loader.stop_after_steps = 200;
    const Run with = Train(config);
    Check(alone.metrics.terminal_status == "early_stopped" && with.metrics.terminal_reason == alone.metrics.terminal_reason &&
              with.batches == alone.batches,
          "early stopping still ends a run that comes to it first" + Ended(with));
    config.loader.stop_after_steps = 2;
    const Run first = Train(config);
    Check(first.metrics.terminal_status == "completed" && first.metrics.terminal_reason == "stop_after_steps_2",
          "and the steps end one that comes to them first" + Ended(first));
}

// A clock that moves 15 seconds with every batch.
struct TurnedClock {
    std::atomic<long long> seconds{1000};
    std::atomic<int> read_paused{0};
    std::function<void(TrainingExecutor&)> Give() {
        return [this](TrainingExecutor& executor) {
            executor.SetRunClock([this, &executor] {
                if (executor.IsPaused()) ++read_paused;
                return cyxwiz::RunClock::Time{} + std::chrono::seconds(seconds.load());
            });
        };
    }
    std::function<void(int)> EachBatch() {
        return [this](int) { seconds += 15; };
    }
};

// Stop pressed while the epoch that ended the run is being closed.
void TestStopAsItEnds() {
    for (const bool plateau : {false, true}) {
        auto config = Config();
        if (plateau) {
            config.learning_rate = 0.0f;
            config.early_stopping_patience = 1;
        } else {
            config.loader.stop_after_steps = 8;
        }
        TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(Rows(), "label"));
        executor.Train(config.epochs, config.batch_size, {}, [&](int epoch, float, float, float, float, float) {
            if (epoch == 2) executor.Stop();
        });
        const auto metrics = executor.GetMetrics();
        Check(metrics.current_epoch == 2 && metrics.terminal_status == "cancelled" && metrics.terminal_reason == "user_cancelled",
              std::string(plateau ? "a plateau" : "the last step") + " and a Stop at once are a stopped run (" + metrics.terminal_status +
                  " " + metrics.terminal_reason + ")");
    }
}

void TestStopAfterMinutes(const fs::path& work) {
    auto config = Config();
    const Run straight = Train(config);
    config.loader.stop_after_minutes = 1;
    const fs::path folder = work / "minutes";
    TurnedClock clock;
    const Run cut = Train(config, folder, {}, clock.Give(), clock.EachBatch());
    Check(cut.batches == 4 && cut.metrics.terminal_reason == "stop_after_minutes_1" &&
              cut.metrics.terminal_status == "completed" && cut.metrics.last_validated_epoch == 1,
          "a minute of batches of 15 seconds is 4 batches, then the closing validation" + Ended(cut));

    config.loader.stop_after_minutes = 2;
    TurnedClock later;
    later.seconds = 500000;  // another day
    const Run more = Train(config, {}, Checkpoint(folder, 1, 4), later.Give(), later.EachBatch());
    Check(more.batches == 4 && more.metrics.optimizer_step_count == 8,
          "resumed with two minutes it trains the second one: the first counts" + Ended(more));
    config.loader.stop_after_minutes = 0;
    const Run gone_on = Train(config, {}, Checkpoint(folder, 1, 4));
    Check(!gone_on.weights.empty() && gone_on.weights == straight.weights, "without a limit it ends as the uncut run");

    // Paused after its second batch for 1000 seconds
    config.loader.stop_after_minutes = 1;
    TurnedClock paused;
    TrainingExecutor* running = nullptr;
    std::thread resumer;
    const Run rested = Train(
        config, {}, {},
        [&](TrainingExecutor& executor) {
            running = &executor;
            paused.Give()(executor);
        },
        [&](int batch) {
            paused.seconds += 15;
            if (batch != 2 || resumer.joinable()) return;
            running->Pause();
            resumer = std::thread([&] {
                while (paused.read_paused.load() == 0) std::this_thread::yield();
                paused.seconds += 1000;
                running->Resume();
            });
        });
    if (resumer.joinable()) resumer.join();
    Check(rested.batches == 4 && rested.metrics.terminal_reason == "stop_after_minutes_1",
          "the time a run stands paused does not count" + Ended(rested));
}

// Rows of `lengths` steps of two numbers, in this order, `batch` at a time.
class LengthsBatcher final : public cyxwiz::IBatcher {
public:
    LengthsBatcher(std::vector<int> lengths, size_t batch, bool padded)
        : lengths_(std::move(lengths)), batch_(batch), padded_(padded) {}
    Batch GetNextBatch() override {
        Batch batch;
        if (IsEpochComplete()) return batch;
        ++read;
        batch.size = std::min(batch_, lengths_.size() - at_);
        const std::vector<int32_t> lengths(lengths_.begin() + static_cast<std::ptrdiff_t>(at_),
                                           lengths_.begin() + static_cast<std::ptrdiff_t>(at_ + batch.size));
        const auto steps = static_cast<size_t>(*std::max_element(lengths.begin(), lengths.end()));
        const std::vector<float> values(batch.size * steps * 2, 0.5f);
        batch.data = cyxwiz::Tensor({batch.size, steps, size_t{2}}, values.data(), cyxwiz::DataType::Float32);
        if (padded_) batch.lengths = cyxwiz::Tensor({batch.size}, lengths.data(), cyxwiz::DataType::Int32);
        at_ += batch.size;
        batch.last = IsEpochComplete();
        return batch;
    }
    void Reset() override { at_ = 0; }
    bool IsEpochComplete() const override { return at_ >= lengths_.size(); }
    size_t GetNumBatches() const override { return (lengths_.size() + batch_ - 1) / batch_; }
    size_t GetNumSamples() const override { return lengths_.size(); }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}
    int read = 0;

private:
    std::vector<int> lengths_;
    size_t batch_;
    bool padded_;
    size_t at_ = 0;
};

void TestLongestRows() {
    const auto never = [] { return false; };
    const auto steps = [](const Batch& batch) { return batch.data.Shape()[1]; };
    const std::vector<int> lengths = {3, 4, 9, 2, 5, 5, 1, 1};
    cyxwiz::TriedRows rows;
    LengthsBatcher first(lengths, 2, true);
    Check(steps(cyxwiz::TakeLargestBatch(first, rows, never)) == 9 && rows.took_longest && rows.all_read && first.read == 4,
          "the first try reads the pass and trains on the batch with the longest row");
    LengthsBatcher second(lengths, 4, true);
    Check(steps(cyxwiz::TakeLargestBatch(second, rows, never)) == 9 && rows.took_longest && second.read == 1,
          "a later one stops at the first batch that long");
    cyxwiz::TriedRows hurried;
    LengthsBatcher slow(lengths, 2, true);
    Check(steps(cyxwiz::TakeLargestBatch(slow, hurried, [] { return true; })) == 4 && !hurried.took_longest,
          "one that must stop reading says it did not see them all");
    cyxwiz::TriedRows even;
    LengthsBatcher same({6, 6, 6, 6, 6}, 2, false);
    Check(steps(cyxwiz::TakeLargestBatch(same, even, never)) == 6 && even.took_longest && same.read == 1 && even.every_row == 0,
          "rows of one size: the first batch will do");
    LengthsBatcher all({6, 6, 6}, 8, false);
    cyxwiz::TakeLargestBatch(all, even, never);
    Check(even.every_row == 3, "a batch that holds every row says how many they are");
    LengthsBatcher none({}, 2, false);
    std::string refusal;
    try {
        cyxwiz::TakeLargestBatch(none, even, never);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal == "the training data has no rows to try", "a set without rows is refused: " + refusal);
}

size_t HeldBytes() {
    size_t allocated = 0, buffers = 0, held = 0, held_buffers = 0;
    af::deviceMemInfo(&allocated, &buffers, &held, &held_buffers);
    return held;
}

void TestOneTry() {
    LengthsBatcher source({1000, 1000}, 2, false);
    const size_t one = 2 * 1000 * 2 * sizeof(float), start = HeldBytes();
    {
        const cyxwiz::RepeatedBatch alone(source, source.GetNextBatch(), 1, 0);
        const size_t held = HeldBytes();
        source.Reset();
        const cyxwiz::RepeatedBatch with_two(source, source.GetNextBatch(), 1, 2);
        const size_t more = HeldBytes() - held;
        Check(more >= 2 * one && more < 4 * one,
              "a try holds the room of the batches a run makes ahead (" + std::to_string(more) + " bytes for two of " +
                  std::to_string(one) + ")");
    }
    Check(HeldBytes() == start, "and gives it back");

    const auto dataset = Rows();
    const size_t before = HeldBytes();
    auto config = Config();
    config.prefetch_factor = 2;
    TrainingExecutor executor(std::move(config), cyxwiz::RunBatchers::Table(dataset, "label"));
    cyxwiz::TriedRows rows;
    const auto tried = executor.TryBatchSize(12, rows);
    Check(tried.ok && tried.steps == 2 && tried.samples == 24 && rows.every_row == 0,
          "a try of 12 rows trains them for two optimizer steps " + tried.error);
    Check(executor.GetModel() == nullptr && HeldBytes() == before,
          "and holds nothing on the device after it (" + std::to_string(HeldBytes()) + " bytes, " + std::to_string(before) +
              " before)");
    Check(!executor.TryBatchSize(12, rows).ok, "an executor tries once");
}

void TestSearch(const fs::path& work) {
    const cyxwiz::TrainingRecipe recipe = cyxwiz::ArrowTrainingRecipe(Rows(), "label");
    auto config = Config();
    config.checkpoint_dir = (work / "search").string();
    config.save_best_checkpoint = true;
    config.grad_accum_steps = 8;
    config.loader.stop_after_steps = 1;
    std::vector<int> sizes;
    cyxwiz::LargestBatchHooks hooks;
    hooks.on_try = [&sizes](int batch_size, int) { sizes.push_back(batch_size); };
    const size_t before = HeldBytes();
    auto found = cyxwiz::FindLargestBatch(recipe, config, 8, hooks);
    Check(found.end == cyxwiz::LargestBatchOutcome::End::EveryRow && found.batch_size == 36 &&
              sizes == std::vector<int>({8, 16, 32, 64}),
          "a small table fits whole: " + LargestBatchWords(found));
    Check(!fs::exists(work / "search") && HeldBytes() == before, "the search writes no checkpoint and leaves the device as it was");

    // A device that is full at 20 rows
    cyxwiz::TrainingRecipe full = recipe;
    full.make = [&recipe](cyxwiz::TrainingConfiguration run, int batch_size, std::string& error) {
        if (batch_size <= 20) return recipe.make(std::move(run), batch_size, error);
        return std::make_unique<TrainingExecutor>(
            std::move(run), cyxwiz::RunBatchers::RolesFrom([](const cyxwiz::TrainingConfiguration&, int) -> cyxwiz::RoleBatchers {
                throw std::runtime_error("ArrayFire Exception (Device out of memory:101)");
            }));
    };
    found = cyxwiz::FindLargestBatch(full, config, 8, {});
    Check(found.end == cyxwiz::LargestBatchOutcome::End::Found && found.batch_size == 20 && found.too_large == 22 &&
              HeldBytes() == before,
          "after an out-of-memory error it goes on with fewer rows: " + LargestBatchWords(found));

    // Files with Rows per class: a batch never has more rows than its classes give (RowOrder).
    cyxwiz::TrainingRecipe classes = recipe;
    bool drawn = false;
    classes.make = [&](cyxwiz::TrainingConfiguration run, int batch_size, std::string& error) {
        drawn |= run.balance_classes || !run.loader.weight_column.empty();
        if (run.loader.rows_per_class > 0) batch_size = std::min(batch_size, run.loader.rows_per_class * 2);
        return recipe.make(std::move(run), batch_size, error);
    };
    auto dealt = config;
    dealt.loader.rows_per_class = 4;
    dealt.loader.weight_column = "weight";
    dealt.balance_classes = true;
    found = cyxwiz::FindLargestBatch(classes, dealt, 8, {});
    Check(found.batch_size == 36 && !drawn, "a setting that deals or draws the rows does not hide how many fit: " + LargestBatchWords(found));

    std::atomic<int> tries{0};
    cyxwiz::LargestBatchHooks stopped;
    stopped.on_try = [&tries](int, int) { ++tries; };
    stopped.cancelled = [&tries] { return tries.load() >= 2; };
    found = cyxwiz::FindLargestBatch(recipe, config, 4, stopped);
    Check(found.end == cyxwiz::LargestBatchOutcome::End::Cancelled && found.batch_size <= 8, LargestBatchWords(found));

    const cyxwiz::TrainingActivity busy;
    found = cyxwiz::FindLargestBatch(recipe, config, 8, {});
    Check(found.tries == 0 && found.error.find("using the device") != std::string::npos,
          "while a run trains it does not start: " + found.error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_run_ends")) return 1;
    spdlog::set_level(spdlog::level::err);
    const fs::path work = fs::temp_directory_path() / "cyxwiz_run_ends";
    fs::remove_all(work);
    fs::create_directories(work);
    {
        const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
        TestWithoutTheSettings();
        TestStopAfterSteps(work);
        TestStepsAtAnEpochEnd(work);
        TestOneStep(work);
        TestAccumulation(work);
        TestSchedule();
        TestEarlyStopping();
        TestStopAsItEnds();
        TestStopAfterMinutes(work);
        TestLongestRows();
        TestOneTry();
        TestSearch(work);
    }
    fs::remove_all(work);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device " + device_problem);
    std::printf(failures ? "%d check(s) failed\n" : "Run ends passed\n", failures);
    return failures ? 1 : 0;
}
