#include "model_window_session.h"

#include "active_model_use.h"
#include "async_task_manager.h"
#include "device_label.h"
#include "test_manager.h"
#include "training_activity.h"
#include "training_manager.h"

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>

namespace cyxwiz {

struct ModelWindowSession::Shared {
    mutable std::mutex mutex;
    std::condition_variable over;
    Snapshot now;          // guarded by mutex
    bool cancel = false;   // guarded by mutex
    bool close = false;    // guarded by mutex: let the model go when the job is over
    bool started = false;  // guarded by mutex: a worker has taken the job
    uint64_t task = 0;     // guarded by mutex
    ModelProgress watch;
    // Used by the running job alone; one runs at a time.
    std::shared_ptr<void> model;

    bool Cancelled(const LambdaTask& task_now) const {
        std::lock_guard<std::mutex> lock(mutex);
        return cancel || task_now.IsCancelRequested();
    }
    // A worker takes the job; false: it was stopped before.
    bool Take() {
        std::lock_guard<std::mutex> lock(mutex);
        started = !cancel;
        return started;
    }
    bool Closed() const {
        std::lock_guard<std::mutex> lock(mutex);
        return close;
    }
    bool Loaded() const {
        std::lock_guard<std::mutex> lock(mutex);
        return now.state.loaded;
    }
    // On a worker: the model's arrays belong to the device it was loaded on.
    void LetGo() {
        model.reset();
        std::lock_guard<std::mutex> lock(mutex);
        now.state.loaded = false;
        now.state.path.clear();
        now.facts.reset();
        now.result.reset();
    }
    // A job that gave nothing: stopped, or `error` kept in `where`.
    void Ended(LambdaTask& task_now, const std::string& error, std::string State::*where) {
        if (Cancelled(task_now)) {
            task_now.MarkCancelled();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            now.state.*where = error;
        }
        task_now.MarkFailed(error);
    }
    void Told(LambdaTask& task_now, const std::string& stage, int step, int steps) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            now.state.stage = stage;
            now.state.step = step;
            now.state.steps = steps;
        }
        task_now.ReportProgress(steps > 0 ? static_cast<float>(step) / steps : 0.0f, stage);
        if (watch) watch(stage, step, steps);
    }
};

ModelWindowSession::ModelWindowSession(Words words, Loader loader, ModelProgress watch)
    : words_(std::move(words)), loader_(std::move(loader)), shared_(std::make_shared<Shared>()) {
    shared_->watch = std::move(watch);
}

ModelWindowSession::~ModelWindowSession() {
    Cancel();
    std::unique_lock<std::mutex> lock(shared_->mutex);
    shared_->cancel = true;
    // A job still in the queue is not waited for: it will not be taken.
    shared_->over.wait(lock, [this] { return shared_->now.state.job == Job::None || !shared_->started; });
}

std::string ModelWindowSession::DeviceBusy() {
    if (auto busy = ActiveModelBusy(TrainingManager::Instance().IsTrainingActive(),
                                    TestManager::Instance().IsTestingActive());
        !busy.empty())
        return busy;
    return TrainingActivity::Busy() ? "Training is using the device" : std::string();
}

std::shared_ptr<void> ModelWindowSession::Ending(std::shared_ptr<ActiveModelUse> use) const {
    // The task manager lets a task's function go after it ran, and also when it
    // retires the task without running it.
    return std::shared_ptr<void>(nullptr, [shared = shared_, use = std::move(use)](void*) mutable {
        // All before the job is seen to be over. A load stopped before a worker
        // took it has not let the model before it go.
        if (!shared->Loaded()) shared->model.reset();
        use.reset();
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->now.state.job = Job::None;
        shared->now.state.stopping = false;
        shared->task = 0;
        shared->over.notify_all();
    });
}

std::string ModelWindowSession::Start(Job job, const std::string& task_name, const std::function<void(State&)>& before,
                                      std::function<void(Shared&, LambdaTask&)> work) {
    if (Read().state.job != Job::None) return "This window is still working";
    if (const std::string busy = DeviceBusy(); !busy.empty()) return busy;
    std::string why;
    auto use = ActiveModelUse::TryClaim(words_.window, TrainingManager::Instance().IsTrainingActive(),
                                        TestManager::Instance().IsTestingActive(), &why);
    if (!use) return why;
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        State& state = shared_->now.state;
        before(state);
        if (!state.loaded) {
            shared_->now.facts.reset();
            shared_->now.result.reset();
        }
        state.job = job;
        state.stopping = shared_->cancel = shared_->close = shared_->started = false;
        state.stage.clear();
        state.step = 0;
        state.steps = 1;
    }
    const uint64_t task = AsyncTaskManager::Instance().RunAsync(
        task_name, [shared = shared_, ending = Ending(std::move(use)), work = std::move(work)](LambdaTask& running) {
            if (shared->Take()) work(*shared, running);
            if (shared->Closed()) shared->LetGo();
        });
    std::lock_guard<std::mutex> lock(shared_->mutex);
    if (shared_->now.state.job != Job::None) shared_->task = task;
    return {};
}

std::string ModelWindowSession::Load(const std::filesystem::path& checkpoint) {
    return Start(
        Job::Loading, "Loading " + words_.model,
        [&](State& state) {
            state = {};
            state.path = checkpoint;
        },
        [checkpoint, loader = loader_](Shared& s, LambdaTask& task) {
            const auto cancelled = [&] { return s.Cancelled(task); };
            std::string error;
            try {
                s.model.reset();  // two models at once might not fit
                Loaded loaded = loader(checkpoint, cancelled, [&](const std::string& stage, int step, int steps) {
                    s.Told(task, stage, step, steps);
                });
                if (!cancelled()) {
                    s.model = std::move(loaded.model);
                    const std::string device = CurrentDeviceLabel();
                    std::lock_guard<std::mutex> lock(s.mutex);
                    s.now.facts = std::move(loaded.facts);
                    s.now.state.loaded = true;
                    s.now.state.device = device;
                    return;
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            s.Ended(task, error, &State::load_error);
        });
}

std::string ModelWindowSession::RunWork(const std::string& task_name, Work work) {
    if (!Read().state.loaded) return "Load " + words_.model + " first";
    return Start(
        Job::Running, task_name, [](State& state) { state.run_error.clear(); },
        [work = std::move(work)](Shared& s, LambdaTask& task) {
            std::string error;
            try {
                auto result = work(
                    s.model.get(), [&] { return s.Cancelled(task); },
                    [&](const std::string& stage, int step, int steps) { s.Told(task, stage, step, steps); });
                if (result) {
                    std::lock_guard<std::mutex> lock(s.mutex);
                    s.now.result = std::move(result);
                    return;
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            s.Ended(task, error, &State::run_error);
        });
}

void ModelWindowSession::Cancel() {
    uint64_t task = 0;
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (shared_->now.state.job == Job::None) return;
        shared_->cancel = shared_->now.state.stopping = true;
        task = shared_->task;
    }
    if (task) AsyncTaskManager::Instance().Cancel(task);
}

void ModelWindowSession::Close() {
    Cancel();
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        shared_->close = true;  // the running job lets the model go at its end
        if (shared_->now.state.job != Job::None || !shared_->now.state.loaded) return;
        // Not a job: it computes nothing, so it needs no turn on the device,
        // but no other may start before the model is gone.
        shared_->now.state.job = Job::Closing;
        shared_->cancel = shared_->started = false;
    }
    AsyncTaskManager::Instance().RunAsync("Closing " + words_.model,
                                          [shared = shared_, ending = Ending()](LambdaTask&) {
                                              if (shared->Take()) shared->LetGo();
                                          });
}

ModelWindowSession::Snapshot ModelWindowSession::Read() const {
    std::lock_guard<std::mutex> lock(shared_->mutex);
    return shared_->now;
}

}  // namespace cyxwiz
