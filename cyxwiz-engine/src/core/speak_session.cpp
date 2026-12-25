#include "speak_session.h"

#include "active_model_use.h"
#include "async_task_manager.h"
#include "device_label.h"
#include "test_manager.h"
#include "training_activity.h"
#include "training_manager.h"

#include <condition_variable>
#include <mutex>
#include <utility>

namespace cyxwiz {

struct SpeakSession::Shared {
    mutable std::mutex mutex;
    std::condition_variable over;
    Status status;            // guarded by mutex
    bool cancel = false;      // guarded by mutex
    bool close = false;       // guarded by mutex: let the model go when the job is over
    bool started = false;     // guarded by mutex: a worker has taken the job
    uint64_t task = 0;        // guarded by mutex
    SpeakProgress watch;
    // Used by the running job alone; one runs at a time.
    std::unique_ptr<SpeakModel> model;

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
    // On a worker: the model's arrays belong to the device it was loaded on.
    void LetGo() {
        model.reset();
        std::lock_guard<std::mutex> lock(mutex);
        status.facts.reset();
        status.result.reset();
        status.path.clear();
    }
    // A job that gave nothing: stopped, or `error` kept in `where`.
    void Ended(LambdaTask& task_now, const std::string& error, std::string Status::*where) {
        if (Cancelled(task_now)) {
            task_now.MarkCancelled();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            status.*where = error;
        }
        task_now.MarkFailed(error);
    }
    void Told(LambdaTask& task_now, const std::string& stage, int step, int steps) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            status.stage = stage;
            status.step = step;
            status.steps = steps;
        }
        task_now.ReportProgress(steps > 0 ? static_cast<float>(step) / steps : 0.0f, stage);
        if (watch) watch(stage, step, steps);
    }
};

SpeakSession::SpeakSession(SpeakProgress watch) : shared_(std::make_shared<Shared>()) {
    shared_->watch = std::move(watch);
}

SpeakSession::~SpeakSession() {
    Cancel();
    std::unique_lock<std::mutex> lock(shared_->mutex);
    shared_->cancel = true;
    // A job still in the queue is not waited for: it will not be taken.
    shared_->over.wait(lock, [this] { return shared_->status.job == Job::None || !shared_->started; });
}

std::string SpeakSession::DeviceBusy() {
    if (auto busy = ActiveModelBusy(TrainingManager::Instance().IsTrainingActive(),
                                    TestManager::Instance().IsTestingActive());
        !busy.empty())
        return busy;
    return TrainingActivity::Busy() ? "Training is using the device" : std::string();
}

std::shared_ptr<void> SpeakSession::Ending(std::shared_ptr<ActiveModelUse> use) const {
    // The task manager lets a task's function go after it ran, and also when it
    // retires the task without running it.
    return std::shared_ptr<void>(nullptr, [shared = shared_, use = std::move(use)](void*) mutable {
        use.reset();  // before the job is seen to be over
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->status.job = Job::None;
        shared->status.stopping = false;
        shared->task = 0;
        shared->over.notify_all();
    });
}

std::string SpeakSession::Start(Job job, const char* task_name, const std::function<void(Status&)>& before,
                                std::function<void(Shared&, LambdaTask&)> work) {
    if (Now().job != Job::None) return "This window is still working";
    if (const std::string busy = DeviceBusy(); !busy.empty()) return busy;
    std::string why;
    auto use = ActiveModelUse::TryClaim("Speak", TrainingManager::Instance().IsTrainingActive(),
                                        TestManager::Instance().IsTestingActive(), &why);
    if (!use) return why;
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        before(shared_->status);
        shared_->status.job = job;
        shared_->status.stopping = shared_->cancel = shared_->close = shared_->started = false;
        shared_->status.stage.clear();
        shared_->status.step = 0;
        shared_->status.steps = 1;
    }
    const uint64_t task = AsyncTaskManager::Instance().RunAsync(
        task_name, [shared = shared_, ending = Ending(std::move(use)), work = std::move(work)](LambdaTask& running) {
            if (shared->Take()) work(*shared, running);
            if (shared->Closed()) shared->LetGo();
        });
    std::lock_guard<std::mutex> lock(shared_->mutex);
    if (shared_->status.job != Job::None) shared_->task = task;
    return {};
}

std::string SpeakSession::Load(const std::filesystem::path& checkpoint) {
    return Start(
        Job::Loading, "Loading a speech model",
        [&](Status& status) {
            status = {};
            status.path = checkpoint;
        },
        [checkpoint](Shared& s, LambdaTask& task) {
            const auto cancelled = [&] { return s.Cancelled(task); };
            std::string error;
            try {
                s.model.reset();  // two models at once might not fit
                auto model = SpeakModel::Load(
                    checkpoint, cancelled,
                    [&](const std::string& stage, int step, int steps) { s.Told(task, stage, step, steps); });
                if (!cancelled()) {
                    s.model = std::move(model);
                    const std::string device = CurrentDeviceLabel();
                    std::lock_guard<std::mutex> lock(s.mutex);
                    s.status.facts = std::make_shared<const SpeakModel::Facts>(s.model->About());
                    s.status.device = device;
                    return;
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            s.Ended(task, error, &Status::load_error);
        });
}

std::string SpeakSession::Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options) {
    if (!Now().facts) return "Load a speech model first";
    return Start(
        Job::Speaking, "Generating speech", [](Status& status) { status.speak_error.clear(); },
        [text, speaker, options](Shared& s, LambdaTask& task) {
            std::string error;
            try {
                auto spoken = std::make_shared<Spoken>();
                spoken->audio = s.model->Speak(
                    text, speaker, options, [&] { return s.Cancelled(task); },
                    [&](const std::string& stage, int step, int steps) { s.Told(task, stage, step, steps); });
                if (!spoken->audio.cancelled) {
                    spoken->speaker = speaker;
                    spoken->peaks = PeaksOf(spoken->audio.samples);
                    spoken->mel = MelPictureOf(spoken->audio.mel, spoken->audio.frames, spoken->audio.bins);
                    std::lock_guard<std::mutex> lock(s.mutex);
                    s.status.result = std::move(spoken);
                    return;
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            s.Ended(task, error, &Status::speak_error);
        });
}

void SpeakSession::Cancel() {
    uint64_t task = 0;
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (shared_->status.job == Job::None) return;
        shared_->cancel = shared_->status.stopping = true;
        task = shared_->task;
    }
    if (task) AsyncTaskManager::Instance().Cancel(task);
}

void SpeakSession::Close() {
    Cancel();
    {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        shared_->close = true;  // the running job lets the model go at its end
        if (shared_->status.job != Job::None || !shared_->status.facts) return;
        // Not a job: it computes nothing, so it needs no turn on the device,
        // but no other may start before the model is gone.
        shared_->status.job = Job::Closing;
        shared_->cancel = shared_->started = false;
    }
    AsyncTaskManager::Instance().RunAsync("Closing a speech model",
                                          [shared = shared_, ending = Ending()](LambdaTask&) {
                                              if (shared->Take()) shared->LetGo();
                                          });
}

SpeakSession::Status SpeakSession::Now() const {
    std::lock_guard<std::mutex> lock(shared_->mutex);
    return shared_->status;
}

}  // namespace cyxwiz
