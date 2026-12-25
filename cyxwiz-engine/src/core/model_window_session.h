#pragma once

// The work behind a window that loads a trained model and runs it (Speak,
// Clean a Recording): on a worker (Tasks shows it), one job at a time. No
// ImGui. Call it from one thread (the UI's); no call waits for the job but the
// destructor, which stops it and waits.
//
// It takes turns with Train, Test and the jobs that run the active model as
// those do (training_activity.h, active_model_use.h): a job is refused, with
// the reason, while one of them runs.
//
// A window's own session derives from ModelSession<its model, its result> and
// adds the calls that Run the model.

#include "loaded_model.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace cyxwiz {

class ActiveModelUse;
class LambdaTask;

class ModelWindowSession {
public:
    // Closing: the model is being let go.
    enum class Job { None, Loading, Running, Closing };

    // What every window shows of it (ModelSession::Status adds the model's
    // facts and the result).
    struct State {
        Job job = Job::None;
        bool stopping = false;  // cancelled, not yet over
        std::string stage;      // ModelProgress's words
        int step = 0, steps = 1;

        std::filesystem::path path;  // what Load was asked for last
        bool loaded = false;         // a model is there
        std::string device;          // "OpenCL · GeForce GTX 1050 Ti", the model's
        std::string load_error;      // why the last Load gave no model
        std::string run_error;       // why the last run gave no result
    };

    struct Words {
        std::string window;  // whose turn on the device it is: "Speak" is running
        std::string model;   // "a speech model"
    };

    ~ModelWindowSession();
    ModelWindowSession(const ModelWindowSession&) = delete;
    ModelWindowSession& operator=(const ModelWindowSession&) = delete;

    // Reads a checkpoint or run folder in place of the model there is, which
    // is let go first. "" when it started, else why not.
    std::string Load(const std::filesystem::path& checkpoint);
    // Asks the job to stop; State says `stopping` until it has.
    void Cancel();
    // Cancels, then lets the model go on a worker: its memory is the device's.
    void Close();

    // Why Load and a run would be refused for another job's sake; "" when free.
    static std::string DeviceBusy();

protected:
    // The model, its facts and a result, of the types ModelSession knows.
    struct Loaded {
        std::shared_ptr<void> model;
        std::shared_ptr<const void> facts;
    };
    using Loader =
        std::function<Loaded(const std::filesystem::path&, const ModelCancel&, const ModelProgress&)>;
    using Work = std::function<std::shared_ptr<const void>(void* model, const ModelCancel&, const ModelProgress&)>;
    struct Snapshot {
        State state;
        std::shared_ptr<const void> facts, result;
    };

    // `watch` (tests): called on the worker with each stage told.
    ModelWindowSession(Words words, Loader loader, ModelProgress watch);
    // Runs the loaded model as the task `task`. A result takes the last one's
    // place; null: it was stopped. "" when it started, else why not.
    std::string RunWork(const std::string& task, Work work);
    Snapshot Read() const;

private:
    struct Shared;
    // What the task holds until it is over, run or not: its end is the job's.
    std::shared_ptr<void> Ending(std::shared_ptr<ActiveModelUse> use = nullptr) const;
    std::string Start(Job job, const std::string& task, const std::function<void(State&)>& before,
                      std::function<void(Shared&, LambdaTask&)> work);

    const Words words_;
    const Loader loader_;
    std::shared_ptr<Shared> shared_;
};

// `Model` has Facts, a static Load(checkpoint, cancel, progress) that gives a
// std::unique_ptr<Model>, and About().
template <class Model, class Result>
class ModelSession : public ModelWindowSession {
public:
    using Facts = typename Model::Facts;
    struct Status : State {
        std::shared_ptr<const Facts> facts;    // null: no model is loaded
        std::shared_ptr<const Result> result;  // the last of this model
    };
    Status Now() const {
        Snapshot read = Read();
        Status now;
        static_cast<State&>(now) = std::move(read.state);
        now.facts = std::static_pointer_cast<const Facts>(read.facts);
        now.result = std::static_pointer_cast<const Result>(read.result);
        return now;
    }

protected:
    ModelSession(Words words, ModelProgress watch)
        : ModelWindowSession(
              std::move(words),
              [](const std::filesystem::path& checkpoint, const ModelCancel& cancel, const ModelProgress& progress) {
                  std::shared_ptr<Model> model = Model::Load(checkpoint, cancel, progress);
                  auto facts = std::make_shared<const Facts>(model->About());
                  return Loaded{std::move(model), std::move(facts)};
              },
              std::move(watch)) {}

    std::string Run(const std::string& task, std::function<std::shared_ptr<const Result>(
                                                 Model&, const ModelCancel&, const ModelProgress&)> work) {
        return RunWork(task, [work = std::move(work)](void* model, const ModelCancel& cancel,
                                                      const ModelProgress& progress) -> std::shared_ptr<const void> {
            return work(*static_cast<Model*>(model), cancel, progress);
        });
    }
};

}  // namespace cyxwiz
