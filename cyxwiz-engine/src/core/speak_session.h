#pragma once

// The Speak window's work: loads a trained speech model and speaks with it on
// a worker (Tasks shows it), one job at a time. No ImGui. Call it from one
// thread (the UI's); no call waits for the job but the destructor, which
// stops it and waits.
//
// It takes turns with Train, Test and the jobs that run the active model as
// those do (training_activity.h, active_model_use.h): a job is refused, with
// the reason, while one of them runs.

#include "sound_presentation.h"
#include "speak_model.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace cyxwiz {

class ActiveModelUse;
class LambdaTask;

class SpeakSession {
public:
    // Closing: the model is being let go.
    enum class Job { None, Loading, Speaking, Closing };

    // A sound with its pictures, made on the worker too.
    struct Spoken {
        SpokenAudio audio;
        std::string speaker;
        WaveformPeaks peaks;
        MelPicture mel;
    };

    struct Status {
        Job job = Job::None;
        bool stopping = false;  // cancelled, not yet over
        std::string stage;      // SpeakProgress's words
        int step = 0, steps = 1;

        std::filesystem::path path;                  // what Load was asked for last
        std::shared_ptr<const SpeakModel::Facts> facts;  // null: no model is loaded
        std::string device;                          // "OpenCL · GeForce GTX 1050 Ti", the model's
        std::string load_error;                      // why the last Load gave no model

        std::shared_ptr<const Spoken> result;        // the last sound of this model
        std::string speak_error;                     // why the last Speak gave no sound
    };

    // `watch` (tests): called on the worker with each stage told.
    explicit SpeakSession(SpeakProgress watch = {});
    ~SpeakSession();
    SpeakSession(const SpeakSession&) = delete;
    SpeakSession& operator=(const SpeakSession&) = delete;

    // Reads a checkpoint or run folder in place of the model there is, which
    // is let go first. "" when it started, else why not.
    std::string Load(const std::filesystem::path& checkpoint);
    // Speaks with the loaded model. "" when it started, else why not. The last
    // result stays until this one is there.
    std::string Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options);
    // Asks the job to stop; Status says `stopping` until it has.
    void Cancel();
    // Cancels, then lets the model go on a worker: its memory is the device's.
    void Close();

    Status Now() const;
    // Why Load and Speak would be refused for another job's sake; "" when free.
    static std::string DeviceBusy();

private:
    struct Shared;
    // What the task holds until it is over, run or not: its end is the job's.
    std::shared_ptr<void> Ending(std::shared_ptr<ActiveModelUse> use = nullptr) const;
    std::string Start(Job job, const char* task, const std::function<void(Status&)>& before,
                      std::function<void(Shared&, LambdaTask&)> work);
    std::shared_ptr<Shared> shared_;
};

}  // namespace cyxwiz
