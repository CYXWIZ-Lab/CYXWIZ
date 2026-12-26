// The Speak window's jobs (SpeakSession, speak_session.h; TOFIX251 251.19):
// load and speak on a worker with the stages told, the sound equal to the
// model's own, cancel in every stage, closing in the middle of one, an error
// and then a good run, one job at a time, and turns with training and with the
// jobs that run the active model; then the WAV file Save WAV writes. Runs on
// the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"
#include "speak_checkpoint_test_util.h"

#include "../src/core/active_model_use.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/device_label.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/model_window_presentation.h"
#include "../src/core/speak_session.h"
#include "../src/core/training_activity.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace paired = cyxwiz::test::paired_graph;
using cyxwiz::SpeakModel;
using cyxwiz::SpeakOptions;
using cyxwiz::SpeakSession;
using cyxwiz::test::speak_checkpoint::Made;
using Job = SpeakSession::Job;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// Waits for the session's job to be over.
SpeakSession::Status Over(const SpeakSession& session) {
    const auto start = std::chrono::steady_clock::now();
    while (session.Now().job != Job::None) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(120)) {
            Check(false, "the job ended within 2 minutes");
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return session.Now();
}

// A window's session with a model a test can watch.
class Plain : public cyxwiz::ModelWindowSession {
public:
    explicit Plain(std::weak_ptr<void>& model)
        : ModelWindowSession(
              {"Test", "a model"},
              [&model](const fs::path&, const cyxwiz::ModelCancel&, const cyxwiz::ModelProgress&) {
                  Loaded loaded{std::make_shared<int>(1), std::make_shared<const int>(2)};
                  model = loaded.model;
                  return loaded;
              },
              {}) {}
    State Now() const { return Read().state; }
};

// Holds the worker at one stage until it is let go.
class Gate {
public:
    void Arm(const std::string& stage) {
        std::lock_guard<std::mutex> lock(mutex_);
        stage_ = stage;
        reached_ = open_ = false;
    }
    void Watch(const std::string& stage) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (stage_.empty() || !Has(stage, stage_)) return;
        stage_.clear();
        reached_ = true;
        changed_.notify_all();
        changed_.wait(lock, [this] { return open_; });
    }
    bool Reached() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(60), [this] { return reached_; });
    }
    void Open() {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::string stage_;
    bool reached_ = false, open_ = false;
};

SpeakOptions Quick() {
    SpeakOptions options;
    options.griffin_lim_steps = 6;
    return options;
}

bool DeviceFree() {
    std::string why;
    return cyxwiz::ActiveModelUse::TryClaim("a check", false, false, &why) != nullptr;
}

void TestLoadAndSpeak(const fs::path& checkpoint) {
    std::puts("load, then speak");
    const auto by_model = SpeakModel::Load(checkpoint)->Speak("a cat", "", Quick());
    std::mutex mutex;
    std::vector<std::string> told;
    bool elsewhere = true;
    const auto here = std::this_thread::get_id();
    SpeakSession session([&](const std::string& stage, int, int) {
        std::lock_guard<std::mutex> lock(mutex);
        elsewhere = elsewhere && std::this_thread::get_id() != here;
        if (told.empty() || told.back() != stage) told.push_back(stage);
    });
    Check(session.Now().job == Job::None && !session.Now().facts, "nothing at first");
    Check(Has(session.Speak("a cat", "", Quick()), "Load a speech model first"), "speaking needs a model");
    Check(session.Load(checkpoint).empty() && session.Now().job == Job::Loading, "a load starts");
    auto now = Over(session);
    Check(now.loaded && now.facts && now.facts->characters.size() == 5 && now.path == checkpoint &&
              now.load_error.empty(),
          "the model's facts are there");
    const auto device = cyxwiz::test::TrainingTestDevice();
    Check(now.device.rfind(cyxwiz::DeviceTypeLabel(device.type), 0) == 0, "on the test's device: " + now.device);
    Check(session.Speak("a cat", "", Quick()).empty() && session.Now().job == Job::Running, "a sound is asked for");
    now = Over(session);
    Check(now.result && now.run_error.empty(), "and it comes " + now.run_error);
    if (!now.result) return;
    const auto& spoken = *now.result;
    Check(!spoken.audio.samples.empty() && spoken.audio.samples == by_model.samples && spoken.audio.mel == by_model.mel,
          "it is the model's own, sample for sample");
    const auto [low, high] = std::minmax_element(spoken.audio.samples.begin(), spoken.audio.samples.end());
    Check(!spoken.peaks.low.empty() && spoken.peaks.peak == std::max(-*low, *high) &&
              spoken.mel.width == spoken.audio.frames && spoken.mel.height == spoken.audio.bins,
          "with its pictures");
    const std::vector<std::string> expected = {"Reading the checkpoint", "Compiling its graph",
                                               "Building the model and loading the weights", "Ready", "Making the Mel",
                                               "Turning the Mel into sound"};
    Check(told == expected && elsewhere, "each stage was told, on a worker");
    Check(DeviceFree(), "and the device's turn is given back");
}

void TestCancel(const fs::path& checkpoint) {
    std::puts("cancel in every stage");
    Gate gate;
    SpeakSession session([&](const std::string& stage, int, int) { gate.Watch(stage); });
    for (const char* stage : {"Reading", "Compiling", "Building", "Ready"}) {
        gate.Arm(stage);
        Check(session.Load(checkpoint).empty() && gate.Reached(), std::string("loading is at: ") + stage);
        session.Cancel();
        const bool stopping = session.Now().stopping && session.Now().job == Job::Loading;
        gate.Open();
        const auto now = Over(session);
        Check(stopping && !now.facts && now.load_error.empty() && !now.stopping,
              "cancelled there: no model, and no error to show");
    }
    Check(session.Load(checkpoint).empty() && Over(session).facts != nullptr, "then it loads");
    Check(session.Speak("a cat", "", Quick()).empty(), "and speaks");
    const auto first = Over(session).result;
    for (const char* stage : {"Making", "Turning"}) {
        gate.Arm(stage);
        Check(session.Speak("a tab", "", Quick()).empty() && gate.Reached(), std::string("speaking is at: ") + stage);
        session.Cancel();
        gate.Open();
        const auto now = Over(session);
        Check(first && now.result == first && now.run_error.empty() && now.facts,
              "cancelled there: the sound before stays, and no error");
    }
    Check(session.Speak("a cat", "", Quick()).empty() && Over(session).result != first &&
              session.Now().result->audio.samples == first->audio.samples,
          "then the same words sound the same");
    session.Cancel();
    Check(!session.Now().stopping && session.Speak("a cat", "", Quick()).empty(),
          "Cancel with nothing running does nothing");
    Over(session);
}

void TestOneAtATime(const fs::path& checkpoint) {
    std::puts("one job at a time, and turns with the others");
    Gate gate;
    SpeakSession session([&](const std::string& stage, int, int) { gate.Watch(stage); });
    session.Load(checkpoint);
    Over(session);
    gate.Arm("Turning");
    Check(session.Speak("a cat", "", Quick()).empty() && gate.Reached(), "a sound is being made");
    Check(Has(session.Speak("a tab", "", Quick()), "still working") && Has(session.Load(checkpoint), "still working"),
          "a second Speak and a Load are refused");
    std::string why;
    Check(!cyxwiz::ActiveModelUse::TryClaim("Explain", false, false, &why) && Has(why, "Speak is running"),
          "and so is another job: " + why);
    gate.Open();
    Check(Over(session).result && session.Now().result->audio.text == "a cat", "the first one ends as asked");

    for (const auto kind : {cyxwiz::TrainingActivity::Kind::Supervised, cyxwiz::TrainingActivity::Kind::RL}) {
        const cyxwiz::TrainingActivity training(kind);
        const std::string refused = session.Speak("a cat", "", Quick());
        Check(training && Has(refused, "Training is using the device") && session.Now().job == Job::None &&
                  session.Load(checkpoint) == refused,
              "refused while training holds the device: " + refused);
    }
    {
        const auto explain = cyxwiz::ActiveModelUse::TryClaim("Explain", false, false, &why);
        Check(explain && Has(session.Speak("a cat", "", Quick()), "Explain is running"), "refused while Explain runs");
    }
    Check(session.Now().facts && session.Now().result, "a refusal changes nothing");
    Check(session.Speak("a cat", "", Quick()).empty(), "and after them it speaks");
    Check(Over(session).run_error.empty(), "without an error");
}

void TestErrors(const fs::path& checkpoint, const fs::path& root) {
    std::puts("an error, then a good run");
    SpeakSession session;
    Check(session.Load(root / "nothing here").empty(), "a folder that is not there is asked for");
    auto now = Over(session);
    Check(!now.facts && !now.load_error.empty(), "the reason is kept: " + now.load_error);
    session.Load(checkpoint);
    now = Over(session);
    Check(now.facts && now.load_error.empty(), "a good load clears it");
    Check(session.Speak("a cat", "ann", Quick()).empty(), "a speaker the model does not read is asked for");
    now = Over(session);
    Check(Has(now.run_error, "reads no speaker") && !now.result && now.facts,
          "the reason is kept: " + now.run_error);
    Check(session.Speak("a cat", "", Quick()).empty(), "the next one starts");
    now = Over(session);
    Check(now.result && now.run_error.empty(), "and comes, without the old reason");
    session.Load(root / "nothing here");
    now = Over(session);
    Check(!now.facts && !now.result && !now.load_error.empty(), "a load that fails leaves no model and no old sound");
}

void TestClosing(const fs::path& checkpoint) {
    std::puts("closing");
    Gate gate;
    {
        SpeakSession session([&](const std::string& stage, int, int) { gate.Watch(stage); });
        session.Load(checkpoint);
        Over(session);
        session.Close();
        Check(!Over(session).facts && !session.Now().loaded, "Close lets the model go");
        gate.Arm("Building");
        session.Load(checkpoint);
        Check(gate.Reached(), "a load is running");
        const auto start = std::chrono::steady_clock::now();
        session.Close();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        Check(ms < 50.0, "Close does not wait for it");
        gate.Open();
        Check(!Over(session).facts, "and no model is left");
        session.Load(checkpoint);
        Check(Over(session).facts != nullptr, "opened again, it loads again");
        gate.Arm("Turning");
        session.Speak("a cat", "", Quick());
        Check(gate.Reached(), "a sound is being made");
        session.Close();
        gate.Open();
        const auto now = Over(session);
        Check(!now.facts && !now.result, "Close then lets the model go too");
    }
    bool over = false;
    std::thread opener;
    {
        SpeakSession session([&](const std::string& stage, int, int) { gate.Watch(stage); });
        session.Load(checkpoint);
        Over(session);
        gate.Arm("Turning");
        session.Speak("a cat", "", Quick());
        Check(gate.Reached(), "the Engine closes in the middle of a sound");
        opener = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            over = true;
            gate.Open();
        });
    }
    Check(over && DeviceFree(), "the session waited for its job, and the device's turn is given back");
    opener.join();

    // Every worker busy: the load waits in the queue, and closing does not.
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    tasks.Shutdown();
    tasks.Initialize(1);
    std::weak_ptr<void> model;
    Plain plain(model);
    plain.Load("one");
    while (plain.Now().job != Job::None) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Check(plain.Now().loaded && !model.expired(), "a model is there");
    Gate busy;
    const auto keep_busy = [&] {
        busy.Arm("busy");
        tasks.RunAsync("a long task", [&](cyxwiz::LambdaTask&) { busy.Watch("busy"); });
        busy.Reached();
    };
    keep_busy();
    Check(plain.Load("two").empty() && !model.expired(), "another model waits in the queue");
    plain.Cancel();
    busy.Open();
    while (plain.Now().job != Job::None) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Check(!plain.Now().loaded && model.expired(), "stopped there, it leaves no model, shown or held");
    keep_busy();
    const auto start = std::chrono::steady_clock::now();
    {
        SpeakSession session;
        Check(session.Load(checkpoint).empty(), "a load waits in the queue");
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    Check(ms < 1000.0, "closing does not wait for the queue");
    busy.Open();
    tasks.Shutdown();
    Check(DeviceFree(), "and the turn it held is given back");
}

void TestSave(const fs::path& checkpoint, const fs::path& root) {
    std::puts("Save WAV");
    SpeakSession session;
    session.Load(checkpoint);
    Over(session);
    session.Speak("a cat", "", Quick());
    const auto spoken = Over(session).result;
    Check(spoken != nullptr, "a sound");
    if (!spoken) return;
    const auto& samples = spoken->audio.samples;
    const fs::path file = root / "speech.wav";
    using cyxwiz::AudioProcessing;
    const auto written = AudioProcessing::WriteAudioFile(file, samples, spoken->audio.sample_rate);
    const auto read = AudioProcessing::ReadAudio(file);
    double off = 0.0;
    for (size_t i = 0; i < std::min(samples.size(), read.samples.size()); ++i)
        off = std::max(off, std::abs(static_cast<double>(std::clamp(samples[i], -1.0f, 1.0f)) - read.samples[i]));
    Check(written.valid && read.valid && read.samples.size() == samples.size() &&
              read.sample_rate == spoken->audio.sample_rate && off <= 1.0 / 32768.0,
          "read back, it is the sound within one 16-bit step");
    Check(cyxwiz::model_window::SavedText(written, file).rfind("Saved speech.wav", 0) == 0, "and it says so");
    AudioProcessing::WriteAudioFile(file, samples, spoken->audio.sample_rate, cyxwiz::WavFormat::Float32);
    Check(AudioProcessing::ReadAudio(file).samples == samples, "as 32-bit float, it is the sound exactly");
    const auto nothing = AudioProcessing::WriteAudioFile(root / "empty.wav", {}, 8000);
    Check(!nothing.valid && !fs::exists(root / "empty.wav") &&
              Has(cyxwiz::model_window::SavedText(nothing, root / "empty.wav"), "empty.wav was not saved: "),
          "no sound: no file, and it says why");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speak_session")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root =
        fs::temp_directory_path() / ("cyxwiz_speak_session_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const fs::path checkpoint = Made(paired::SpeechFramesGraph(8, 12).g).Save(root);
        TestLoadAndSpeak(checkpoint);
        TestCancel(checkpoint);
        TestOneAtATime(checkpoint);
        TestErrors(checkpoint, root);
        TestSave(checkpoint, root);
        TestClosing(checkpoint);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
