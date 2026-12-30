#include "rl_training_run.h"

#include "engine_terms.h"
#include "evaluation_report.h"

#include "../../plugin/registries/plugin_environment_registry.h"
#include "../path_text.h"
#include "../rl_placement_plan.h"
#include "../rl_playback_presentation.h"
#include "../run_execution_device.h"
#include "../runtime_log_run_context.h"
#include "../training_trace_collector.h"
#include "../training_activity.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/device.h>
#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <utility>

namespace cyxwiz::rl {

namespace {
// The trainers' mean return is over the last 100 episodes: a mean over fewer is not a run's best
constexpr int kBestEpisodes = 100;
constexpr const char* kTrainsNow = "This run is training now, in this CyxWiz or another one: stop it there first.";

int64_t Ticks() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
double SecondsOf(int64_t ticks) {
    return std::chrono::duration<double>(std::chrono::steady_clock::duration(ticks)).count();
}

// The device this thread computes on: where a run's networks live
std::pair<DeviceType, int> ThisDevice() {
    if (const auto* active = cyxwiz::Device::GetCurrentDevice()) return {active->GetType(), active->GetDeviceId()};
    return {DeviceType::CPU, 0};
}

// One policy's episodes of the comparison at a run's end: the mean return,
// the lowest and highest, and the quartiles (between two episodes, in proportion)
RLTrainingRun::Played PlayedOf(const EvaluatedCondition& part) {
    RLTrainingRun::Played out;
    std::vector<double> returns;
    returns.reserve(part.episodes.size());
    for (const auto& episode : part.episodes) returns.push_back(episode.total_return);
    if (returns.empty()) return out;
    std::sort(returns.begin(), returns.end());
    const auto at = [&returns](double share) {
        const double where = share * static_cast<double>(returns.size() - 1);
        const size_t low = static_cast<size_t>(where);
        const size_t high = std::min(low + 1, returns.size() - 1);
        return returns[low] + (where - static_cast<double>(low)) * (returns[high] - returns[low]);
    };
    out.mean = part.MeanReturn();
    out.lowest = returns.front();
    out.quarter = at(0.25);
    out.median = at(0.5);
    out.three_quarters = at(0.75);
    out.highest = returns.back();
    return out;
}
}  // namespace

RLTrainingRun::~RLTrainingRun() {
    Stop();
    if (worker_.joinable()) worker_.join();
}

bool RLTrainingRun::Start(std::shared_ptr<const RLTrainingConfiguration> config, std::string graph_json,
                          std::string& error) {
    return Start(std::move(config), std::move(graph_json), Storage{}, error);
}

bool RLTrainingRun::Start(std::shared_ptr<const RLTrainingConfiguration> config, std::string graph_json,
                          const Storage& storage, std::string& error) {
    if (Active()) {
        error = "An RL run is already training: stop it first.";
        return false;
    }
    if (!config) {
        error = "The graph is not a compiled RL graph.";
        return false;
    }
    if (worker_.joinable()) worker_.join();
    // What can be told without opening the checkpoint's files is told here,
    // before anything starts; the worker opens them
    if (!storage.resume.empty()) {
        const auto candidates = ResumeCandidates(storage.resume);
        if (candidates.empty()) {
            error = PathText(storage.resume) + " holds no checkpoint of a training run.";
            return false;
        }
        if (candidates.front().training) {
            error = kTrainsNow;
            return false;
        }
        if (error = ResumeProblem(candidates.front(), *config); !error.empty()) return false;
    }
    TrainingActivity activity(TrainingActivity::Kind::RL);
    if (!activity) {
        error = "Another training run or memory estimate is active. Wait for it to finish.";
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        updates_.clear();
        reports_.clear();
        message_.clear();
        trained_.reset();
        last_trained_.reset();
        best_trained_.reset();
        device_ = {};
        preview_.reset();
        preview_next_.reset();
        preview_holds_update_ = 0;
        preview_holds_steps_ = 0;
        saved_ = {};
        // Whether it writes checkpoints is known now, before its folder is made: the screens say so while
        // the run starts or waits for the GPU
        saved_.on = config->keeping.keep > 0 && (!storage.resume.empty() || !storage.checkpoints.empty());
        keep_error_.clear();
        best_.reset();
        compared_ = {};
        resumed_ = {};
        compare_stop_ = std::stop_source();
        seconds_before_ = 0.0;
        part_started_ = part_ended_ = paused_since_ = paused_total_ = 0;
    }
    storage_ = storage;
    ended_at_.clear();
    save_now_ = false;
    comparing_ = false;
    // The trained policy keeps which code its task's Python terms ran
    if (const auto terms = config->environment_settings.find(kEngineTermsSetting);
        terms != config->environment_settings.end()) {
        auto stamped = std::make_shared<RLTrainingConfiguration>(*config);
        stamped->environment_settings[kEngineTermsSetting] = StampEngineTerms(terms->second);
        config = std::move(stamped);
    }
    config_ = std::move(config);
    graph_json_ = std::move(graph_json);
    stop_requested_ = false;
    paused_ = false;
    learning_ = false;
    state_ = State::Running;
    try {
        worker_ = std::thread([this, activity = std::move(activity)]() mutable {
            State result;
            {
                // Polling clients can start the next run as soon as this one
                // ends. Release the device and process claim before publishing.
                const TrainingActivity claim(std::move(activity));
                result = Run();
            }
            state_ = result;
        });
    } catch (const std::exception& e) {
        state_ = State::Failed;
        error = e.what();
        return false;
    }
    return true;
}

void RLTrainingRun::Stop() {
    stop_requested_ = true;
    std::lock_guard<std::mutex> lock(mutex_);
    if (trainer_) trainer_->Stop();
    if (off_policy_) off_policy_->Stop();
    compare_stop_.request_stop();  // the comparison at the run's end: the last policy is kept
}

void RLTrainingRun::StopAndWait() {
    Stop();
    if (worker_.joinable()) worker_.join();
}

void RLTrainingRun::Pause() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!paused_) paused_since_ = Ticks();
    paused_ = true;
    if (trainer_) trainer_->Pause();
    if (off_policy_) off_policy_->Pause();
}

void RLTrainingRun::Resume() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (paused_ && part_started_ != 0 && part_ended_ == 0) paused_total_ += Ticks() - paused_since_;
    paused_ = false;
    if (trainer_) trainer_->Resume();
    if (off_policy_) off_policy_->Resume();
}

std::string RLTrainingRun::Message() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return message_;
}

std::string RLTrainingRun::Waiting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return waiting_;
}

ExecutionDeviceContext RLTrainingRun::Device() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return device_;
}

std::shared_ptr<TrainedPolicy> RLTrainingRun::Trained() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return trained_;
}

RLTrainingRun::Saved RLTrainingRun::SavedSoFar() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Saved out = saved_;
    if (writer_) {
        const RunCheckpointWriter::Result last = writer_->Last();
        if (!last.folder.empty()) {
            out.folder = last.folder;
            out.update = last.update;
            out.steps = last.steps;
            out.saved_utc = last.saved_utc;
        }
        out.error = keep_error_.empty() ? last.error : keep_error_;
        out.saving = !writer_->Free();
        out.asked = save_now_.load(std::memory_order_relaxed);
    }
    return out;
}

void RLTrainingRun::SaveNow() { save_now_ = true; }

RLTrainingRun::Best RLTrainingRun::BestSoFar() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Best out;
    if (best_) {
        out.update = best_->update;
        out.steps = best_->steps;
        out.mean_return = best_->mean_return;
    }
    return out;
}

RLTrainingRun::BestOrLast RLTrainingRun::Compared() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compared_;
}

void RLTrainingRun::SkipComparison() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (comparing_) compare_stop_.request_stop();
}

bool RLTrainingRun::KeepBest(bool best) {
    if (Active()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!best_trained_ || !last_trained_) return false;
    trained_ = best ? best_trained_ : last_trained_;
    compared_.keeps_best = best;
    NoteRunKept(saved_.run_folder, ended_at_, best ? "best" : "last");  // the worker has ended: nobody waits for the lock
    return true;
}

RLTrainingRun::TwoPolicies RLTrainingRun::Policies() const {
    TwoPolicies out;
    if (Active()) return out;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!best_trained_ || !last_trained_) return out;
    const auto of = [](const TrainedPolicy& policy) {
        Best at;
        at.update = policy.IsOffPolicy() ? (policy.reports.empty() ? 0 : policy.reports.back().report)
                                         : (policy.updates.empty() ? 0 : policy.updates.back().update);
        at.steps = policy.steps;
        at.mean_return = policy.mean_return;
        return at;
    };
    out.two = true;
    out.best = of(*best_trained_);
    out.last = of(*last_trained_);
    out.keeps_best = trained_ == best_trained_;
    return out;
}

std::filesystem::path RLTrainingRun::RunFolder() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return saved_.run_folder;
}

RLTrainingRun::ResumedFrom RLTrainingRun::Resumed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resumed_;
}

double RLTrainingRun::Seconds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (part_started_ == 0) return seconds_before_;
    const bool training = part_ended_ == 0;
    const int64_t until = training ? Ticks() : part_ended_;
    const int64_t paused = paused_total_ + (training && paused_ ? until - paused_since_ : 0);
    return seconds_before_ + SecondsOf(until - part_started_ - paused);
}

void RLTrainingRun::SetWatch(Watch watch, int every_updates) {
    watch_ = static_cast<int>(watch);
    watch_every_ = std::max(1, every_updates);
}

void RLTrainingRun::TakeNetworksNow() { take_now_ = true; }

std::shared_ptr<TrainedPolicy> RLTrainingRun::PreviewPolicy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return preview_;
}

void RLTrainingRun::PreviewHolds(int& update, long long& steps) const {
    std::lock_guard<std::mutex> lock(mutex_);
    update = preview_holds_update_;
    steps = preview_holds_steps_;
}

bool RLTrainingRun::RefreshPreview(TrainedPolicy& policy, int& update, long long& steps) {
    std::unique_ptr<PreviewNetworks> next;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!preview_next_ || preview_next_->update <= update) return false;
        next = std::move(preview_next_);
        preview_holds_update_ = next->update;
        preview_holds_steps_ = next->steps;
    }
    const std::lock_guard<std::mutex> in_use(policy.in_use);
    const PolicyDeviceScope on_its_device(policy);  // the copies live on the run's device
    policy.policy->SetParameters(next->parameters);
    policy.log_std = next->log_std;
    policy.normalizer = std::move(next->normalizer);
    policy.steps = next->steps;
    update = next->update;
    steps = next->steps;
    return true;
}

const char* RLTrainingRun::Learner() const {
    return config_ ? RLAlgorithmName(config_->algorithm) : "PPO";
}

bool RLTrainingRun::WatchBetweenUpdates(plugin::EnvironmentBatch& batch, int number, int& last_watch,
                                        bool& raw_shown) {
    const int watch = watch_.load();
    if (watch != last_watch) {  // the training copy in the plugin's view, or not
        std::string show_error;
        if (watch == static_cast<int>(Watch::RawCopy)) {
            raw_shown = batch.ShowCopy(0, show_error);
            if (raw_shown) batch.LabelShownCopy(rl_playback::TrainingCopyLabel(0));
        } else if (raw_shown) {
            batch.ShowCopy(-1, show_error);
            raw_shown = false;
        }
        if (!show_error.empty()) spdlog::warn("{}: {}", Learner(), show_error);
    }
    const bool preview = watch == static_cast<int>(Watch::Preview);
    const bool due = take_now_.exchange(false) || (preview && last_watch != watch) ||
                     (preview && number % std::max(1, watch_every_.load()) == 0);
    last_watch = watch;
    return preview && due;
}

void RLTrainingRun::EndRawWatch(plugin::EnvironmentBatch& batch, bool raw_shown) {
    if (!raw_shown) return;
    std::string show_error;
    batch.ShowCopy(-1, show_error);
}

void RLTrainingRun::CopyForPreview(std::unique_ptr<PreviewNetworks> next, const RLTrainingConfiguration& c,
                                   std::unique_ptr<IExecutableModel>& network) {
    std::shared_ptr<TrainedPolicy> made;
    if (!PreviewPolicy()) {
        if (!network) return;  // it did not build (Run logged why)
        // Its own policy network on this run's device (nothing else: it only plays)
        made = std::make_shared<TrainedPolicy>();
        made->config = c;
        made->policy = std::move(network);
        made->log_std = next->log_std;
        made->normalizer = std::make_unique<VecNormalize>(*next->normalizer);
        if (const auto* active = cyxwiz::Device::GetCurrentDevice()) {
            made->device_type = active->GetType();
            made->device_id = active->GetDeviceId();
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (made) preview_ = std::move(made);
    preview_next_ = std::move(next);
}

ComputePathRecord RLTrainingRun::ComputeRecord() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return record_;
}

void RLTrainingRun::FollowComputeRecord(const std::vector<ComputePathPart>& parts, bool ended) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_parts_ = parts;
    record_ = JoinComputePathRecord(plan_, parts, device_, ended);
}

std::vector<PpoUpdateMetrics> RLTrainingRun::TakeUpdates() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<PpoUpdateMetrics> out;
    out.swap(updates_);
    return out;
}

std::vector<OffPolicyUpdateMetrics> RLTrainingRun::TakeOffPolicyReports() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<OffPolicyUpdateMetrics> out;
    out.swap(reports_);
    return out;
}

namespace {

// How the run computes, in its trace at the start and on each change
void TraceComputePath(const char* learner, const std::string& path, std::string& traced) {
    if (path == traced) return;
    // Falling back from the fused kernels mid-run is worth a look (a warning)
    const bool fell_back = !traced.empty();
    TrainingTraceCollector::Instance().RecordRuntimeEvent(std::string(learner) + ".ComputePath", path,
                                                          fell_back ? "warning" : "ok");
    traced = path;
}
}  // namespace

bool RLTrainingRun::AnyActive() { return TrainingActivity::RLActive(); }

namespace {
// "ppo", "sac", "td3", "dqn": a run id's start
std::string LowerName(const char* name) {
    std::string out(name);
    for (auto& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

// The preview's own policy network: PPO's policy, SAC's or TD3's actor, DQN's Q network
std::unique_ptr<IExecutableModel> PreviewNetwork(const RLTrainingConfiguration& c, std::string& error) {
    switch (c.algorithm) {
        case RLAlgorithm::SAC:
            return BuildSacActorNetwork(c, error);
        case RLAlgorithm::TD3:
            return BuildTd3ActorNetwork(c, error);
        case RLAlgorithm::DQN:
            return BuildDqnQNetwork(c, error);
        case RLAlgorithm::PPO:
            break;
    }
    return BuildRLPolicyNetwork(c, error);
}
}  // namespace

// ---------------------------------------------------------------- what the run keeps of itself

bool RLTrainingRun::TakeRunFolder(const std::filesystem::path& folder, bool& busy, std::string& error) {
    busy = false;
    // Whoever lists the runs looks at the lock by holding it for an instant: a
    // busy one is asked again before it means that someone trains here
    for (int attempt = 0; attempt < 10; ++attempt) {
        int code = 0;
        const auto taken = run_lock_.Take(RunLockFile(folder), code);
        if (taken == core::ExclusiveFile::Taken::Held) return true;
        if (taken == core::ExclusiveFile::Taken::Failed) {
            error = "The run's folder " + PathText(folder) + " cannot be written (error " + std::to_string(code) + ").";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    busy = true;
    error = kTrainsNow;
    return false;
}

bool RLTrainingRun::PrepareKeeping(const std::string& run_id, std::string& error) {
    namespace fs = std::filesystem;
    const auto& c = *config_;
    run_ = {};
    resume_.reset();
    began_ = false;
    copy_failed_ = false;
    last_save_ = Ticks();
    const bool writes = c.keeping.keep > 0;
    fs::path folder;
    std::string id = run_id, note;
    if (!storage_.resume.empty()) {
        const auto candidates = ResumeCandidates(storage_.resume);
        if (candidates.empty()) {
            error = PathText(storage_.resume) + " holds no checkpoint of a training run.";
            return false;
        }
        folder = candidates.front().folder.parent_path();
        bool busy = false;
        if (!TakeRunFolder(folder, busy, error)) return false;
        // The newest checkpoint whose files are whole: every file's size and hash are checked
        auto opened = std::make_unique<OpenedRunCheckpoint>();
        bool whole = false;
        for (const auto& candidate : candidates) {
            std::string why;
            if ((whole = OpenRunCheckpoint(candidate.folder, *opened, why))) break;
            spdlog::warn("{}: the run does not go on from {}: {}", Learner(), PathText(candidate.folder), why);
            note += (note.empty() ? "" : " ") + PathText(candidate.folder.filename()) + " could not be used (" + why + ").";
            *opened = {};
        }
        if (!whole) {
            error = "No checkpoint of this run can be used. " + note;
            run_lock_.Release();
            return false;
        }
        if (error = ResumeProblem(opened->info, c); !error.empty()) {
            run_lock_.Release();
            return false;
        }
        id = opened->info.run_id;
        resume_ = std::move(opened);
    } else if (writes && !storage_.checkpoints.empty()) {
        // A folder of its own, named as the run
        std::error_code ec;
        for (int n = 1;; ++n) {
            id = n == 1 ? run_id : run_id + "-" + std::to_string(n);
            folder = storage_.checkpoints / id;
            if (n < 1000 && fs::exists(folder, ec)) continue;
            fs::create_directories(folder, ec);
            if (ec) {
                error = "The run's folder " + PathText(folder) + " cannot be made: " + ec.message();
                return false;
            }
            bool busy = false;
            if (TakeRunFolder(folder, busy, error)) break;
            if (!busy || n >= 1000) {
                fs::remove(folder, ec);
                return false;
            }
        }
        error.clear();
    } else {
        return true;  // nothing of this run is kept on disk
    }
    run_ = CheckpointedRun{folder, id, config_, graph_json_};
    std::unique_ptr<RunCheckpointWriter> writer;
    if (writes) {
        writer = std::make_unique<RunCheckpointWriter>(run_, c.keeping.keep);
        if (resume_) writer->StartFrom(resume_->index);
    }
    // The best policy so far stays the one to beat
    std::shared_ptr<const BestPolicy> best =
        resume_ && (resume_->info.best_update > 0 || resume_->best_update_lost > 0) ? LoadBest(note) : nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    saved_.on = writer != nullptr;
    saved_.run_folder = folder;
    writer_ = std::move(writer);
    if (resume_) {
        const RunCheckpointInfo& info = resume_->info;
        saved_.folder = info.folder;
        saved_.update = info.update;
        saved_.steps = info.steps;
        saved_.saved_utc = info.saved_utc;
        best_ = std::move(best);
        resumed_.resumed = true;
        resumed_.update = info.update;
        resumed_.steps = info.steps;
        resumed_.note = note;
        seconds_before_ = info.seconds;
    }
    return true;
}

std::unique_ptr<TrainedPolicy> RLTrainingRun::LoadResumed(std::string& error) {
    const auto [type, id] = ThisDevice();
    auto loaded = LoadTrainedPolicyOn(resume_->policy_file, type, id, error);
    if (!loaded) error = "The checkpoint's policy cannot be loaded: " + error;
    return loaded;
}

std::shared_ptr<const BestPolicy> RLTrainingRun::LoadBest(std::string& note) {
    const RunCheckpointInfo& info = resume_->info;
    std::string why = "the checkpoint no longer holds it";
    if (!resume_->best_policy_file.empty()) {
        const auto [type, id] = ThisDevice();
        const auto policy = LoadTrainedPolicyOn(resume_->best_policy_file, type, id, why);
        auto best = std::make_shared<BestPolicy>();
        if (policy && SnapshotTrainedPolicy(*policy, best->snapshot, why)) {
            best->snapshot = WithoutOptimizers(std::move(best->snapshot));
            best->update = info.best_update;
            best->steps = policy->steps;
            best->mean_return = info.best_mean_return;
            return best;
        }
    }
    spdlog::warn("{}: the best policy so far (update {}) is not kept: {}", Learner(),
                 info.best_update > 0 ? info.best_update : resume_->best_update_lost, why);
    note += (note.empty() ? "" : " ") + std::string("The best policy so far could not be read (") + why +
            "): the next one starts from this run's part.";
    return nullptr;
}

void RLTrainingRun::BeginTraining() {
    std::lock_guard<std::mutex> lock(mutex_);
    part_started_ = Ticks();
    part_ended_ = 0;
    paused_total_ = 0;
    paused_since_ = part_started_;  // a run paused before it began is paused from here
}

bool RLTrainingRun::BeginWriting(std::string& error) {
    if (resume_ && writer_) {
        // The run writes these steps again: what its folder holds of later
        // ones is set aside, and the run is no longer one that ended
        if (!SetAsideLaterRunCheckpoints(resume_->info.folder, error)) return false;
        ClearRunEnded(run_.folder);
    }
    began_ = true;
    return true;
}

void RLTrainingRun::EndTraining() {
    std::lock_guard<std::mutex> lock(mutex_);
    part_ended_ = Ticks();
    if (paused_) paused_total_ += part_ended_ - paused_since_;
}

void RLTrainingRun::NotKept(int64_t steps, const std::string& why) {
    spdlog::warn("{}: step {} is not saved: {}", Learner(), steps, why);
    last_save_ = Ticks();
    save_now_ = false;
    std::lock_guard<std::mutex> lock(mutex_);
    keep_error_ = why.empty() ? std::string("the policy could not be copied") : why;
}

void RLTrainingRun::KeepAfterReport(const KeepNow& now) {
    const char* why = nullptr;
    // What goes wrong while the run keeps itself (a copy that does not fit in memory, a record that cannot
    // be written down) never ends a training that is sound: it is said, and the run goes on
    try {
        const bool better =
            now.counts && std::isfinite(now.mean_return) && (!best_ || now.mean_return > best_->mean_return);
        RunCheckpointWriter* writer = now.progress ? writer_.get() : nullptr;
        if (writer) {
            const double every = config_->keeping.save_every_seconds;
            if (save_now_.load(std::memory_order_relaxed)) why = "asked";
            else if (every > 0.0 && SecondsOf(Ticks() - last_save_) >= every) why = "timed";
            // One at a time: a checkpoint due while the one before is still
            // being written waits for a later report, and so does one asked for
            if (why && !writer->Free()) why = nullptr;
        }
        if (!better && !why) return;
        // One copy of the policy for both; the best one keeps no optimizers
        PolicyParts parts;
        PolicySnapshot snapshot;
        std::string error;
        if (!now.parts(parts, error, why != nullptr) || !SnapshotPolicy(parts, snapshot, error)) {
            if (why) NotKept(now.steps, error);
            else if (!copy_failed_) spdlog::warn("{}: the policy is not kept at step {}: {}", Learner(), now.steps, error);
            copy_failed_ = true;
            return;
        }
        if (better) {
            auto best = std::make_shared<BestPolicy>();
            best->snapshot = why ? WithoutOptimizers(snapshot) : std::move(snapshot);
            best->update = now.number;
            best->steps = now.steps;
            best->mean_return = now.mean_return;
            std::lock_guard<std::mutex> lock(mutex_);
            best_ = std::move(best);
        }
        if (why) HandOver(now, why, &snapshot);
    } catch (const std::exception& e) {
        if (why) NotKept(now.steps, e.what());
        else spdlog::warn("{}: the best policy is not kept at step {}: {}", Learner(), now.steps, e.what());
    }
}

void RLTrainingRun::KeepAtEnd(const KeepNow& now) {
    RunCheckpointWriter* writer = now.progress ? writer_.get() : nullptr;
    if (!writer) return;
    // As above: a last checkpoint that cannot be written is said, and the run still ends with its policy
    try {
        const char* why = stop_requested_ ? "stop" : "end";
        writer->Wait();  // what the last one holds of the replay buffer is known once it is written
        if (!HandOver(now, why, nullptr)) return;
        writer->Wait();
        // The checkpoint before had gone (removed by hand, or its disk): that write failed, and the writer
        // now asks for the whole buffer. No later report brings it: once more
        if (!writer->Last().error.empty() && HandOver(now, why, nullptr)) writer->Wait();
    } catch (const std::exception& e) {
        NotKept(now.steps, e.what());
    }
}

bool RLTrainingRun::HandOver(const KeepNow& now, const char* why, PolicySnapshot* snapshot) {
    RunCheckpointWriter& writer = *writer_;
    auto contents = std::make_unique<RunCheckpointContents>();
    if (snapshot) {
        contents->policy = std::move(*snapshot);
    } else {
        PolicyParts parts;
        std::string error;
        if (!now.parts(parts, error, true) || !SnapshotPolicy(parts, contents->policy, error)) {
            NotKept(now.steps, error);
            return false;
        }
    }
    if (now.updates) contents->updates = *now.updates;
    if (now.reports) contents->reports = *now.reports;
    contents->compute_path_json = ComputePathRecordJson(ComputeRecord()).dump();
    contents->mean_return = now.mean_return;
    contents->progress = *now.progress;
    if (now.buffer) {
        const ReplayBuffer& buffer = *now.buffer;
        contents->replay_capacity = buffer.Capacity();
        contents->replay_width = buffer.Width();
        // The transitions the checkpoint before does not hold, of those the buffer still does
        contents->replay_first = std::max(writer.ReplaySavedUntil(), buffer.Added() - buffer.Size());
        if (const int64_t count = buffer.Added() - contents->replay_first; count > 0)
            contents->replay_rows = buffer.Read(contents->replay_first, count);
    }
    contents->best = best_;
    contents->seconds = Seconds();
    contents->why = why;
    if (std::strcmp(why, "asked") == 0) save_now_ = false;
    writer.Write(std::move(contents));
    last_save_ = Ticks();
    std::lock_guard<std::mutex> lock(mutex_);
    keep_error_.clear();
    return true;
}

void RLTrainingRun::EndKeeping(const char* state, const std::string& message) {
    namespace fs = std::filesystem;
    try {
        if (writer_) writer_->Wait();
        std::unique_ptr<RunCheckpointWriter> writer;
        int written = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (writer_) {
                const RunCheckpointWriter::Result last = writer_->Last();
                written = last.written;
                if (!last.folder.empty()) {
                    saved_.folder = last.folder;
                    saved_.update = last.update;
                    saved_.steps = last.steps;
                    saved_.saved_utc = last.saved_utc;
                }
                saved_.error = keep_error_.empty() ? last.error : keep_error_;
                writer = std::move(writer_);
            }
        }
        const bool wrote = writer != nullptr;
        writer.reset();  // its thread ends
        if (!run_.folder.empty()) {
            // The folder holds a checkpoint of this run: it says how the run
            // ended, when this part of it trained and could write
            const bool holds = resume_ != nullptr || written > 0;
            if (wrote && began_ && holds) ended_at_ = MarkRunEnded(run_.folder, state, message);
            run_lock_.Release();
            if (!holds) {  // a new run that wrote nothing leaves nothing
                std::error_code ec;
                fs::remove(RunLockFile(run_.folder), ec);
                fs::remove(run_.folder, ec);
                // Nothing of it is on disk. What stays is that it was to write, and why it did not
                std::lock_guard<std::mutex> lock(mutex_);
                Saved nothing;
                nothing.on = saved_.on;
                nothing.error = saved_.error;
                saved_ = std::move(nothing);
            }
        }
    } catch (const std::exception& e) {
        spdlog::warn("{}: the run's folder was not closed: {}", Learner(), e.what());
    }
    run_lock_.Release();
    resume_.reset();
    run_ = {};
}

void RLTrainingRun::CloseComputeRecord() {
    // The run's record: what was expected, what was planned and what ran.
    // One outcome line: information when the run kept to its expected
    // path, a warning when it did not. A run that never reported an
    // update keeps its plan-only record (nothing ran to judge).
    const char* learner = Learner();
    std::vector<ComputePathPart> parts;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        parts = last_parts_;
    }
    // A learner leaves its Adam part out until an optimizer step was
    // asked. A run that reported and ended before its first step (SAC,
    // TD3 and DQN stopped before learning starts) made none: neither
    // path ran, which is not "ran on ArrayFire".
    const std::string adam_family = GpuOperationFamilyName(GpuOperationFamily::JointAdam);
    if (!parts.empty() && std::none_of(parts.begin(), parts.end(), [&adam_family](const ComputePathPart& p) {
            return p.family == adam_family;
        })) {
        ComputePathPart adam;
        adam.what = "Adam";
        adam.family = adam_family;
        adam.idle = true;
        adam.detail = "no optimizer step was made";
        parts.push_back(std::move(adam));
    }
    if (!parts.empty()) FollowComputeRecord(parts, true);
    const ComputePathRecord record = ComputeRecord();
    const std::string line = ComputePathRecordLine(record);
    const bool off_path = record.OffExpectedPath();
    if (off_path) spdlog::warn("{}: {}", learner, line);
    else spdlog::info("{}: {}", learner, line);
    // The ids and reason codes behind the plain line
    if (record.Deviations() > 0) spdlog::info("{}: compute path record: {}", learner, ComputePathRecordDeviationCodes(record));
    TrainingTraceCollector::Instance().RecordComputePathRecord(std::string(learner) + ".ComputePathRecord", line,
                                                               off_path);
}

std::shared_ptr<TrainedPolicy> RLTrainingRun::BestToPlay(const TrainedPolicy& last) {
    const std::shared_ptr<const BestPolicy> kept = best_;
    const int last_number = last.IsOffPolicy() ? (last.reports.empty() ? 0 : last.reports.back().report)
                                               : (last.updates.empty() ? 0 : last.updates.back().update);
    if (!kept || kept->update >= last_number) return nullptr;  // the last policy is the best one
    std::string error;
    std::shared_ptr<TrainedPolicy> best =
        PolicyFromSnapshot(*config_, graph_json_, kept->snapshot, last.device_type, last.device_id, error);
    if (!best) {
        spdlog::warn("{}: the best policy (update {}) cannot be played: {}", Learner(), kept->update, error);
        return nullptr;
    }
    // The run as it was then: the reports up to its own
    for (const auto& update : last.updates)
        if (update.update <= kept->update) best->updates.push_back(update);
    for (const auto& report : last.reports)
        if (report.report <= kept->update) best->reports.push_back(report);
    best->steps = kept->steps;
    best->mean_return = kept->mean_return;
    best->compute_path_json = last.compute_path_json;
    best->training_world = last.training_world;
    return best;
}

bool RLTrainingRun::CompareBestAndLast(const std::shared_ptr<TrainedPolicy>& best,
                                       const std::shared_ptr<TrainedPolicy>& last) {
    using State = BestOrLast::State;
    const auto& c = *config_;
    const char* learner = Learner();
    const int starts = std::clamp(c.keeping.compare_starts, 1, kMaxEvaluationEpisodes);
    EvaluationSpec spec;
    spec.environment_key = c.environment_key;
    spec.environment_settings = c.environment_settings;
    if (best) spec.players.push_back({"Best", EvaluationPlayer::Kind::Policy, best});
    spec.players.push_back({"Last", EvaluationPlayer::Kind::Policy, last});
    // The task as trained, on starts of its own: the same for both, and not the ones the run began with
    EvaluationCondition as_trained;
    as_trained.name = "As trained";
    SplitMix64 random(RLSeed(c) ^ 0xBE57A9D1A57ull);
    as_trained.seed = random.Next();
    if (as_trained.seed == RLSeed(c)) as_trained.seed = random.Next();
    as_trained.use = EvaluationUse::SeenInTraining;
    spec.conditions = {as_trained};
    spec.episodes = starts;

    BestOrLast result;
    result.total = static_cast<int>(spec.players.size()) * starts;
    if (best) {
        result.best.update = best->IsOffPolicy() ? best->reports.back().report : best->updates.back().update;
        result.best.steps = best->steps;
    }
    result.last.update = last->IsOffPolicy() ? last->reports.back().report : last->updates.back().update;
    result.last.steps = last->steps;
    std::stop_token stop;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        compared_ = result;
        compared_.state = State::Playing;
        stop = compare_stop_.get_token();
    }
    comparing_ = true;
    spdlog::info("{}: evaluating {} policies on {} fixed starts", learner, spec.players.size(), starts);
    const EvaluationOutcome outcome =
        RunPolicyEvaluation(spec, stop, {}, [this, starts](size_t player, size_t, int episodes) {
            std::lock_guard<std::mutex> lock(mutex_);
            compared_.played = static_cast<int>(player) * starts + episodes;
        });
    comparing_ = false;
    // Keep each report with the exact network that produced it, even if the
    // user later switches between best and last. Never publish a partial run.
    if (outcome.state == EvaluationOutcome::State::Finished && outcome.results.size() == spec.players.size()) {
        EvaluationRecord reference;
        reference.spec = spec;
        plugin::PluginEnvironmentRegistry::Evaluation suggested;
        std::string reason;
        if (plugin::PluginEnvironmentRegistry::Instance().DescribeEvaluation(
                spec.environment_key, spec.environment_settings, suggested, reason) && suggested.described)
            reference.goals = suggested.evaluation.goals;
        for (size_t i = 0; i < spec.players.size(); ++i) {
            const auto& results = outcome.results[i];
            if (results.size() != 1 || results.front().episodes.size() != static_cast<size_t>(starts)) continue;
            reference.spec.players = {spec.players[i]};
            reference.results = {results};
            (i == 0 && best ? best : last)->reference_json = EvaluationJson(reference);
        }
    }
    if (!best) {
        if (outcome.state == EvaluationOutcome::State::Failed)
            spdlog::warn("{}: fixed starts unavailable: {}", learner, outcome.message);
        std::lock_guard<std::mutex> lock(mutex_);
        compared_ = {};  // No best-versus-last decision to display.
        return false;
    }
    if (outcome.state == EvaluationOutcome::State::Finished && outcome.results.size() == 2 &&
        outcome.results[0].size() == 1 && outcome.results[1].size() == 1) {
        const EvaluatedCondition& of_best = outcome.results[0][0];
        const EvaluatedCondition& of_last = outcome.results[1][0];
        const int update = result.best.update, last_update = result.last.update;
        const int64_t steps = result.best.steps, last_steps = result.last.steps;
        result.best = PlayedOf(of_best);
        result.best.update = update;
        result.best.steps = steps;
        result.last = PlayedOf(of_last);
        result.last.update = last_update;
        result.last.steps = last_steps;
        result.state = State::Done;
        result.played = result.total;
        // The last one's return less the best one's, start by start. Inside
        // two standard errors of that the two are not told apart, and the
        // last one, which has trained longer, is kept.
        const ReturnDifference& d = result.difference = CompareReturns(of_best, of_last);
        result.within_chance =
            d.starts < 2 || std::abs(d.mean) <= 2.0 * d.deviation / std::sqrt(static_cast<double>(d.starts));
        result.keeps_best = !result.within_chance && d.mean < 0.0;
        spdlog::info("{}: on {} starts the best policy made {:.3f} and the last one {:.3f}: the {} one is kept{}",
                     learner, d.starts, result.best.mean, result.last.mean, result.keeps_best ? "best" : "last",
                     result.within_chance ? " (the difference is within chance)" : "");
    } else if (outcome.state == EvaluationOutcome::State::Failed) {
        result.state = State::Failed;
        result.message = outcome.message;
        spdlog::warn("{}: the best policy and the last one were not compared: {}; the last one is kept", learner,
                     outcome.message);
    } else {
        result.state = State::Skipped;
        spdlog::info("{}: the comparison of the best policy and the last one was ended; the last one is kept", learner);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (result.state != State::Done) result.played = compared_.played;
    compared_ = result;
    return result.keeps_best;
}

// ---------------------------------------------------------------- the two trainings

bool RLTrainingRun::TrainPpo(const std::shared_ptr<plugin::EnvironmentBatch>& batch, TrainingEnvironment env,
                             std::unique_ptr<IExecutableModel>& preview_network,
                             std::shared_ptr<TrainedPolicy>& trained, std::string& error) {
    const auto& c = *config_;
    std::vector<PpoUpdateMetrics> history;
    std::unique_ptr<IExecutableModel> policy, value;
    // A run that goes on: its checkpoint's policy gives the networks, the updates so far and the rest
    std::optional<PpoTrainedState> saved;
    if (resume_) {
        const auto loaded = LoadResumed(error);
        if (!loaded) return false;
        history = std::move(loaded->updates);
        saved = TakePpoState(*loaded);
        policy = std::move(saved->policy);
        value = std::move(saved->value);
    } else if (!BuildRLNetworks(c, policy, value, error)) {
        return false;
    }
    PpoTrainer trainer(std::move(env), std::move(policy), std::move(value), c.ppo);
    if (saved && !trainer.ContinueFrom(std::move(*saved), resume_->progress, error)) return false;
    if (writer_) trainer.KeepProgress();
    trainer.ReportPartTo(&learning_);
    trainer.BeforeFirstStep([this](std::string& why) { return BeginWriting(why); });
    BeginTraining();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        updates_ = history;  // a run that goes on shows what it did before
        trainer_ = &trainer;
        if (paused_) trainer.Pause();
        if (stop_requested_) trainer.Stop();
    }
    spdlog::info("PPO: training on {} x {} for {} steps", c.environment.id, c.copies, c.ppo.total_timesteps);
    // What an update gives to keep
    const auto keep = [&](const PpoUpdateMetrics& update) {
        KeepNow now;
        now.number = update.update;
        now.steps = update.timesteps;
        now.mean_return = update.mean_episode_return;
        now.counts = update.episodes >= kBestEpisodes;
        now.progress = trainer.Progress();
        now.parts = [&trainer](PolicyParts& parts, std::string& why, bool optimizers) {
            return trainer.Parts(parts, why, optimizers);
        };
        now.updates = &history;
        return now;
    };
    std::string traced_path;
    int last_watch = static_cast<int>(Watch::Off);
    bool raw_shown = false;
    const bool ok = trainer.Train(
        [&](const PpoUpdateMetrics& update) {
            PpoUpdateMetrics m = update;
            m.environment_stats = batch->Stats();  // between rollouts: the batch is not stepping
            if (WatchBetweenUpdates(*batch, update.update, last_watch, raw_shown)) {
                auto next = std::make_unique<PreviewNetworks>();
                PpoPolicyCopy copy;
                std::string copy_error;
                if (trainer.CopyPolicy(copy, copy_error)) {
                    next->parameters = std::move(copy.parameters);
                    next->log_std = copy.log_std;
                    next->normalizer = std::move(copy.normalizer);
                    next->update = update.update;
                    next->steps = update.timesteps;
                    CopyForPreview(std::move(next), c, preview_network);
                } else {
                    spdlog::warn("PPO preview: {}", copy_error);
                }
            }
            TraceComputePath("PPO", m.compute_path, traced_path);
            FollowComputeRecord(m.compute_parts, false);
            history.push_back(m);
            KeepAfterReport(keep(m));
            std::lock_guard<std::mutex> lock(mutex_);
            updates_.push_back(std::move(m));
        },
        error);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        trainer_ = nullptr;
    }
    EndTraining();
    EndRawWatch(*batch, raw_shown);
    if (!ok) {
        // A gradient that became NaN or infinite, or a step the environment
        // failed, ends the run with the last good update's networks: they
        // stay for playback and Save, and the run's last checkpoint holds them
        if (trainer.EndedWithSoundNetworks() && !history.empty()) {
            KeepAtEnd(keep(history.back()));
            PpoTrainedState state;
            std::string take_error;
            if (trainer.TakeTrained(state, take_error))
                trained = MakeTrainedPolicy(c, graph_json_, std::move(state), std::move(history));
            else
                spdlog::warn("PPO: the last good networks are not kept: {}", take_error);
        }
        return false;
    }
    CloseComputeRecord();
    // The policy stays for playback and Save (a run stopped before its first update has none)
    if (history.empty()) return true;
    KeepAtEnd(keep(history.back()));
    PpoTrainedState state;
    if (!trainer.TakeTrained(state, error)) return false;
    trained = MakeTrainedPolicy(c, graph_json_, std::move(state), std::move(history));
    return true;
}

bool RLTrainingRun::TrainOffPolicy(const std::shared_ptr<plugin::EnvironmentBatch>& batch, TrainingEnvironment env,
                                   std::unique_ptr<IExecutableModel>& preview_network,
                                   std::shared_ptr<TrainedPolicy>& trained, std::string& error) {
    const auto& c = *config_;
    const char* learner = Learner();
    std::vector<OffPolicyUpdateMetrics> history;
    // A run that goes on: its checkpoint's policy gives the networks, the reports so far and the rest
    std::unique_ptr<TrainedPolicy> loaded;
    if (resume_) {
        loaded = LoadResumed(error);
        if (!loaded) return false;
        history = std::move(loaded->reports);
    }
    // SAC's, TD3's or DQN's trainer through the same loop: the reports, the
    // preview's copies of the actor (DQN: the Q network), Stop / Pause, what
    // the run keeps of itself; true when it trained without failing.
    // `saved`: what the checkpoint of a run that goes on holds.
    const auto train = [&](auto& trainer, auto& saved) {
        if (saved && !trainer.ContinueFrom(
                         std::move(*saved), resume_->progress,
                         [this](ReplayBuffer& buffer, std::string& why) { return FillReplay(*resume_, buffer, why); },
                         error))
            return false;
        if (writer_) trainer.Loop().KeepProgress();
        trainer.Loop().BeforeFirstStep([this](std::string& why) { return BeginWriting(why); });
        BeginTraining();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reports_ = history;  // a run that goes on shows what it did before
            off_policy_ = &trainer.Loop();
            if (paused_) trainer.Pause();
            if (stop_requested_) trainer.Stop();
        }
        // What a report gives to keep. The mean return counts as the
        // learner's own once it learns: before that the actions are random.
        const auto keep = [&](const OffPolicyUpdateMetrics& report) {
            KeepNow now;
            now.number = report.report;
            now.steps = report.timesteps;
            now.mean_return = report.mean_episode_return;
            now.counts = report.learning && report.updates > 0 && report.episodes >= kBestEpisodes;
            now.progress = trainer.Loop().Progress();
            now.buffer = trainer.Loop().Buffer();
            now.parts = [&trainer](PolicyParts& parts, std::string& why, bool optimizers) {
                return trainer.Parts(parts, why, optimizers);
            };
            now.reports = &history;
            return now;
        };
        std::string traced_path;
        int last_watch = static_cast<int>(Watch::Off);
        bool raw_shown = false;
        const bool ok = trainer.Train(
            [&](const OffPolicyUpdateMetrics& report) {
                OffPolicyUpdateMetrics m = report;
                m.environment_stats = batch->Stats();  // between steps: the batch is not stepping
                if (WatchBetweenUpdates(*batch, report.report, last_watch, raw_shown)) {
                    auto next = std::make_unique<PreviewNetworks>();
                    ActorCopy copy;
                    std::string copy_error;
                    if (trainer.CopyPolicy(copy, copy_error)) {
                        next->parameters = std::move(copy.parameters);
                        next->normalizer = std::move(copy.normalizer);
                        next->update = report.report;
                        next->steps = report.timesteps;
                        CopyForPreview(std::move(next), c, preview_network);
                    } else {
                        spdlog::warn("{} preview: {}", learner, copy_error);
                    }
                }
                TraceComputePath(learner, m.compute_path, traced_path);
                FollowComputeRecord(m.compute_parts, false);
                history.push_back(m);
                KeepAfterReport(keep(m));
                std::lock_guard<std::mutex> lock(mutex_);
                reports_.push_back(std::move(m));
            },
            error);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            off_policy_ = nullptr;
        }
        EndTraining();
        EndRawWatch(*batch, raw_shown);
        if (ok) CloseComputeRecord();
        // A run that ended on a step the environment failed, or on a number of
        // its that is not finite, reported where it is first, with sound
        // networks: its last checkpoint holds them, as that of a run that
        // trained to its end or was stopped
        if ((ok || trainer.Loop().EndedWithSoundNetworks()) && !history.empty()) KeepAtEnd(keep(history.back()));
        return ok;
    };
    // The policy stays for playback and Save. A run stopped before its first
    // gradient step has none (a Stop reports where it stopped); one that
    // failed leaves its own only when its networks are sound: it ended on the
    // environment (a step it failed, or a number of its that is not finite).
    const auto leaves_policy = [&history](bool ok, const OffPolicyLoop& loop) {
        return (ok || loop.EndedWithSoundNetworks()) && !history.empty() && history.back().updates > 0;
    };
    // The networks a run leaves; `error` keeps the reason a failed run ended with
    const auto take = [&error, learner](auto& trainer, auto& state, bool ok) {
        std::string why;
        if (trainer.TakeTrained(state, ok ? error : why)) return true;
        if (!ok) spdlog::warn("{}: the networks are not kept: {}", learner, why);
        return false;
    };
    if (c.algorithm == RLAlgorithm::DQN) {
        DqnNetworks networks;
        std::optional<DqnTrainedState> saved;
        if (loaded) {
            saved = TakeDqnState(*loaded);
            networks = std::move(saved->networks);
        } else if (!BuildDqnNetworks(c, networks, error)) {
            return false;
        }
        DqnTrainer trainer(std::move(env), std::move(networks), c.dqn);
        const bool ok = train(trainer, saved);
        if (!leaves_policy(ok, trainer.Loop())) return ok;
        DqnTrainedState state;
        if (!take(trainer, state, ok)) return false;
        trained = MakeDqnTrainedPolicy(c, graph_json_, std::move(state), std::move(history));
        return ok;
    }
    if (c.algorithm == RLAlgorithm::TD3) {
        Td3Networks networks;
        std::optional<Td3TrainedState> saved;
        if (loaded) {
            saved = TakeTd3State(*loaded);
            networks = std::move(saved->networks);
        } else if (!BuildTd3Networks(c, networks, error)) {
            return false;
        }
        Td3Trainer trainer(std::move(env), std::move(networks), c.td3);
        const bool ok = train(trainer, saved);
        if (!leaves_policy(ok, trainer.Loop())) return ok;
        Td3TrainedState state;
        if (!take(trainer, state, ok)) return false;
        trained = MakeTd3TrainedPolicy(c, graph_json_, std::move(state), std::move(history));
        return ok;
    }
    SacNetworks networks;
    std::optional<SacTrainedState> saved;
    if (loaded) {
        saved = TakeSacState(*loaded);
        networks = std::move(saved->networks);
    } else if (!BuildSacNetworks(c, networks, error)) {
        return false;
    }
    SacTrainer trainer(std::move(env), std::move(networks), c.sac);
    const bool ok = train(trainer, saved);
    if (!leaves_policy(ok, trainer.Loop())) return ok;
    SacTrainedState state;
    if (!take(trainer, state, ok)) return false;
    trained = MakeSacTrainedPolicy(c, graph_json_, std::move(state), std::move(history));
    return ok;
}

RLTrainingRun::State RLTrainingRun::Run() {
    const auto& c = *config_;
    const bool off_policy = IsOffPolicy(c.algorithm);
    const char* learner = Learner();
    bool traced = false;
    const auto fail = [this, &traced, learner](const std::string& why) {
        spdlog::error("{}: {}", learner, why);
        if (traced) TrainingTraceCollector::Instance().FinishRun("failed");
        EndKeeping("failed", why);  // before the state says so: the run's folder is free when it does
        std::lock_guard<std::mutex> lock(mutex_);
        message_ = why;
        return State::Failed;
    };
    try {
        // The device: the user's route under the session's execution policy, as supervised
        // training takes it; held on this worker for the whole run, so the
        // Engine knows a training uses it (Preferences > Devices waits)
        ExecutionDeviceContext device;
        ExecutionPolicy policy = ExecutionPolicy::Compatibility;
        try {
            policy = ResolveRunExecutionPolicy(false, learner);
            device = PrepareRunExecutionDevice(policy, learner);
        } catch (const std::exception& e) {
            return fail(std::string("The training device did not start: ") + e.what());
        }
        const ScopedExecutionDeviceContext device_scope(device);
        // One training run per GPU on this machine: wait for it, Stop ends the wait
        auto lease = AcquireGpuRunLease(
            device, [this]() { return stop_requested_.load(); },
            [this](const std::string& message) {
                std::lock_guard<std::mutex> lock(mutex_);
                waiting_ = message;
            });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            waiting_.clear();
        }
        if (lease.cancelled) {
            std::lock_guard<std::mutex> lock(mutex_);
            message_ = "Stopped while waiting for the GPU";
            return State::Stopped;
        }
        if (!lease.error.empty()) spdlog::warn("{}: {}; the run goes on without it", learner, lease.error);
        const ScopedActiveExecutionDeviceContext active_device_scope;
        const std::string run_id =
            LowerName(learner) + "-" +
            std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count());
        TrainingTraceCollector::Instance().StartRun(run_id);
        traced = true;
        ScopedRuntimeLogRunContext log_run_context(run_id);
        log_run_context.SetDevice(device);
        // Every provider call (fused networks, joint Adam, PPO's kernels) goes
        // into the trace; under Strict a provider failure stops the run instead
        // of changing its route, as in graph training (TOFIX233 B)
        const ScopedNeuralDispatchObserver provider_observer(&RecordNeuralDispatchForActiveTrace);
        const ScopedNeuralProviderFailurePolicy provider_policy(
            IsStrictExecutionPolicy(policy) ? NeuralProviderFailurePolicy::Fail : NeuralProviderFailurePolicy::FallBack);
        RecordRunExecutionDeviceBind(device, run_id, learner);
        // The run's placement plan, as a model graph's run builds one: what
        // each part is placed on for the bound device, with the path the
        // registry of record expects on the device the run was asked for.
        // Strict refuses a plan that is not on the device; Strict + path also
        // one whose shipped provider parts would run on ArrayFire.
        const ExecutionPlacementPlan plan = BuildRLExecutionPlacementPlan(c, device);
        TrainingTraceCollector::Instance().RecordPlacementPlan(
            plan.fingerprint, static_cast<uint64_t>(plan.entries.size()), plan.summary,
            "placement_entries=" + std::to_string(plan.entries.size()) + " fingerprint=" + plan.fingerprint +
                " summary=" + plan.summary);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            device_ = device;
            plan_ = plan;
            record_ = JoinComputePathRecord(plan_, {}, device_, false);
        }
        if (!plan.IsExecutable()) {
            return fail("execution_preflight_failed: " + plan.FatalBlockerSummary());
        }
        if (IsStrictExecutionPolicy(policy) && !plan.IsStrictlyExecutable()) {
            const std::string blockers = plan.StrictBlockerSummary();
            TrainingTraceCollector::Instance().RecordRuntimeWarning(std::string(learner) + ".PlacementPreflight",
                                                                    "placement_preflight_failed: " + blockers);
            // The ids and reason codes behind the plain words
            if (!plan.strict_blocker_codes.empty())
                spdlog::error("{}: placement_preflight_failed: {}", learner, plan.StrictBlockerCodeSummary());
            return fail(std::string("The run was refused before it started (policy ") + ExecutionPolicyWord(policy) +
                        "): " + blockers);
        }

        // The policy's record says which code its Python terms ran: the code as it was at Start
        if (const auto terms = c.environment_settings.find(kEngineTermsSetting);
            terms != c.environment_settings.end() && StampEngineTerms(terms->second) != terms->second)
            return fail("The Python code of a task term changed after this run was started: start it again.");

        std::string error;
        // The run's own folder, and what it goes on from: before the
        // environment is made, so a run that cannot go on has made nothing
        if (!PrepareKeeping(run_id, error)) return fail(error);
        std::shared_ptr<plugin::EnvironmentBatch> batch(
            plugin::PluginEnvironmentRegistry::Instance().Create(c.environment_key, c.environment_settings, c.copies,
                                                                 error));
        if (!batch) return fail(error);

        // The preview's own policy network (P5), made before the run seeds its
        // random engine and made for every run: what training draws from that
        // engine (Dropout masks) is then the same whether anyone watches or not
        std::unique_ptr<IExecutableModel> preview_network = PreviewNetwork(c, error);
        if (!preview_network) spdlog::warn("{} preview: {}", learner, error);
        error.clear();
        // The weights from the run's seed, as the supervised trainer seeds its model
        SeedCurrentArrayFireRandomEngine(RLSeed(c));

        TrainingEnvironment env;
        env.info = batch->Info();
        env.count = batch->Count();
        env.reset = [batch](uint64_t seed, float* obs, std::string& e) { return batch->Reset(seed, obs, e); };
        env.step = [batch](const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string& e) {
            return batch->Step(actions, out, e);
        };
        // An environment that saves its copies (plugin/environment_state_api.h): a run that goes on later
        // continues in the middle of their episodes. One that refuses them back says why, and they start anew.
        if (batch->CanSaveState()) {
            env.save = [batch](std::vector<uint8_t>& state, std::string& e) { return batch->SaveState(state, e); };
            env.restore = [this, batch](const std::vector<uint8_t>& state, std::string& e) {
                if (batch->RestoreState(state, e)) return true;
                std::lock_guard<std::mutex> lock(mutex_);
                resumed_.same_copies = false;
                resumed_.copies_note = e;
                return false;
            };
        }
        if (resume_) {
            std::string why;
            if (resume_->progress.copies && resume_->info.ended == "failed") {
                // With the same copies the run is the same bit for bit: it would fail again at the same step
                resume_->progress.copies.reset();
                why = "The run ended on a failure: with the same copies it would meet it again at the same step.";
            } else if (resume_->progress.copies && !env.restore) {
                why = env.info.name + " does not take saved copies back.";
            }
            // The copies go on in their episodes when the checkpoint holds them and the environment takes them back
            std::lock_guard<std::mutex> lock(mutex_);
            resumed_.same_copies = resume_->progress.copies.has_value() && static_cast<bool>(env.restore);
            resumed_.copies_note = why;
        }
        std::shared_ptr<TrainedPolicy> trained;
        const bool ok = off_policy ? TrainOffPolicy(batch, std::move(env), preview_network, trained, error)
                                   : TrainPpo(batch, std::move(env), preview_network, trained, error);
        if (trained) {
            if (const auto* active = cyxwiz::Device::GetCurrentDevice()) {  // where its networks live
                trained->device_type = active->GetType();
                trained->device_id = active->GetDeviceId();
            }
        }
        if (!ok) {
            // A failed run keeps a policy only when its networks are sound: the
            // environment failed a step, PPO's ended on a non-finite gradient (its
            // last good update), or SAC's, TD3's or DQN's on a number of the
            // environment's that is not finite. With it, the best one it had
            if (trained) {
                std::shared_ptr<TrainedPolicy> best = BestToPlay(*trained);
                std::lock_guard<std::mutex> lock(mutex_);
                best_trained_ = std::move(best);
                last_trained_ = trained;
                trained_ = std::move(trained);
            }
            return fail(error);
        }
        if (trained) {
            trained->compute_path_json = ComputePathRecordJson(ComputeRecord()).dump();
            trained->training_world = batch->TrainingWorld();
        }
        const bool stopped = stop_requested_;
        TrainingTraceCollector::Instance().FinishRun(stopped ? "stopped" : "completed");
        traced = false;
        // The run's folder says how it ended and is let go: what follows is
        // not part of what a later run goes on from
        EndKeeping(stopped ? "stopped" : "finished", stopped ? "Stopped" : "Finished");
        // The best policy and the last one, when they are two: both stay to
        // play, and a run that ended by itself plays them on the same starts
        // and keeps the better one
        std::shared_ptr<TrainedPolicy> best = trained ? BestToPlay(*trained) : nullptr;
        bool keeps_best = false;
        if (trained && !stopped && c.keeping.compare_starts > 0) {
            batch.reset();  // the training's copies leave before the comparison makes its own
            try {
                keeps_best = CompareBestAndLast(best, trained);
            } catch (const std::exception& e) {
                // The training ended well: a comparison that cannot be made keeps the last policy, and says why
                comparing_ = false;
                spdlog::warn("{}: the best policy and the last one were not compared: {}; the last one is kept", learner,
                             e.what());
                std::lock_guard<std::mutex> lock(mutex_);
                compared_.state = BestOrLast::State::Failed;
                compared_.message = e.what();
            }
        }
        // A run with two policies says in its folder which one it kept
        if (best) NoteRunKept(RunFolder(), ended_at_, keeps_best ? "best" : "last");
        std::lock_guard<std::mutex> lock(mutex_);
        last_trained_ = trained;
        best_trained_ = best;
        trained_ = keeps_best ? std::move(best) : std::move(trained);
        if (stopped) {
            message_ = "Stopped";
        } else {
            message_ = "Finished";
        }
        spdlog::info("{}: {}", learner, message_);
        return stopped ? State::Stopped : State::Finished;
    } catch (const std::exception& e) {
        return fail(std::string(learner) + " training failed: " + e.what());
    }
}

}  // namespace cyxwiz::rl
