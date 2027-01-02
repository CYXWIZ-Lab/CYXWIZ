#include "job_executor.h"
#include "node_client.h"
#include "node_job_timing.h"
#include "node_job_route.h"
#include "node_data_dir.h"
#include "core/graph_document.h"
#include "core/node_jobs.h"
#include "core/path_text.h"
#include "core/training_progress_estimate.h"
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cyxwiz {
namespace servernode {

namespace {

// What its program has to know of this node to train as the node would: where, and what
// the check of the devices found.
void DescribeThisNode(nodejob::TrainingJob& job, const std::optional<ProcessDeviceSelection>& route) {
    if (route) {
        job.mutable_route()->set_device_type(static_cast<int>(route->type));
        job.mutable_route()->set_device_id(route->device_id);
        // The card itself, which can have another number by now
        const auto saved = GetSavedExecutionDeviceSelection();
        if (saved && saved->type == route->type && saved->device_id == route->device_id) {
            job.mutable_route()->set_physical_fingerprint(saved->physical_fingerprint);
        }
    }
    if (const auto verified = GetRouteQualificationSnapshot()) {
        std::string problem;
        job.set_verified_routes_json(RouteQualificationSnapshotJson(*verified, problem));
        if (!problem.empty()) spdlog::warn("What the device check found cannot be given to a job: {}", problem);
    }
    if (const auto policy = GetSessionExecutionPolicy()) job.set_execution_policy(static_cast<int>(*policy));
    const auto level = spdlog::level::to_string_view(spdlog::default_logger()->level());
    job.set_log_level(std::string(level.data(), level.size()));
}

}  // namespace

JobExecutor::JobExecutor(const std::string& node_id, std::filesystem::path job_program)
    : node_id_(node_id)
    , job_program_(std::move(job_program))
    , node_client_(nullptr)
{
    spdlog::info("JobExecutor initialized for node: {}", node_id_);
}

JobExecutor::~JobExecutor() {
    StopAllWithCheckpoint();
}

JobProgramStart JobExecutor::StartOn(const std::optional<ProcessDeviceSelection>& path, const cyxwiz::DeviceInfo& device) const {
    JobProgramStart start;
    start.program = job_program_;
    start.closed_in = closed_in_;
    // Else it opens a card that is not lent, and keeps memory on it: cyxwiz::Initialize() tries CUDA
    // first. Not for OpenCL: NVIDIA's goes by the same variable, and the devices would get other numbers.
    start.hides_cuda = path && path->type != cyxwiz::DeviceType::CUDA && path->type != cyxwiz::DeviceType::OPENCL;
    // ArrayFire opens all that OpenCL has when a job needs one of them, and Intel's driver for processors
    // cannot be opened closed in where oneAPI is installed. Cards come first: they keep their numbers.
    start.only_cards = path && (path->type != cyxwiz::DeviceType::OPENCL || device.kind == cyxwiz::DeviceKind::GPU);
    if (start.closed_in && path && (device.shares_host_memory || !device.shares_host_memory_known)) {
        // What its owner lends is this computer's own memory. It is for the job, and its program needs some besides
        start.closed_in->memory =
            std::max<std::uint64_t>(start.closed_in->memory, core::LentDeviceBytes(path->type, path->device_id) + (1ull << 30));
    }
    return start;
}

// Starts the program for no job, and waits until it can take one, or until it has taken the step of
// `trial`.
JobExecutor::Tried JobExecutor::TryOut(const JobProgramStart& how, const std::function<bool()>& give_up,
                                       const nodejob::TrainingJob* trial) {
    auto start = how;
    start.job_id = fmt::format("start-check-{:08x}", std::random_device{}());  // another node may use this folder too
    start.limits.stop = {};  // once its time is over
    std::optional<JobProgram> program;
    // A card's compiler makes the kernels of the training first, which takes the most
    const auto until = std::chrono::steady_clock::now() + std::chrono::minutes(trial ? 5 : 1);
    std::error_code ec;
    const auto failed = [&](const std::string& why) {
        std::filesystem::remove(failed_check_log_, ec);  // the log of the last one is enough
        failed_check_log_ = program ? program->Log() : std::filesystem::path();
        return Tried{why, !program || program->HadNoRoom() || std::chrono::steady_clock::now() >= until};
    };
    try {
        program.emplace(start, [&] {
            JobOrders orders;
            orders.stop = std::chrono::steady_clock::now() >= until || (give_up && give_up());
            return orders;
        });
        auto said = program->Hear();
        if (trial && said) program->Give(*trial);
        while (trial && said && !said->has_ended()) said = program->Hear();
        if (!said) return failed(trial ? "the training did not end" : "the program that trains jobs did not answer");
        if (trial && said->ended().how() != nodejob::Ended::FINISHED) {
            return failed(said->ended().error().empty() ? "the training did not end" : said->ended().error());
        }
    } catch (const std::exception& e) {
        return failed(e.what());
    }
    const auto log = program->Log();
    program.reset();
    std::filesystem::remove(log, ec);  // there is no job in it
    return {};
}

std::string JobExecutor::TryJobProgram(const std::function<bool()>& give_up) {
    JobProgramStart start = StartOn(std::nullopt, {});
    start.hides_cuda = start.only_cards = true;
    return TryOut(start, give_up).why;
}

std::optional<std::string> JobExecutor::TryPath(const ProcessDeviceSelection& path, const std::function<bool()>& give_up) {
    const auto name = fmt::format("{}:{}", cyxwiz::ExecutionDeviceSelectionBackendName(path.type), path.device_id);
    nodejob::TrainingJob trial;
    trial.set_is_trial(true);
    DescribeThisNode(trial, path);
    auto start = StartOn(path, cyxwiz::Device(path.type, path.device_id).GetInfo());
    const auto began = std::chrono::steady_clock::now();
    const auto closed = TryOut(start, give_up, &trial);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (give_up && give_up()) return std::nullopt;
    if (closed.why.empty()) {
        spdlog::info("Jobs on {} can be closed in: a small training ran there ({:.1f} s)", name, seconds);
        return closed.why;
    }
    if (closed.says_nothing) {
        spdlog::warn("Whether jobs on {} can be closed in is not known: {}", name, closed.why);
        return std::nullopt;
    }
    // The same without it: only when that works it is the closing in
    auto without = start;
    without.closed_in.reset();
    const auto open = TryOut(without, give_up, &trial);
    if (give_up && give_up()) return std::nullopt;
    if (!open.why.empty()) {
        spdlog::warn("A small training does not run on {} now, closed in or not: {}", name, open.why);
        return std::nullopt;
    }
    // And once more: another program may have had the card the first time
    const auto again = TryOut(start, give_up, &trial);
    if (give_up && give_up()) return std::nullopt;
    if (again.why.empty() || again.says_nothing) {
        spdlog::warn("Jobs on {} could not be closed in the first time ({}); the second time: {}", name, closed.why,
                     again.why.empty() ? "a small training ran there" : again.why);
        return again.why.empty() ? std::optional<std::string>(again.why) : std::nullopt;
    }
    spdlog::warn("Jobs on {} cannot be closed in: {}. Its log: {}", name, again.why, PathText(failed_check_log_));
    return again.why;
}

std::optional<ProcessDeviceSelection> JobExecutor::TakeRefusedPath() {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    return std::exchange(refused_path_, std::nullopt);
}

void JobExecutor::StopAllWithCheckpoint() {
    // Joined outside the lock: a job takes it to end
    std::vector<std::thread> workers;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        for (auto& [id, state] : active_jobs_) {
            spdlog::info("Stopping job {} with a checkpoint...", id);
            if (state->stop_reason.text.empty()) state->stop_reason.text = "The node was stopped.";
            state->stop_with_checkpoint = true;
            state->is_paused = false;
            workers.push_back(std::move(state->worker_thread));
        }
    }
    for (auto& worker : workers) {
        if (worker.joinable()) worker.join();
    }
}

bool JobExecutor::ExecuteJobAsync(const protocol::JobConfig& job_config, const std::string& reservation) {
    std::string job_id = job_config.job_id();

    spdlog::info("Received job execution request: {}", job_id);

    // Create job state
    auto job_state = std::make_shared<JobState>();
    job_state->config = job_config;
    job_state->reservation = reservation;
    job_state->is_running = true;
    job_state->should_cancel = false;
    job_state->start_time = std::chrono::steady_clock::now();

    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        const auto [entry, added] = active_jobs_.try_emplace(job_id, std::move(job_state));
        if (!added) {
            spdlog::warn("Job {} is already running", job_id);
            return false;
        }
        core::JobsOfThisNode().RunStarted(job_id, job_config.name(), job_config.epochs());
        try {
            entry->second->worker_thread = std::thread(&JobExecutor::ExecuteJob, this, job_id);
        } catch (const std::system_error& e) {  // the system has no thread left
            spdlog::error("Job {} could not start: {}", job_id, e.what());
            core::JobsOfThisNode().RunEnded(job_id, core::JobPhase::Failed,
                                            cyxwiz::TrainingFailureCode(cyxwiz::TrainingFailureKind::Internal), e.what());
            active_jobs_.erase(entry);
            return false;
        }
    }

    spdlog::info("Job {} started", job_id);
    return true;
}

bool JobExecutor::CancelJob(const std::string& job_id, const StopReason& why) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);

    auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) {
        spdlog::warn("Cannot cancel job {}: not found", job_id);
        return false;
    }

    spdlog::info("Cancelling job {}...", job_id);
    if (it->second->stop_reason.text.empty()) it->second->stop_reason = why;
    it->second->should_cancel = true;

    return true;
}

bool JobExecutor::StopJobWithCheckpoint(const std::string& job_id, const StopReason& why) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);

    auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) {
        spdlog::warn("Cannot stop job {}: not found", job_id);
        return false;
    }

    spdlog::info("Stopping job {} with a checkpoint...", job_id);
    if (it->second->stop_reason.text.empty()) it->second->stop_reason = why;
    it->second->stop_with_checkpoint = true;
    it->second->is_paused = false;
    return true;
}

bool JobExecutor::PauseJob(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);

    auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) {
        spdlog::warn("Cannot pause job {}: not found", job_id);
        return false;
    }

    if (!it->second->is_running) {
        spdlog::warn("Cannot pause job {}: not running", job_id);
        return false;
    }

    if (it->second->is_paused) {
        spdlog::info("Job {} is already paused", job_id);
        return true;
    }

    spdlog::info("Pausing job {}...", job_id);
    it->second->is_paused = true;
    core::JobsOfThisNode().RunChange(job_id, [](core::NodeJob& job) { job.phase = core::JobPhase::Paused; });
    return true;
}

bool JobExecutor::ResumeJob(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);

    auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) {
        spdlog::warn("Cannot resume job {}: not found", job_id);
        return false;
    }

    if (!it->second->is_paused) {
        spdlog::warn("Cannot resume job {}: not paused", job_id);
        return false;
    }
    core::JobsOfThisNode().RunChange(job_id, [](core::NodeJob& job) { job.phase = core::JobPhase::Training; });

    spdlog::info("Resuming job {}...", job_id);
    it->second->is_paused = false;

    return true;
}

bool JobExecutor::SaveModel(const std::string& job_id, const std::filesystem::path& file, std::string& problem) {
    std::shared_ptr<JobState> state;
    {
        // Only to find it: other jobs come and go while a large model is written
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        const auto it = active_jobs_.find(job_id);
        if (it != active_jobs_.end()) state = it->second;
    }
    if (!state || !state->program) {
        problem = "the job has ended";
        return false;
    }
    try {
        return state->program->SaveModel(file, problem);
    } catch (const JobProgramError& e) {
        SetFailure(*state, e.kind);
        problem = e.what();
        return false;
    }
}

size_t JobExecutor::GetActiveJobCount() const {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    return active_jobs_.size();
}

std::vector<std::pair<std::string, std::uint64_t>> JobExecutor::ActiveJobMemory() const {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    std::vector<std::pair<std::string, std::uint64_t>> jobs;
    for (const auto& [id, state] : active_jobs_) {
        jobs.emplace_back(id, static_cast<std::uint64_t>(std::max<std::int64_t>(0, state->config.estimated_memory())));
    }
    return jobs;
}

struct JobExecutor::JobCallbackSlot {
    std::mutex mutex;  // held during a call
    JobCallbacks callbacks;
};

std::shared_ptr<JobExecutor::JobCallbackSlot> JobExecutor::SetJobCallbacks(const std::string& job_id,
                                                                           JobCallbacks callbacks) {
    auto slot = std::make_shared<JobCallbackSlot>();
    slot->callbacks = std::move(callbacks);
    std::lock_guard<std::mutex> lock(callback_mutex_);
    job_callbacks_[job_id] = slot;
    return slot;
}

void JobExecutor::ClearJobCallbacks(const std::string& job_id, const std::shared_ptr<JobCallbackSlot>& slot) {
    if (!slot) return;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        const auto it = job_callbacks_.find(job_id);
        if (it != job_callbacks_.end() && it->second == slot) job_callbacks_.erase(it);
    }
    std::lock_guard<std::mutex> call(slot->mutex);
    slot->callbacks = {};
}

template <class Callback, class... Args>
void JobExecutor::Call(Callback JobCallbacks::*member, const std::string& job_id, Args&&... args) {
    std::shared_ptr<JobCallbackSlot> slot;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        const auto it = job_callbacks_.find(job_id);
        if (it == job_callbacks_.end()) return;
        slot = it->second;
    }
    std::lock_guard<std::mutex> call(slot->mutex);
    if (const auto& callback = slot->callbacks.*member) callback(job_id, std::forward<Args>(args)...);
}

bool JobExecutor::WaitUntilEnded(const std::string& job_id, std::chrono::milliseconds limit) const {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (true) {
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            if (!active_jobs_.count(job_id)) return true;
        }
        if (std::chrono::steady_clock::now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

void JobExecutor::SetNodeClient(NodeClient* client) {
    node_client_ = client;
}

void JobExecutor::SetStopLimits(const JobStopLimits& limits) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    stop_limits_ = limits;
}

std::chrono::milliseconds JobExecutor::LongestStop() const {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    // The last of its model is told to stop after it was told to stop training
    return std::max(stop_limits_.stop, stop_limits_.save) + stop_limits_.save + std::chrono::minutes(1);
}

void JobExecutor::SetFailure(JobState& state, cyxwiz::TrainingFailureKind kind) {
    std::lock_guard<std::mutex> lock(state.end_mutex);
    state.failure = kind;
}

void JobExecutor::ExecuteJob(const std::string& job_id) {
    spdlog::info("Worker thread started for job: {}", job_id);

    JobState* state = nullptr;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        if (it == active_jobs_.end()) {
            spdlog::error("Job {} not found in active jobs", job_id);
            return;
        }
        state = it->second.get();
    }

    bool success = false;
    std::string error_msg;

    try {
        const auto trained = RunTraining(job_id, state);
        const bool finished = trained == Trained::Finished && !state->should_cancel;
        if (!finished) error_msg = state->should_cancel ? "Job cancelled by user" : "Training failed";
        if (trained != Trained::Ended) {
            std::string problem;
            Call(&JobCallbacks::save, job_id, finished, problem);
            if (finished) error_msg = problem;
            else SetFailure(*state, cyxwiz::TrainingFailureKind::None);  // it was stopped, whatever its model came to
        }
        success = finished && error_msg.empty();
    } catch (const JobProgramError& e) {
        spdlog::error("Job {}: {}", job_id, e.what());
        SetFailure(*state, e.kind);
        error_msg = e.what();
    } catch (const std::exception& e) {
        spdlog::error("Exception during job execution: {}", e.what());
        error_msg = e.what();
        success = false;
    }
    // Before anybody hears that the job is over: its files are free, and so is its memory
    state->program.reset();

    // Mark as not running
    state->is_running = false;
    NoteEnd(job_id, state, success, error_msg);

    // Report final result to Central Server
    if (node_client_ && node_client_->IsRegistered()) {
        // Build final metrics map
        std::map<std::string, double> final_metrics;
        final_metrics["loss"] = state->current_metrics.loss;
        if (cyxwiz::IsAccuracy(state->current_metrics.accuracy))
            final_metrics["accuracy"] = state->current_metrics.accuracy;

        // Calculate total compute time
        auto now = std::chrono::steady_clock::now();
        auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - state->start_time);

        std::optional<cyxwiz::GraphTrainingJobTiming> run_timing;
        {
            std::lock_guard<std::mutex> lock(state->end_mutex);
            run_timing = state->run_timing;
        }
        NodeJobPhases phases;
        phases.wall_seconds = std::chrono::duration<double>(now - state->start_time).count();
        if (run_timing) phases.run = *run_timing;
        const auto timing = MakeJobTiming(phases);
        protocol::EnvironmentFingerprint environment;
        FillEnvironmentFingerprint(cyxwiz::DetectMachineCapability().environment, &environment);

        // Send final result to Central Server
        node_client_->ReportJobResult(
            job_id,
            success ? protocol::STATUS_SUCCESS : protocol::STATUS_FAILED,
            final_metrics,
            "",  // model_weights_uri - TODO: implement model saving
            "",  // model_weights_hash - TODO: implement model saving
            0,   // model_size - TODO: implement model saving
            total_time.count(),
            error_msg,
            &timing,
            &environment
        );
    }

    try {
        Call(&JobCallbacks::completion, job_id, success, error_msg);
    } catch (const std::exception& e) {
        spdlog::error("The end of job {} could not be handled: {}", job_id, e.what());
    }

    spdlog::info("Job {} finished. Success: {}", job_id, success);

    // Clean up job state (detach thread first)
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        auto it = active_jobs_.find(job_id);
        if (it != active_jobs_.end()) {
            if (it->second->worker_thread.joinable()) {
                it->second->worker_thread.detach();
            }
            active_jobs_.erase(it);
        }
    }
}

void JobExecutor::NoteEnd(const std::string& job_id, JobState* state, bool success, const std::string& error) {
    auto& jobs = core::JobsOfThisNode();
    if (success) {
        jobs.RunEnded(job_id, core::JobPhase::Finished);
        return;
    }
    StopReason why;
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        why = state->stop_reason;
    }
    cyxwiz::TrainingFailureKind failure = cyxwiz::TrainingFailureKind::None;
    {
        std::lock_guard<std::mutex> lock(state->end_mutex);
        failure = state->failure;
    }
    // Told to stop, and it did not fail on its own before that
    const bool failed = failure != cyxwiz::TrainingFailureKind::None && failure != cyxwiz::TrainingFailureKind::Cancelled &&
                        failure != cyxwiz::TrainingFailureKind::ReservationEnded;
    if (!failed && !why.text.empty()) {
        jobs.RunEnded(job_id, core::JobPhase::Stopped, cyxwiz::TrainingFailureCode(why.kind), why.text);
        return;
    }
    if (failure == cyxwiz::TrainingFailureKind::None) failure = cyxwiz::TrainingFailureKind::Internal;
    jobs.RunEnded(job_id, core::JobPhase::Failed, cyxwiz::TrainingFailureCode(failure), error);
}

namespace {

// The job's dataset as Data Input files for its program. Empty: the
// graph's own Data Input paths (files on this node). "file://<path>" or
// "file://parquet/<path>" / "file://arrow/<path>": that file replaces the
// graph's single Data Input. Legacy MNIST/CIFAR/CSV/mock URIs are refused.
bool ResolveJobDatasetFiles(const std::string& dataset_uri, const std::string& graph_json,
                            std::map<std::string, std::string>& files, std::string& error) {
    if (dataset_uri.empty()) return true;
    if (dataset_uri.rfind("mock://", 0) == 0) {
        error = "mock datasets are not trained (dataset_uri '" + dataset_uri + "')";
        return false;
    }
    std::string path = dataset_uri;
    if (path.rfind("file://", 0) == 0) {
        path = path.substr(7);
        for (const char* legacy : {"mnist/", "cifar10/", "csv/"}) {
            if (path.rfind(legacy, 0) == 0) {
                error = "dataset_uri '" + dataset_uri + "' uses a retired loader; send Parquet or Arrow IPC "
                        "(file://<path>) or leave it empty to use the graph's Data Input paths";
                return false;
            }
        }
        for (const char* typed : {"parquet/", "arrow/"}) {
            if (path.rfind(typed, 0) == 0) path = path.substr(std::string(typed).size());
        }
    } else if (dataset_uri.find("://") != std::string::npos) {
        error = "unsupported dataset_uri scheme: " + dataset_uri;
        return false;
    }
    std::vector<std::string> inputs;
    try {
        const auto graph = nlohmann::json::parse(graph_json);
        for (const auto& node : graph.at("nodes")) {
            if (node.value("type", -1) != static_cast<int>(gui::NodeType::DataInput)) continue;
            const auto params = node.value("parameters", nlohmann::json::object());
            inputs.push_back(params.value("dataset_name", std::string()));
        }
    } catch (const std::exception& e) {
        error = std::string("the job's graph is not valid JSON: ") + e.what();
        return false;
    }
    if (inputs.size() != 1 || inputs.front().empty()) {
        error = "dataset_uri names one file but the graph has " + std::to_string(inputs.size()) +
                " Data Inputs; leave dataset_uri empty to use the graph's own paths";
        return false;
    }
    files[inputs.front()] = path;
    return true;
}

}  // namespace

JobExecutor::Trained JobExecutor::RunTraining(const std::string& job_id, JobState* state) {
    spdlog::info("Starting training for job: {}", job_id);
    const auto& config = state->config;

    // TOFIX118 P2: the job trains with the Engine's compiler, preparation and
    // executor (RunGraphTrainingJob, in its own program); unsupported graphs and
    // inputs fail with the reason instead of training something else.
    nodejob::TrainingJob job;
    job.set_graph_json(config.model_definition());
    const auto refuse = [state](cyxwiz::TrainingFailureKind kind, const std::string& reason) {
        SetFailure(*state, kind);
        throw std::runtime_error(reason);
    };
    if (job.graph_json().empty()) {
        refuse(cyxwiz::TrainingFailureKind::Refused, "the job has no model definition (graph)");
    }
    std::map<std::string, std::string> files;
    std::string error;
    if (!ResolveJobDatasetFiles(config.dataset_uri(), job.graph_json(), files, error)) {
        refuse(cyxwiz::TrainingFailureKind::DataError, error);
    }
    for (const auto& [name, path] : files) {
        auto& file = *job.add_data_files();
        file.set_dataset_name(name);
        file.set_path(path);
    }
    job.set_epochs(config.epochs());
    job.set_batch_size(config.batch_size());

    // Train on the route admission checked (see NodeJobRoute)
    const auto route = NodeJobRoute();
    cyxwiz::DeviceInfo device;
    if (route) {
        const auto path = fmt::format("{} device {}", cyxwiz::ExecutionDeviceSelectionBackendName(route->type),
                                      route->device_id);
        device = cyxwiz::Device(route->type, route->device_id).GetInfo();
        core::JobsOfThisNode().RunsOn(job_id, device.name, path);
    }
    DescribeThisNode(job, route);

    // Resume checkpoints (TOFIX118 P4e-3): every epoch end, and inside every
    // epoch, any kind of data (TOFIX242 2.6e), every N optimizer steps (the
    // job's "resume_checkpoint_every_steps", default 500). A job that already
    // has checkpoints (re-sent after a node restart or reconnect) resumes: its
    // program looks for them, and opens them.
    UseJobCheckpoints(job_id);
    job.set_checkpoint_folder(PathText(NodeJobCheckpointDir(job_id)));
    job.set_checkpoint_every_steps(500);
    for (const auto& [key, value] : config.hyperparameters()) {
        if (key == "resume_checkpoint_every_steps") {
            job.set_checkpoint_every_steps(std::max(0, std::atoi(value.c_str())));
        } else {
            spdlog::warn("Job {}: hyperparameter '{}' is not applied; the graph's optimizer and Data Loader "
                         "settings are used", job_id, key);
        }
    }

    auto start = StartOn(route, device);
    start.job_id = job_id;
    start.reservation = state->reservation;
    if (start.closed_in && route && core::LentOpen(route->type, route->device_id)) {
        spdlog::warn("Job {} is not closed in, as this node's owner chose for {}", job_id, device.name);
        start.closed_in.reset();
    }
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        start.limits = stop_limits_;
    }
    state->program = std::make_unique<JobProgram>(
        start, [state] { return JobOrders{state->should_cancel, state->stop_with_checkpoint, state->is_paused}; });
    auto& program = *state->program;
    spdlog::info("Job {} trains in a program of its own (process {}); its log: {}", job_id, program.Id(),
                 PathText(program.Log()));

    // Live progress (TOFIX118 P4c): batch position, rate and ETA from the
    // shared estimator. So that short batches and epochs do not flood the stream,
    // each kind has its own limit: the Engine draws its curves with a point for
    // each epoch it hears of. What was left out last comes after the run.
    int run_batch_size = 0;
    cyxwiz::TrainingEtaEstimator eta;
    constexpr std::chrono::milliseconds kBetweenBatchReports{2000};
    constexpr std::chrono::milliseconds kBetweenEpochReports{100};
    const auto run_clock = std::chrono::steady_clock::now();
    auto last_report = run_clock - std::chrono::hours(1);
    auto last_epoch_report = last_report;
    bool report_left_out = false;
    const auto report = [&, state](std::chrono::steady_clock::time_point& last, std::chrono::milliseconds between) {
        const auto now = std::chrono::steady_clock::now();
        state->current_metrics.time_elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - state->start_time).count();
        report_left_out = now - last < between;
        if (report_left_out) return false;
        last = last_report = now;
        ReportProgress(job_id, state);
        return true;
    };
    const auto on_batch = [&, state](const nodejob::Batch& batch) {
        const auto now = std::chrono::steady_clock::now();
        auto& metrics = state->current_metrics;
        metrics.running_epoch = batch.epoch();
        metrics.current_batch = batch.batch();
        metrics.total_batches = batch.batches();
        metrics.samples_processed += run_batch_size;
        eta.Observe(std::chrono::duration<double>(now - run_clock).count(), batch.epoch(), batch.batch(), batch.batches(),
                    metrics.total_epochs);
        metrics.fraction_complete = eta.FractionComplete();
        metrics.samples_per_second = eta.BatchesPerSecond() * run_batch_size;
        constexpr double kForever = 1e12;
        const auto remaining = eta.RemainingSeconds();
        metrics.eta_seconds = remaining ? std::min(*remaining, kForever) : -1.0;
        report(last_report, kBetweenBatchReports);
    };
    const auto on_epoch = [&, state](const nodejob::Epoch& epoch) {
        auto& metrics = state->current_metrics;
        metrics.current_epoch = epoch.epoch();
        metrics.loss = epoch.has_loss() ? epoch.loss() : std::numeric_limits<double>::quiet_NaN();
        metrics.accuracy = epoch.accuracy();
        core::JobEpoch done;
        done.epoch = epoch.epoch();
        done.loss = metrics.loss;
        if (epoch.accuracy() >= 0.0f) done.accuracy = epoch.accuracy();
        if (epoch.has_validation_loss()) {
            metrics.custom_metrics["val_loss"] = done.validation_loss = epoch.validation_loss();
        }
        if (epoch.has_validation_accuracy()) {
            metrics.custom_metrics["val_accuracy"] = done.validation_accuracy = epoch.validation_accuracy();
        }
        core::JobsOfThisNode().EpochDone(job_id, done);
        if (!report(last_epoch_report, kBetweenEpochReports)) return;
        spdlog::info("Job {} - Epoch {}/{}: Loss={:.4f}{}", job_id, epoch.epoch(), metrics.total_epochs, metrics.loss,
                     cyxwiz::IsAccuracy(metrics.accuracy) ? fmt::format(", Acc={:.2f}%", metrics.accuracy * 100.0)
                                                          : std::string());
    };

    // The node tries its device again before the next job: that would not begin either
    const auto device_refused = [&, state] {
        if (!start.closed_in || !route || program.HadItsDevice() || program.HadNoRoom() || state->should_cancel) return;
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        refused_path_ = route;
    };
    const auto hear = [&] {
        try {
            return program.Hear();
        } catch (const JobProgramError&) {
            device_refused();
            throw;
        }
    };
    nodejob::Ended ended;
    for (bool runs = true; runs;) {
        const auto said = hear();
        if (!said) return Trained::Ended;
        switch (said->said_case()) {
            case nodejob::FromJob::kReady: program.Give(job); break;
            case nodejob::FromJob::kMemoryNeeded: {
                cyxwiz::AdmissionDecision decision;
                Call(&JobCallbacks::memory, job_id, said->memory_needed().bytes_needed(), decision);
                program.Answer(decision);
                break;
            }
            case nodejob::FromJob::kStarted:
                state->current_metrics.total_epochs = said->started().epochs();
                run_batch_size = said->started().batch_size();
                spdlog::info("Job {}: beginning training, {} epochs, batch size {}", job_id, said->started().epochs(),
                             run_batch_size);
                break;
            case nodejob::FromJob::kBatch: on_batch(said->batch()); break;
            case nodejob::FromJob::kEpoch: on_epoch(said->epoch()); break;
            case nodejob::FromJob::kCheckpointWritten: {
                const auto& checkpoint = said->checkpoint_written();
                Call(&JobCallbacks::checkpoint, job_id, checkpoint.model_sha256(), checkpoint.epoch(),
                     checkpoint.next_batch());
                program.Answer();
                break;
            }
            case nodejob::FromJob::kEnded:
                ended = said->ended();
                if (ended.how() == nodejob::Ended::FAILED) device_refused();
                runs = false;
                break;
            default: break;  // nothing to do for
        }
    }

    if (state->current_metrics.current_epoch == 0 && ended.has_last_loss()) {
        // It went on from a checkpoint and finished no epoch of its own: the last one is the checkpoint's
        state->current_metrics.current_epoch = ended.last_epoch();
        state->current_metrics.loss = ended.last_loss();
        if (ended.has_last_accuracy()) state->current_metrics.accuracy = ended.last_accuracy();
        report_left_out = true;
    }
    if (report_left_out) ReportProgress(job_id, state);
    {
        std::lock_guard<std::mutex> lock(state->end_mutex);
        auto& timing = state->run_timing.emplace();
        timing.prepare_seconds = ended.prepare_seconds();
        timing.train_seconds = ended.train_seconds();
        timing.batches_trained = ended.batches_trained();
        timing.samples_trained = ended.samples_trained();
        timing.tokens_per_sample = ended.tokens_per_sample();
        state->failure = static_cast<cyxwiz::TrainingFailureKind>(ended.failure());
    }
    switch (ended.how()) {
        case nodejob::Ended::FINISHED:
            spdlog::info("Training completed successfully for job: {}", job_id);
            return Trained::Finished;
        case nodejob::Ended::STOPPED:
            spdlog::info("Training cancelled for job: {}", job_id);
            return Trained::Stopped;
        default: throw std::runtime_error(ended.error());
    }
}

std::optional<cyxwiz::GraphTrainingJobTiming> JobExecutor::GetJobRunTiming(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    const auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) return std::nullopt;
    std::lock_guard<std::mutex> end_lock(it->second->end_mutex);
    return it->second->run_timing;
}

cyxwiz::TrainingFailureKind JobExecutor::GetJobFailure(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    const auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) return cyxwiz::TrainingFailureKind::None;
    std::lock_guard<std::mutex> end_lock(it->second->end_mutex);
    return it->second->failure;
}

void JobExecutor::ReportProgress(const std::string& job_id, JobState* state) {
    // Batch-level fraction once batches are known; the epoch ratio before.
    const auto& live = state->current_metrics;
    double progress = live.total_batches > 0 ? live.fraction_complete
                      : live.total_epochs > 0 ? static_cast<double>(live.current_epoch) / live.total_epochs
                                              : 0.0;

    core::JobsOfThisNode().RunChange(job_id, [&](core::NodeJob& job) {
        job.progress = progress;
        job.epochs = live.total_epochs;
    });
    Call(&JobCallbacks::progress, job_id, progress, state->current_metrics);

    // Report to Central Server via NodeClient if available
    if (node_client_ && node_client_->IsRegistered()) {
        // Build metrics map
        std::map<std::string, double> metrics;
        metrics["loss"] = state->current_metrics.loss;
        if (cyxwiz::IsAccuracy(state->current_metrics.accuracy)) metrics["accuracy"] = state->current_metrics.accuracy;
        metrics["learning_rate"] = state->current_metrics.learning_rate;

        // Add custom metrics
        for (const auto& [key, value] : state->current_metrics.custom_metrics) {
            metrics[key] = value;
        }

        // Send status update to Central Server
        node_client_->UpdateJobStatus(
            job_id,
            protocol::STATUS_IN_PROGRESS,
            progress,
            metrics,
            state->current_metrics.current_epoch,
            ""  // log_message - empty for now
        );
    }
}

} // namespace servernode
} // namespace cyxwiz
