#include "job_executor.h"
#include "node_client.h"
#include "node_job_timing.h"
#include "node_job_route.h"
#include "node_data_dir.h"
#include "core/node_jobs.h"
#include "core/path_text.h"
#include "core/training_checkpoint.h"
#include "core/model_builder.h"
#include "core/model_memory_estimate.h"
#include "core/training_progress_estimate.h"
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <type_traits>

// Backend includes for real training
#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/layers/linear.h>
#include <cyxwiz/loss.h>

// Shared training core (after node_client.h: gRPC sets up winsock first)
#include "core/graph_training_job.h"

namespace cyxwiz {
namespace servernode {

JobExecutor::JobExecutor(const std::string& node_id)
    : node_id_(node_id)
    , node_client_(nullptr)
{
    spdlog::info("JobExecutor initialized for node: {}", node_id_);
}

JobExecutor::~JobExecutor() {
    StopAllWithCheckpoint();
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

bool JobExecutor::ExecuteJobAsync(const protocol::JobConfig& job_config) {
    std::string job_id = job_config.job_id();

    spdlog::info("Received job execution request: {}", job_id);

    // Create job state
    auto job_state = std::make_shared<JobState>();
    job_state->config = job_config;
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

bool JobExecutor::SaveWeights(const std::string& job_id, std::ostream& out, std::string& error) {
    std::shared_ptr<JobState> state;
    {
        // Only to find it: other jobs come and go while a large model is written
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        const auto it = active_jobs_.find(job_id);
        if (it != active_jobs_.end()) state = it->second;
    }
    if (!state) {
        error = "the job has ended";
        return false;
    }
    std::lock_guard<std::mutex> model_lock(state->model_mutex);
    if (!state->model) {
        error = "the job has no model";
        return false;
    }

    const auto write = [&out](const void* data, std::size_t bytes) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    };
    const auto number = [&write](auto value) { write(&value, sizeof(value)); };
    try {
        auto parameters = state->model->GetParameters();
        write("CYXW", 4);
        number(static_cast<std::uint32_t>(parameters.size()));
        for (auto& [name, tensor] : parameters) {
            number(static_cast<std::uint32_t>(name.size()));
            write(name.data(), name.size());
            const auto shape = tensor.Shape();
            number(static_cast<std::uint32_t>(shape.size()));
            for (const std::size_t dim : shape) number(static_cast<std::uint64_t>(dim));
            const std::uint64_t bytes = tensor.NumElements() * sizeof(float);
            number(bytes);
            const void* data = bytes > 0 ? tensor.ReadData() : nullptr;
            if (bytes > 0 && !data) {
                error = "the weights " + name + " could not be read from the device";
                return false;
            }
            write(data, bytes);
            if (!out) return false;
            tensor = cyxwiz::Tensor();  // the copy that was read from the device
        }
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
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
        success = RunTraining(job_id, state);
        if (state->should_cancel) {
            error_msg = "Job cancelled by user";
            success = false;
        } else if (!success) {
            error_msg = "Training failed";
        } else {
            Call(&JobCallbacks::save, job_id, error_msg);
            success = error_msg.empty();
        }
    } catch (const std::exception& e) {
        spdlog::error("Exception during job execution: {}", e.what());
        error_msg = e.what();
        success = false;
    }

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
            std::lock_guard<std::mutex> lock(state->model_mutex);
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
        std::lock_guard<std::mutex> lock(state->model_mutex);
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

// The job's dataset as Data Input files for RunGraphTrainingJob. Empty: the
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

bool JobExecutor::RunTraining(const std::string& job_id, JobState* state) {
    spdlog::info("Starting training for job: {}", job_id);
    const auto& config = state->config;

    // TOFIX118 P2: the node trains with the Engine's compiler, preparation and
    // executor (RunGraphTrainingJob); unsupported graphs and inputs fail with
    // the reason instead of training something else.
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = config.model_definition();
    const auto refuse = [state](cyxwiz::TrainingFailureKind kind, const std::string& reason) {
        {
            std::lock_guard<std::mutex> lock(state->model_mutex);
            state->failure = kind;
        }
        throw std::runtime_error(reason);
    };
    if (request.graph_json.empty()) {
        refuse(cyxwiz::TrainingFailureKind::Refused, "the job has no model definition (graph)");
    }
    std::string error;
    if (!ResolveJobDatasetFiles(config.dataset_uri(), request.graph_json, request.dataset_files, error)) {
        refuse(cyxwiz::TrainingFailureKind::DataError, error);
    }
    request.epochs_override = config.epochs();
    request.batch_size_override = config.batch_size();

    // Train on the route admission checked: this thread starts on ArrayFire's
    // default backend, not the one the daemon activated (see NodeJobRoute).
    if (const auto route = NodeJobRoute()) {
        const auto path = fmt::format("{} device {}", cyxwiz::ExecutionDeviceSelectionBackendName(route->type),
                                      route->device_id);
        const auto device = cyxwiz::Device(route->type, route->device_id).GetInfo().name;
        core::JobsOfThisNode().RunsOn(job_id, device, path);
        const auto activation = cyxwiz::Device(route->type, route->device_id).ActivateExact(false);
        if (!activation.success) {
            refuse(cyxwiz::TrainingFailureKind::DeviceError,
                   "the node's compute route could not be activated: " + activation.message);
        }
    }

    // Resume checkpoints (TOFIX118 P4e-3): every epoch end, and inside every
    // epoch, any kind of data (TOFIX242 2.6e), every N optimizer steps (the
    // job's "resume_checkpoint_every_steps", default 500). A job that already
    // has checkpoints (re-sent after a node restart or reconnect) resumes.
    const auto checkpoint_dir = NodeJobCheckpointDir(job_id);
    UseJobCheckpoints(job_id);
    request.resume_checkpoint_root = checkpoint_dir;
    request.resume_checkpoint_every_steps = 500;
    for (const auto& [key, value] : config.hyperparameters()) {
        if (key == "resume_checkpoint_every_steps") {
            request.resume_checkpoint_every_steps = std::max(0, std::atoi(value.c_str()));
        } else {
            spdlog::warn("Job {}: hyperparameter '{}' is not applied; the graph's optimizer and Data Loader "
                         "settings are used", job_id, key);
        }
    }
    // A checkpoint an older Engine wrote (runtime schema 1) cannot continue
    // the job exactly (TOFIX242 2.6b): the job starts fresh, and the folder is
    // kept aside as older-<name> so the new run's checkpoints are the ones
    // found after the next restart.
    while (const auto latest = cyxwiz::FindRunCheckpoint(checkpoint_dir, cyxwiz::RunCheckpoint::LatestResume)) {
        std::string open_error;
        const auto view = cyxwiz::OpenCheckpoint(*latest, open_error);
        if (view && view->Summary().can_resume) {
            request.resume_from = "latest";
            spdlog::info("Job {}: resuming from {}", job_id, PathText(*latest));
            break;
        }
        const std::string why = view ? view->Summary().resume_refusal : open_error;
        // Left in place it would stay the newest, and the fresh run would
        // train beside it: a folder that cannot be moved fails the job.
        std::filesystem::path aside;
        std::string aside_error;
        if (!cyxwiz::SetCheckpointAside(*latest, aside, aside_error)) {
            refuse(cyxwiz::TrainingFailureKind::Refused,
                   "the checkpoint " + PathText(*latest) + " cannot continue the job (" + why +
                       ") and cannot be set aside: " + aside_error);
        }
        spdlog::warn("Job {}: the checkpoint {} cannot continue the job: {}; it is kept as {}", job_id,
                     PathText(*latest), why, PathText(aside.filename()));
    }
    if (request.resume_from.empty()) spdlog::info("Job {}: no checkpoint to continue; the job starts fresh", job_id);

    cyxwiz::GraphTrainingJobCallbacks callbacks;
    int run_batch_size = 0;
    callbacks.on_start = [state, &run_batch_size](int epochs, int batch_size) {
        state->current_metrics.total_epochs = epochs;
        run_batch_size = batch_size;
        spdlog::info("Beginning training: {} epochs, batch size {}", epochs, batch_size);
    };
    callbacks.admit = [this, &job_id](const cyxwiz::TrainingConfiguration& training) {
        const cyxwiz::QuietModelBuildScope quiet;  // the log tells of the model once, when it is built to train
        cyxwiz::AdmissionDecision decision;
        const auto memory = cyxwiz::EstimateTrainingMemory(training);
        if (memory.available) {
            Call(&JobCallbacks::memory, job_id, memory.total_bytes, decision);
            for (const auto& left_out : memory.not_counted) {
                spdlog::info("Job {}: its memory is counted without {}", job_id, left_out);
            }
        } else {
            spdlog::info("Job {}: its memory cannot be counted before it runs: {}", job_id, memory.unavailable_reason);
        }
        return decision;
    };
    // Live progress (TOFIX118 P4c): batch position, rate and ETA from the
    // shared estimator. So that short batches and epochs do not flood the stream,
    // each kind has its own limit: the Engine draws its curves with a point for
    // each epoch it hears of. What was left out last comes after the run.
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
    callbacks.on_batch = [&, state](int epoch, int batch, int total_batches, float, float) {
        const auto now = std::chrono::steady_clock::now();
        auto& metrics = state->current_metrics;
        metrics.running_epoch = epoch;
        metrics.current_batch = batch;
        metrics.total_batches = total_batches;
        metrics.samples_processed += run_batch_size;
        eta.Observe(std::chrono::duration<double>(now - run_clock).count(), epoch, batch, total_batches,
                    metrics.total_epochs);
        metrics.fraction_complete = eta.FractionComplete();
        metrics.samples_per_second = eta.BatchesPerSecond() * run_batch_size;
        const auto remaining = eta.RemainingSeconds();
        metrics.eta_seconds = remaining ? *remaining : -1.0;
        report(last_report, kBetweenBatchReports);
    };
    callbacks.on_epoch = [&, state](int epoch, float train_loss, float train_acc, float val_loss, float val_acc, float) {
        auto& metrics = state->current_metrics;
        metrics.current_epoch = epoch;
        metrics.loss = train_loss;
        metrics.accuracy = train_acc;
        if (cyxwiz::EpochValidated(val_loss)) metrics.custom_metrics["val_loss"] = val_loss;
        if (val_acc >= 0.0f) metrics.custom_metrics["val_accuracy"] = val_acc;
        core::JobEpoch done;
        done.epoch = epoch;
        done.loss = train_loss;
        if (train_acc >= 0.0f) done.accuracy = train_acc;
        if (cyxwiz::EpochValidated(val_loss)) done.validation_loss = val_loss;
        if (val_acc >= 0.0f) done.validation_accuracy = val_acc;
        core::JobsOfThisNode().EpochDone(job_id, done);
        if (!report(last_epoch_report, kBetweenEpochReports)) return;
        spdlog::info("Job {} - Epoch {}/{}: Loss={:.4f}{}", job_id, epoch, metrics.total_epochs, metrics.loss,
                     cyxwiz::IsAccuracy(metrics.accuracy) ? fmt::format(", Acc={:.2f}%", metrics.accuracy * 100.0)
                                                          : std::string());
    };
    callbacks.should_cancel = [state] { return state->should_cancel.load(); };
    callbacks.should_stop_with_checkpoint = [state] { return state->stop_with_checkpoint.load(); };
    callbacks.on_checkpoint = [this, &job_id](const std::filesystem::path& checkpoint, int epoch, int next_batch) {
        Call(&JobCallbacks::checkpoint, job_id, checkpoint, epoch, next_batch);
    };
    callbacks.should_pause = [state] { return state->is_paused.load(); };

    auto result = cyxwiz::RunGraphTrainingJob(request, callbacks);
    if (const auto& ran = result.metrics; state->current_metrics.current_epoch == 0 && !ran.loss_history.empty()) {
        // It went on from a checkpoint and finished no epoch of its own: the last one is the checkpoint's
        state->current_metrics.current_epoch = ran.last_executed_epoch;
        state->current_metrics.loss = ran.loss_history.back();
        if (!ran.accuracy_history.empty()) state->current_metrics.accuracy = ran.accuracy_history.back();
        report_left_out = true;
    }
    if (report_left_out) ReportProgress(job_id, state);
    {
        std::lock_guard<std::mutex> lock(state->model_mutex);
        state->run_timing = result.timing;
        state->failure = result.failure;
    }
    if (result.cancelled) {
        // Keep the partial model so the job's weights so far can be saved.
        std::lock_guard<std::mutex> lock(state->model_mutex);
        state->model = std::move(result.model);
        spdlog::info("Training cancelled for job: {}", job_id);
        return false;
    }
    if (!result.ok) {
        throw std::runtime_error(result.error);
    }
    {
        std::lock_guard<std::mutex> lock(state->model_mutex);
        state->model = std::move(result.model);
    }
    spdlog::info("Training completed successfully for job: {}", job_id);
    return true;
}

std::optional<cyxwiz::GraphTrainingJobTiming> JobExecutor::GetJobRunTiming(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    const auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) return std::nullopt;
    std::lock_guard<std::mutex> model_lock(it->second->model_mutex);
    return it->second->run_timing;
}

cyxwiz::TrainingFailureKind JobExecutor::GetJobFailure(const std::string& job_id) {
    std::lock_guard<std::mutex> lock(jobs_mutex_);
    const auto it = active_jobs_.find(job_id);
    if (it == active_jobs_.end()) return cyxwiz::TrainingFailureKind::None;
    std::lock_guard<std::mutex> model_lock(it->second->model_mutex);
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
