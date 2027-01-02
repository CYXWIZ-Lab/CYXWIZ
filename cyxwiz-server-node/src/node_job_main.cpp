// cyxwiz-node-job - trains one job for the node that started it (job_program.h), and ends
// with that node. It hears and says what node_job.proto holds, over its stdin and stdout;
// its log goes to stderr, which is the job's log file. It opens no port, and knows nothing
// of the node's sign-in, its servers or the job's ticket.
#include "job_pipe.h"
#include "node_data_dir.h"
#include "core/log_level.h"
#include "core/checkpoint_manifest.h"
#include "core/compute_path_evidence.h"
#include "core/execution_device_preferences.h"
#include "core/execution_policy.h"
#include "core/graph_training_job.h"
#include "core/model_builder.h"
#include "core/model_memory_estimate.h"
#include "core/path_text.h"
#include "core/route_qualification_snapshot.h"
#include "core/training_benchmark.h"
#include "core/training_checkpoint.h"
#include "node_job.pb.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/engine.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <spdlog/spdlog.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

namespace fs = std::filesystem;
namespace nodejob = cyxwiz::nodejob;
using namespace cyxwiz::servernode;

// At once: a library that still works on a graphics card could hold up an orderly end
[[noreturn]] void Leave(int code) {
    spdlog::default_logger()->flush();
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    std::_Exit(code);
}

// What nobody caught, on any thread
[[noreturn]] void BreakOff() {
    try {
        if (const auto fault = std::current_exception()) std::rethrow_exception(fault);
        spdlog::critical("The program cannot go on");
    } catch (const std::bad_alloc&) {
        Leave(kJobExitNoMemory);
    } catch (const std::exception& e) {
        spdlog::critical("The program cannot go on: {}", e.what());
    } catch (...) {
        spdlog::critical("The program cannot go on: an unknown fault");
    }
    Leave(kJobExitFault);
}

// A fault ends this program without a window that waits for somebody, and without a copy of
// its memory on the disk: that is the data of whoever sent the job.
void EndQuietly() {
    std::set_terminate(BreakOff);
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_error_mode(_OUT_TO_STDERR);
    // When Windows shuts down: after the node, which has it write a checkpoint
    SetProcessShutdownParameters(0x200, SHUTDOWN_NORETRY);
#else
    // 1, too little for a file, is what also keeps a program of the system that collects them from it
    rlimit none{};
    getrlimit(RLIMIT_CORE, &none);
    none.rlim_cur = none.rlim_max = std::min<rlim_t>(none.rlim_max, 1);
    setrlimit(RLIMIT_CORE, &none);
    // A service manager, or the end of the computer, tells every program of the node to end.
    // Only the node hears that: it has this one write a checkpoint, and ends it.
    for (const int asked : {SIGTERM, SIGINT, SIGHUP}) std::signal(asked, SIG_IGN);
#endif
}

// Windows saves power on a program that shows no window: a training took 5 % longer.
void TrainAtFullSpeed() {
#ifdef _WIN32
    PROCESS_POWER_THROTTLING_STATE speed{PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                         PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &speed, sizeof(speed));
#endif
}

// A pipe for this program alone: no library reads or writes there, and no program that one
// starts gets it. `standard` leads to `instead` from now on.
int TakePipe(int standard, int instead) {
#ifdef _WIN32
    const int pipe = _dup(standard);
    if (pipe < 0 || _setmode(pipe, _O_BINARY) < 0 || _dup2(instead, standard) != 0) return -1;
    SetHandleInformation(reinterpret_cast<HANDLE>(_get_osfhandle(pipe)), HANDLE_FLAG_INHERIT, 0);
    SetStdHandle(standard == 0 ? STD_INPUT_HANDLE : STD_OUTPUT_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(standard)));
#else
    const int pipe = fcntl(standard, F_DUPFD_CLOEXEC, 3);
    if (pipe < 0 || dup2(instead, standard) < 0) return -1;
#endif
    return pipe;
}

// The node, as this program knows it
class Node {
public:
    bool Connect() {
#ifdef _WIN32
        const int nothing = _open("NUL", _O_RDONLY);
#else
        const int nothing = open("/dev/null", O_RDONLY | O_CLOEXEC);
#endif
        hear_ = TakePipe(0, nothing);
        say_ = TakePipe(1, 2);
        if (nothing < 0 || hear_ < 0 || say_ < 0) return false;
        std::thread([this] { Listen(); }).detach();  // as long as the program
        return true;
    }

    void Say(const nodejob::FromJob& message) const {
        const auto packed = PackedForPipe(message);
        for (std::size_t done = 0; done < packed.size();) {
            const auto wrote = Write(packed.data() + done, packed.size() - done);
            if (wrote <= 0) Leave(0);  // the node is gone
            done += static_cast<std::size_t>(wrote);
        }
    }

    // What it says next, besides its orders
    nodejob::ToJob Wait(nodejob::ToJob::SaidCase expected) {
        std::unique_lock<std::mutex> lock(mutex_);
        came_.wait(lock, [this] { return !said_.empty(); });
        auto message = std::move(said_.front());
        said_.pop_front();
        if (message.said_case() != expected) throw std::logic_error("the node said something out of its turn");
        return message;
    }

    std::atomic<bool> stop{false};
    std::atomic<bool> stop_with_checkpoint{false};
    std::atomic<bool> pause{false};

private:
#ifdef _WIN32
    int Write(const char* data, std::size_t size) const {
        return _write(say_, data, static_cast<unsigned>(std::min<std::size_t>(size, 1 << 20)));
    }
    int ReadSome(char* data, std::size_t size) const {
        return _read(hear_, data, static_cast<unsigned>(std::min<std::size_t>(size, 1 << 20)));
    }
#else
    ssize_t Write(const char* data, std::size_t size) const {
        ssize_t wrote = 0;
        while ((wrote = write(say_, data, size)) < 0 && errno == EINTR) {
        }
        return wrote;
    }
    ssize_t ReadSome(char* data, std::size_t size) const {
        ssize_t got = 0;
        while ((got = read(hear_, data, size)) < 0 && errno == EINTR) {
        }
        return got;
    }
#endif

    // The node went away: without it there is nobody to train for
    void Read(char* data, std::size_t size) const {
        for (std::size_t done = 0; done < size;) {
            const auto got = ReadSome(data + done, size - done);
            if (got <= 0) Leave(0);
            done += static_cast<std::size_t>(got);
        }
    }

    [[noreturn]] void Listen() {
        while (true) {
            char length[kPipeLengthBytes];
            Read(length, sizeof(length));
            if (PipeLength(length) > kMostToJob) throw std::length_error("a message of the node is too long");
            std::string packed(PipeLength(length), '\0');
            Read(packed.data(), packed.size());
            nodejob::ToJob message;
            if (!message.ParseFromString(packed)) throw std::runtime_error("a message of the node cannot be read");
            if (message.has_orders()) {
                stop = message.orders().stop();
                stop_with_checkpoint = message.orders().stop_with_checkpoint();
                pause = message.orders().pause();
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                said_.push_back(std::move(message));
            }
            came_.notify_one();
        }
    }

    int hear_ = -1;
    int say_ = -1;
    std::mutex mutex_;
    std::condition_variable came_;
    std::deque<nodejob::ToJob> said_;
};

// The system words its errors in its code page, where it has one
std::string Utf8(const std::string& text) {
    return cyxwiz::IsUtf8(text) ? text : cyxwiz::PathText(cyxwiz::PathFromText(text));
}

struct Refusal : std::runtime_error {
    Refusal(cyxwiz::TrainingFailureKind kind, const std::string& why) : std::runtime_error(why), kind(kind) {}
    cyxwiz::TrainingFailureKind kind;
};

// The device the node chose, as its own check knows it
void UseDeviceOfNode(const nodejob::TrainingJob& job) {
    if (job.has_execution_policy()) {
        cyxwiz::SetSessionExecutionPolicy(static_cast<cyxwiz::ExecutionPolicy>(job.execution_policy()));
    }
    cyxwiz::RouteQualificationSnapshot verified;
    std::string error;
    if (!job.verified_routes_json().empty()) {
        if (cyxwiz::ParseRouteQualificationSnapshotJson(job.verified_routes_json(), verified, error)) {
            cyxwiz::InstallRouteQualificationSnapshot(verified);
        } else {
            spdlog::warn("What the node's device check found cannot be read: {}", error);
        }
    }
    if (!job.has_route()) return;

    const auto type = static_cast<cyxwiz::DeviceType>(job.route().device_type());
    const int id = job.route().device_id();
    cyxwiz::CommitExecutionDeviceSelectionState({type, id, job.route().physical_fingerprint()});
    // A provider whose check failed on a graphics card is left out there, as in the node
    if (std::any_of(verified.routes.begin(), verified.routes.end(), [&](const auto& route) {
            return route.type == type && route.device_id == id && !route.compute_paths.empty();
        })) {
        const auto applied = cyxwiz::ApplyComputePathEvidence(verified, cyxwiz::Device::GetAvailableDevices());
        if (!applied.entries.empty()) spdlog::info("{}", applied.OutcomeLine());
    }
    const auto activation = cyxwiz::Device(type, id).ActivateExact(false);
    if (!activation.success) {
        // No memory left on it is told apart: the next job can find some
        const bool full = cyxwiz::ClassifyTrainingFailure(activation.message) == cyxwiz::TrainingFailureKind::OutOfMemory;
        throw Refusal(full ? cyxwiz::TrainingFailureKind::OutOfMemory : cyxwiz::TrainingFailureKind::DeviceError,
                      "the node's compute route could not be activated: " + activation.message);
    }
}

// Whether the job goes on from a checkpoint in its folder. One that an older Engine wrote
// (runtime schema 1) cannot continue it exactly (TOFIX242 2.6b): the job starts fresh, and
// the folder is kept aside as older-<name> so the new run's checkpoints are the ones found
// after the next restart.
bool HasCheckpointToGoOnFrom(const fs::path& folder) {
    while (const auto latest = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::LatestResume)) {
        std::string error;
        const auto view = cyxwiz::OpenCheckpoint(*latest, error);
        if (view && view->Summary().can_resume) {
            spdlog::info("Resuming from {}", cyxwiz::PathText(*latest));
            return true;
        }
        const std::string why = view ? view->Summary().resume_refusal : error;
        // Left in place it would stay the newest, and the fresh run would
        // train beside it: a folder that cannot be moved fails the job.
        fs::path aside;
        if (!cyxwiz::SetCheckpointAside(*latest, aside, error)) {
            throw Refusal(cyxwiz::TrainingFailureKind::Refused,
                          "the checkpoint " + cyxwiz::PathText(*latest) + " cannot continue the job (" + why +
                              ") and cannot be set aside: " + error);
        }
        spdlog::warn("The checkpoint {} cannot continue the job: {}; it is kept as {}", cyxwiz::PathText(*latest), why,
                     cyxwiz::PathText(aside.filename()));
    }
    spdlog::info("No checkpoint to continue; the job starts fresh");
    return false;
}

std::string ModelSha256(const fs::path& checkpoint) {
    std::string error;
    if (const auto manifest = cyxwiz::LoadCheckpointManifestV2(checkpoint, error)) {
        for (const auto& payload : manifest->payloads) {
            if (payload.kind == cyxwiz::CheckpointPayloadKind::ModelParameters) return payload.sha256;
        }
    }
    return {};
}

cyxwiz::GraphTrainingJobResult Train(Node& node, const nodejob::TrainingJob& job) {
    UseDeviceOfNode(job);
    nodejob::FromJob active;
    active.mutable_route_active();
    node.Say(active);

    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = job.graph_json();
    for (const auto& file : job.data_files()) request.dataset_files[file.dataset_name()] = file.path();
    request.epochs_override = job.epochs();
    request.batch_size_override = job.batch_size();
    request.resume_checkpoint_root = cyxwiz::PathFromText(job.checkpoint_folder());
    request.resume_checkpoint_every_steps = job.checkpoint_every_steps();
    if (HasCheckpointToGoOnFrom(request.resume_checkpoint_root)) request.resume_from = "latest";

    cyxwiz::GraphTrainingJobCallbacks callbacks;
    callbacks.admit = [&](const cyxwiz::TrainingConfiguration& training) {
        const cyxwiz::QuietModelBuildScope quiet;  // the log tells of the model once, when it is built to train
        cyxwiz::AdmissionDecision decision;
        const auto memory = cyxwiz::EstimateTrainingMemory(training);
        if (!memory.available) {
            spdlog::info("The job's memory cannot be counted before it runs: {}", memory.unavailable_reason);
            return decision;
        }
        for (const auto& left_out : memory.not_counted) spdlog::info("The job's memory is counted without {}", left_out);
        nodejob::FromJob needed;
        needed.mutable_memory_needed()->set_bytes_needed(memory.total_bytes);
        node.Say(needed);
        const auto said = node.Wait(nodejob::ToJob::kAnswer);
        decision.accepted = said.answer().go_on();
        decision.failure = static_cast<cyxwiz::TrainingFailureKind>(said.answer().failure());
        decision.reason = said.answer().reason();
        return decision;
    };
    callbacks.on_start = [&](int epochs, int batch_size) {
        nodejob::FromJob started;
        started.mutable_started()->set_epochs(epochs);
        started.mutable_started()->set_batch_size(batch_size);
        node.Say(started);
    };
    callbacks.on_batch = [&](int epoch, int batch, int batches, float, float) {
        nodejob::FromJob done;
        done.mutable_batch()->set_epoch(epoch);
        done.mutable_batch()->set_batch(batch);
        done.mutable_batch()->set_batches(batches);
        node.Say(done);
    };
    callbacks.on_epoch = [&](int epoch, float loss, float accuracy, float validation_loss, float validation_accuracy, float) {
        nodejob::FromJob message;
        auto& done = *message.mutable_epoch();
        done.set_epoch(epoch);
        if (std::isfinite(loss)) done.set_loss(loss);
        done.set_accuracy(std::isfinite(accuracy) ? accuracy : -1.0f);
        if (std::isfinite(validation_loss)) done.set_validation_loss(validation_loss);
        if (std::isfinite(validation_accuracy) && validation_accuracy >= 0.0f) {
            done.set_validation_accuracy(validation_accuracy);
        }
        node.Say(message);
    };
    callbacks.on_checkpoint = [&](const fs::path& checkpoint, int epoch, int next_batch) {
        nodejob::FromJob message;
        auto& written = *message.mutable_checkpoint_written();
        written.set_epoch(epoch);
        written.set_next_batch(next_batch);
        written.set_model_sha256(ModelSha256(checkpoint));
        node.Say(message);
        node.Wait(nodejob::ToJob::kAnswer);
    };
    callbacks.should_cancel = [&] { return node.stop.load(); };
    callbacks.should_stop_with_checkpoint = [&] { return node.stop_with_checkpoint.load(); };
    callbacks.should_pause = [&] { return node.pause.load(); };
    return cyxwiz::RunGraphTrainingJob(request, callbacks);
}

// One step of the standard training test, on the device the node named
cyxwiz::GraphTrainingJobResult TrainToTry(Node& node, const nodejob::TrainingJob& job) {
    UseDeviceOfNode(job);
    nodejob::FromJob active;
    active.mutable_route_active();
    node.Say(active);

    cyxwiz::TrainingBenchmarkOptions options;
    options.warmup_steps = 0;
    options.measured_steps = 1;
    options.work_dir = cyxwiz::servernode::FolderInVariable("CYXWIZ_DEBUG_RUN_ROOT");  // for this program alone
    options.should_cancel = [&] { return node.stop.load(); };
    const auto trained = cyxwiz::RunTrainingBenchmark(options);
    cyxwiz::GraphTrainingJobResult result;
    result.ok = trained.ok;
    result.cancelled = !trained.ok && node.stop;
    result.error = trained.error;
    result.failure = trained.failure;
    const auto asked = cyxwiz::ExecutionDeviceSelectionBackendName(static_cast<cyxwiz::DeviceType>(job.route().device_type()));
    if (trained.ok && (trained.backend != asked || trained.device_id != job.route().device_id())) {
        result.ok = false;
        result.error = fmt::format("it trained on {}:{} instead", trained.backend, trained.device_id);
    }
    if (result.ok) {
        nodejob::FromJob started;
        started.mutable_started()->set_epochs(1);
        started.mutable_started()->set_batch_size(trained.batch_size);
        node.Say(started);
    }
    return result;
}

nodejob::FromJob HowItEnded(const cyxwiz::GraphTrainingJobResult& result) {
    nodejob::FromJob message;
    auto& ended = *message.mutable_ended();
    ended.set_how(result.cancelled ? nodejob::Ended::STOPPED : result.ok ? nodejob::Ended::FINISHED : nodejob::Ended::FAILED);
    if (ended.how() == nodejob::Ended::FAILED) {
        const auto failure = result.failure == cyxwiz::TrainingFailureKind::None ? cyxwiz::TrainingFailureKind::Internal
                                                                                : result.failure;
        ended.set_failure(static_cast<int>(failure));
        ended.set_error(Utf8(result.error).substr(0, kMostFromJob / 2));
        spdlog::error("The training failed: {}", result.error);
    }
    ended.set_prepare_seconds(result.timing.prepare_seconds);
    ended.set_train_seconds(result.timing.train_seconds);
    ended.set_batches_trained(result.timing.batches_trained);
    ended.set_samples_trained(result.timing.samples_trained);
    ended.set_tokens_per_sample(result.timing.tokens_per_sample);
    const auto& ran = result.metrics;
    if (!ran.loss_history.empty() && std::isfinite(ran.loss_history.back())) {
        ended.set_last_epoch(ran.last_executed_epoch);
        ended.set_last_loss(ran.loss_history.back());
        if (!ran.accuracy_history.empty() && std::isfinite(ran.accuracy_history.back())) {
            ended.set_last_accuracy(ran.accuracy_history.back());
        }
    }
    return message;
}

// The weights, one tensor after the other. Why there is no such file; empty: there is.
std::string WriteModel(cyxwiz::IExecutableModel& model, const fs::path& file) {
    std::ofstream out(file, std::ios::binary);
    const auto write = [&out](const void* data, std::size_t bytes) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    };
    const auto number = [&write](auto value) { write(&value, sizeof(value)); };
    try {
        if (!out) return WhyNotWritten();
        auto parameters = model.GetParameters();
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
            if (bytes > 0 && !data) return "the weights " + name + " could not be read from the device";
            write(data, bytes);
            if (!out) return WhyNotWritten();
            tensor = cyxwiz::Tensor();  // the copy that was read from the device
        }
        out.close();
        return out ? std::string() : WhyNotWritten();
    } catch (const std::exception& e) {
        return e.what();
    }
}

// Why no job can train here; empty: one can
std::string WhatIsWrongHere() {
    try {
        if (!cyxwiz::Initialize()) return "the node's compute library could not start";
        // The node made this folder for it; a disk of the network is out of its reach
        const auto file = cyxwiz::servernode::FolderInVariable("CYXWIZ_DEBUG_RUN_ROOT") / "tried";
        std::error_code ec;
        fs::create_directories(file.parent_path(), ec);
        std::string word;
        std::ofstream(file) << "tried";
        std::ifstream(file) >> word;
        fs::remove(file, ec);
        return word == "tried" ? std::string() : "it cannot use the folder " + cyxwiz::PathText(file.parent_path());
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace

int main() {
    EndQuietly();
    TrainAtFullSpeed();
    const auto log = std::make_shared<spdlog::logger>("cyxwiz", std::make_shared<spdlog::sinks::stderr_sink_mt>());
    log->flush_on(spdlog::level::info);
    spdlog::set_default_logger(log);
    cyxwiz::UseHostLogger(log);

    static Node node;
    if (!node.Connect()) {
        spdlog::critical("Only the CyxWiz Server Node starts this program");
        return kJobExitFault;
    }
    nodejob::FromJob ready;
    ready.mutable_ready()->set_problem(Utf8(WhatIsWrongHere()));
    node.Say(ready);
    const auto said = node.Wait(nodejob::ToJob::kJob);
    const auto level = core::ParseLogLevel(said.job().log_level()).value_or(spdlog::level::info);

    cyxwiz::GraphTrainingJobResult result;
    try {
        spdlog::set_level(level);
        result = said.job().is_trial() ? TrainToTry(node, said.job()) : Train(node, said.job());
    } catch (const std::bad_alloc&) {
        result.failure = cyxwiz::TrainingFailureKind::OutOfMemory;
        result.error = "this node has no memory left for the job";
    } catch (const Refusal& refusal) {
        result.failure = refusal.kind;
        result.error = refusal.what();
    } catch (const std::exception& e) {
        result.error = e.what();
    }
    node.Say(HowItEnded(result));

    // The node ends this program when it needs no model of it, or has it
    while (true) {
        const auto asked = node.Wait(nodejob::ToJob::kSaveModel);
        nodejob::FromJob written;
        written.mutable_model_written()->set_problem(
            result.model ? Utf8(WriteModel(*result.model, cyxwiz::PathFromText(asked.save_model().file())))
                         : "the job has no model");
        node.Say(written);
    }
}
