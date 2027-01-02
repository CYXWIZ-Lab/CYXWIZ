// job_program.h - the program that trains one job (cyxwiz-node-job), from the node's side:
// it is started for that job, told what the node wants, and ended. A stranger's graph and
// data are open in there, so the node believes nothing it says before it has looked at it.
#pragma once

#include "core/child_process.h"
#include "core/closed_in.h"
#include "core/job_admission.h"
#include "core/own_programs.h"
#include "core/training_failure.h"
#include "node_data_dir.h"
#include "node_job.pb.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::servernode {

// Why a job ended with its program: it did not start, broke off, or made no sense.
struct JobProgramError : std::runtime_error {
    JobProgramError(TrainingFailureKind kind, const std::string& text) : std::runtime_error(text), kind(kind) {}
    TrainingFailureKind kind;
};

// What the node wants of the program now
struct JobOrders {
    bool stop = false;
    bool stop_with_checkpoint = false;
    bool pause = false;
    bool operator==(const JobOrders&) const = default;
};

// How long a program that was told to stop may take until the node ends it. A checkpoint,
// or the model of a stopped job, can be large and the disk slow.
struct JobStopLimits {
    std::chrono::milliseconds stop = std::chrono::minutes(1);
    std::chrono::milliseconds save = std::chrono::minutes(10);
};

// One run of a job's program
struct JobProgramStart {
    std::filesystem::path program;
    std::string job_id;
    std::string reservation;   // its jobs go on with the kernels that earlier ones compiled; empty: none
    bool on_processor = false; // it trains without a card
    bool hides_cuda = false;   // its libraries open no card of NVIDIA
    bool only_cards = false;   // nor a processor through OpenCL
    std::optional<core::JobBounds> closed_in;  // empty: it has all rights of the node
    JobStopLimits limits;
};

// Whether what the program says can be true, by what it said before. One for each run.
class JobWords {
public:
    // What is wrong with what it says next; empty: nothing.
    std::string Wrong(const nodejob::FromJob& said, bool told_to_stop);
    // False: it was asked for its model before
    bool AskForModel() { return !std::exchange(model_asked_, true); }
    // Its device runs: from here on it works on the graph and the data of the job
    bool HadItsDevice() const { return had_device_; }

private:
    enum class At { Start, Ready, Device, Training, Ended };
    At at_ = At::Start;
    bool had_device_ = false;
    bool memory_asked_ = false;
    bool model_asked_ = false;
    int epochs_ = 0;
    int epoch_ = 0, batch_ = 0;  // where it is
    int epochs_done_ = 0;
    std::chrono::steady_clock::time_point since_ = std::chrono::steady_clock::now();
};

// Used by the one thread that started it, which stays until it has ended.
class JobProgram {
public:
    // Throws JobProgramError when it does not start.
    JobProgram(const JobProgramStart& how, std::function<JobOrders()> wanted);
    ~JobProgram();  // ends it
    JobProgram(const JobProgram&) = delete;
    JobProgram& operator=(const JobProgram&) = delete;

    std::uint32_t Id() const { return program_->Id(); }
    bool HadItsDevice() const { return words_.HadItsDevice(); }
    // It ended because memory or the disk was full: that says nothing of its device
    bool HadNoRoom() const { return had_no_room_; }
    const std::filesystem::path& Log() const { return log_; }

    void Give(const nodejob::TrainingJob& job);
    // What it says next, looked at. Passes on what the node wants meanwhile. Empty: it did
    // not stop in its time, and has been ended. Throws JobProgramError when it broke off or
    // made no sense; it has been ended then too.
    std::optional<nodejob::FromJob> Hear();
    // To what it waits for: the answer to memory_needed, or that the node knows of a checkpoint
    void Answer(const AdmissionDecision& decision = {});
    // After `ended`: has it write its model to `file`, and ends it. False with the reason: there
    // is no model to use. Throws as Hear does.
    bool SaveModel(const std::filesystem::path& file, std::string& problem);

private:
    void CloseIn(cyxwiz::core::ChildProgramStart& start, const JobProgramStart& how);
    void Open(const std::filesystem::path& folder);
    void DeleteRecords();
    void LookAtWhatItTakes();
    std::uint64_t ItsFiles();
    void Tell(const nodejob::ToJob& message);
    void PassOnOrders();
    void TellOrders();
    bool Receive(nodejob::FromJob& message);
    [[noreturn]] void BrokeOff();
    [[noreturn]] void MadeNoSense(const std::string& what);
    TrainingFailureKind Blame() const;
    TrainingFailureKind BlameForMemory();

    std::filesystem::path log_;
    std::filesystem::path records_;  // of its run
    std::filesystem::path checkpoints_;
    std::optional<UsedByJob> used_;
    std::optional<core::JobContainer> container_;  // when it is closed in, until its program has ended
    core::JobBounds bounds_;                       // and then only
    std::vector<std::filesystem::path> writes_in_;
    std::uint64_t data_ = 0;                            // the bytes that were sent for the job
    std::chrono::steady_clock::time_point next_look_;   // at the disk
    std::chrono::steady_clock::time_point next_count_;  // of its files, which takes longer
    int kept_out_ = 0;                                  // so often a folder of it did not let the node in
    std::unique_ptr<cyxwiz::core::ChildProgram> program_;
    std::optional<core::OwnProgram> counts_as_ours_;
    std::function<JobOrders()> wanted_;
    JobOrders told_;
    JobStopLimits limits_;
    bool has_job_ = false;
    bool saving_ = false;
    bool had_no_room_ = false;
    std::optional<std::chrono::steady_clock::time_point> ends_at_;  // once it was told to stop
    std::string came_;  // not read yet
    JobWords words_;
};

// Whether the program may know this variable of the node's environment: what its libraries
// and drivers read, and nothing of the owner's or of the node's own.
bool JobMayKnow(std::string_view variable);

// Why the node does not use a model file that the program wrote; empty: it can. It has to be
// a file of its own in the folder the node gave, not a way to another one.
std::string WrongWithModelFile(const std::filesystem::path& file);

}  // namespace cyxwiz::servernode
