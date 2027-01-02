#include "job_program.h"

#include "job_pipe.h"
#include "node_data_dir.h"
#include "core/path_text.h"
#include "core/utf8_text.h"

#include <nlohmann/json.hpp>
#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

namespace cyxwiz::servernode {

namespace {

using std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr const char* kNoMemoryLeft = "this node had no memory left for the program that trained this job";

// Its text goes into messages and lists, which take UTF-8 only, and to people
std::string Readable(const std::string& text) {
    constexpr std::size_t kMost = 4000;
    const auto json = nlohmann::json(text.substr(0, kMost)).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    auto readable = nlohmann::json::parse(json).get<std::string>();
    std::replace_if(readable.begin(), readable.end(),
                    [](unsigned char c) { return (c < 0x20 && c != '\n' && c != '\t') || c == 0x7F; }, ' ');
    return readable;
}

bool IsSha256(const std::string& text) {
    return text.size() == 64 && std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isxdigit(c); });
}

}  // namespace

bool JobMayKnow(std::string_view variable) {
    std::string name(variable);
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    for (const char* secret : {"KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"}) {
        if (name.find(secret) != std::string::npos) return false;
    }
    constexpr std::string_view kNames[] = {
        // The system and its folders
        "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "OS", "NUMBER_OF_PROCESSORS", "TEMP", "TMP",
        "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "ALLUSERSPROFILE", "PROGRAMFILES",
        "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "LANG", "TZ", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
        "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        // The Engine's runtime, and what turns parts of it on or off
        "CYXWIZ_ACTIVE_RUNTIME_ROOT", "CYXWIZ_ARRAYFIRE_DIR", "CYXWIZ_BASE_PACK_ID", "CYXWIZ_DEVICE_INDEX",
        "CYXWIZ_LSTM_AF_BACKWARD_EVAL_INTERVAL", "CYXWIZ_PROFILE_STAGE_SYNC"};
    constexpr std::string_view kBeginnings[] = {
        "PROCESSOR_", "LC_", "AF_", "CUDA", "OCL_", "OPENCL_", "GPU_", "HSA_", "ROCR_", "HIP_", "ONEAPI_", "SYCL_", "UR_",
        "ZE_", "ZES_", "IGC_", "RUSTICL_", "POCL_", "MESA_",
        "MKL_", "OMP_", "GOMP_", "KMP_", "OPENBLAS_", "TBB_", "CYXWIZ_RUNTIME_", "CYXWIZ_ENABLE_", "CYXWIZ_DISABLE_"};
    return std::find(std::begin(kNames), std::end(kNames), name) != std::end(kNames) ||
           std::any_of(std::begin(kBeginnings), std::end(kBeginnings),
                       [&](std::string_view beginning) { return name.starts_with(beginning); });
}

std::string JobWords::Wrong(const nodejob::FromJob& said, bool told_to_stop) {
    using Said = nodejob::FromJob;
    const auto next = [this](At from, At to) -> std::string {
        if (at_ != from) return "it said something out of its turn";
        at_ = to;
        return {};
    };
    const auto training = [&] { return next(At::Training, At::Training); };
    switch (said.said_case()) {
        case Said::kReady: return next(At::Start, At::Ready);
        case Said::kRouteActive: {
            const auto wrong = next(At::Ready, At::Device);
            had_device_ = had_device_ || wrong.empty();
            return wrong;
        }
        case Said::kMemoryNeeded:
            return std::exchange(memory_asked_, true) ? "it asked twice for memory" : next(At::Device, At::Device);
        case Said::kStarted: {
            const auto& started = said.started();
            if (started.epochs() < 1 || started.batch_size() < 1) return "it trains no epochs or no samples";
            epochs_ = started.epochs();
            return next(At::Device, At::Training);
        }
        case Said::kBatch: {
            const auto& batch = said.batch();
            if (const auto wrong = training(); !wrong.empty()) return wrong;
            if (batch.epoch() < std::max(1, epoch_) || batch.epoch() > epochs_ || batch.batch() < 1 || batch.batches() < 0 ||
                (batch.epoch() == epoch_ && batch.batch() <= batch_)) {
                return "it is in a batch that cannot be";
            }
            epoch_ = batch.epoch();
            batch_ = batch.batch();
            return {};
        }
        case Said::kEpoch: {
            const auto& epoch = said.epoch();
            if (const auto wrong = training(); !wrong.empty()) return wrong;
            if (epoch.epoch() <= epochs_done_ || epoch.epoch() > epochs_) return "it finished an epoch that cannot be";
            if (!std::isfinite(epoch.loss()) || !std::isfinite(epoch.accuracy()) ||
                !std::isfinite(epoch.validation_loss()) || !std::isfinite(epoch.validation_accuracy())) {
                return "an epoch came to something that is not a number";
            }
            epochs_done_ = epoch.epoch();
            return {};
        }
        case Said::kCheckpointWritten: {
            const auto& checkpoint = said.checkpoint_written();
            if (const auto wrong = training(); !wrong.empty()) return wrong;
            if (checkpoint.epoch() < 0 || checkpoint.epoch() > epochs_ || checkpoint.next_batch() < 0 ||
                (!checkpoint.model_sha256().empty() && !IsSha256(checkpoint.model_sha256()))) {
                return "it wrote a checkpoint that cannot be";
            }
            return {};
        }
        case Said::kEnded: {
            const auto& ended = said.ended();
            const double most = std::chrono::duration<double>(steady_clock::now() - since_).count() + 1.0;
            const auto a_time = [&](double seconds) { return seconds >= 0.0 && seconds <= most; };
            if (!a_time(ended.prepare_seconds()) || !a_time(ended.train_seconds()) || ended.batches_trained() < 0 ||
                ended.tokens_per_sample() < 0 || ended.samples_trained() < 0 ||
                ended.samples_trained() > std::numeric_limits<std::int64_t>::max() / std::max(1, ended.tokens_per_sample()) ||
                ended.last_epoch() < 0 ||
                !std::isfinite(ended.last_loss()) || !std::isfinite(ended.last_accuracy())) {
                return "its training came to something that cannot be";
            }
            if (at_ == At::Start || at_ == At::Ended) return "it ended out of its turn";
            if (ended.how() != nodejob::Ended::FAILED && ended.failure() != static_cast<int>(TrainingFailureKind::None)) {
                return "it gave a reason to fail, and did not fail";
            }
            switch (ended.how()) {
                case nodejob::Ended::FINISHED:
                    if (at_ != At::Training) return "it finished a training that had not started";
                    break;
                case nodejob::Ended::STOPPED:
                    if (!told_to_stop) return "it stopped without being told to";
                    break;
                case nodejob::Ended::FAILED:
                    if (ended.failure() <= static_cast<int>(TrainingFailureKind::None) ||
                        ended.failure() > static_cast<int>(TrainingFailureKind::Internal)) {
                        return "it failed for no reason the node knows";
                    }
                    break;
                default: return "it ended in a way the node does not know";
            }
            at_ = At::Ended;
            return {};
        }
        case Said::kModelWritten: return model_asked_ ? next(At::Ended, At::Ended) : "nobody asked it for its model";
        case Said::SAID_NOT_SET: break;
    }
    return "it said something the node does not know";
}

std::string WrongWithModelFile(const std::filesystem::path& file) {
    namespace fs = std::filesystem;
    std::error_code ec;
    // The folder itself: one that leads elsewhere is no folder here
    if (fs::symlink_status(file.parent_path(), ec).type() != fs::file_type::directory) return "its folder is not the node's own";
    const auto there = fs::symlink_status(file, ec).type();
    if (there == fs::file_type::not_found) return "it is not there";
    if (there != fs::file_type::regular || fs::hard_link_count(file, ec) != 1 || ec) return "it is not a file of its own";
    return {};
}

JobProgram::JobProgram(const JobProgramStart& how, std::function<JobOrders()> wanted)
    : wanted_(std::move(wanted)), limits_(how.limits) {
    cyxwiz::core::ChildProgramStart start;
    start.program = how.program;
    start.passes_on = JobMayKnow;
    start.pipes = true;
    // Beside the job's data, and gone with them: nobody reads them on a node
    records_ = NodeJobDataDir(how.job_id) / "run";
    start.environment = {{"CYXWIZ_DEBUG_RUN_ROOT", PathText(std::filesystem::absolute(records_))}};
    if (how.hides_cuda) start.environment.emplace_back("CUDA_VISIBLE_DEVICES", "-1");
    if (how.only_cards) start.environment.emplace_back("AF_OPENCL_DEVICE_TYPE", "GPU");

    log_ = NewJobLogFile(how.job_id);
    checkpoints_ = NodeJobCheckpointDir(how.job_id);
    used_.emplace(std::vector{checkpoints_, log_});
    std::error_code ec;
    std::filesystem::create_directories(log_.parent_path(), ec);
    if (ec) spdlog::warn("Job {} trains without a log: {} cannot be made", how.job_id, PathText(log_.parent_path()));
    else start.output_file = log_;
    std::string error;
    try {
        if (how.closed_in) CloseIn(start, how);
        std::lock_guard<std::mutex> lock(core::OwnProgramsChange());
        program_ = cyxwiz::core::ChildProgram::Start(start, error);
        if (program_) counts_as_ours_.emplace(program_->Id());
    } catch (const std::exception& e) {  // it is not closed in, and so it does not start
        error = e.what();
    }
    if (!program_) {
        DeleteRecords();
        throw JobProgramError(TrainingFailureKind::Internal, "this node could not start the program that trains jobs: " + error);
    }
}

JobProgram::~JobProgram() {
    program_->End();
    DeleteRecords();
}

void JobProgram::DeleteRecords() {
    DeleteOfJob(records_);
    std::error_code ec;
    // Only an empty one goes
    std::filesystem::remove(records_.parent_path(), ec);
    std::filesystem::remove(checkpoints_, ec);
}

// Its folders, and nothing else of this computer
void JobProgram::CloseIn(cyxwiz::core::ChildProgramStart& start, const JobProgramStart& how) {
    bounds_ = *how.closed_in;
    auto program = core::OpenProgramToJobs(how.program);  // each time: what was put there since came with rights of its own
    container_.emplace(NodeDataRoot());
    Open(records_.parent_path());
    bool all = true;
    data_ = BytesOfJob(records_.parent_path(), all);
    Open(checkpoints_);
    auto kernels = records_ / "kernels";
    if (how.reservation.empty()) std::filesystem::create_directories(kernels);
    else Open(kernels = NodeKernelDir(how.reservation));

    auto& variables = start.environment;
    for (auto& variable : container_->KeepsItsFilesIn(records_)) variables.push_back(std::move(variable));
    variables.emplace_back("AF_JIT_KERNEL_CACHE_DIRECTORY", PathText(std::filesystem::absolute(kernels)));
    start.closed_in = container_->With(bounds_.memory, std::move(program), !how.on_processor);
}

void JobProgram::Open(const std::filesystem::path& folder) {
    container_->Open(folder);
    writes_in_.push_back(folder);
}

// The bytes that the job has on the disk, but for its data
std::uint64_t JobProgram::ItsFiles() {
    bool all = true;
    std::uint64_t bytes = BytesOfJob(log_, all);
    for (const auto& folder : writes_in_) bytes += BytesOfJob(folder, all);
    // A folder that is just being deleted lets nobody in either, but not each time
    kept_out_ = all ? 0 : kept_out_ + 1;
    return bytes - std::min(bytes, data_);
}

#ifdef __linux__
// The memory that a program has, used or swapped out, but for files
static std::uint64_t MemoryOf(std::uint32_t program) {
    std::ifstream status("/proc/" + std::to_string(program) + "/status");
    std::uint64_t kilobytes = 0;
    for (std::string line; std::getline(status, line);) {
        for (const char* name : {"RssAnon:", "RssShmem:", "VmSwap:"}) {
            if (line.starts_with(name)) kilobytes += std::strtoull(line.c_str() + std::strlen(name), nullptr, 10);
        }
    }
    return kilobytes << 10;
}
#endif

// What the system does not limit for a program that is closed in: its files. And on Linux the memory
// that it made read only after it had filled it.
void JobProgram::LookAtWhatItTakes() {
    const auto now = steady_clock::now();
    if (!container_ || !has_job_ || now < next_look_) return;
    next_look_ = now + 2s;
#ifdef __linux__
    if (MemoryOf(Id()) > bounds_.memory + (64ull << 20)) {  // a stack and its like counts for no limit before
        program_->End();
        throw JobProgramError(BlameForMemory(), kNoMemoryLeft);
    }
#endif
    const auto its_fault = [this](const std::string& why) {
        program_->End();
        for (const auto& folder : writes_in_) DeleteOfJob(folder);  // else they would stay for days
        DeleteOfJob(log_);
        throw JobProgramError(TrainingFailureKind::Crashed, why + ", so the node ended it");
    };
    const auto too_much = fmt::format("this job wrote more than the {} GB that a job may write on this node", bounds_.disk >> 30);
    if (now >= next_count_) {
        if (ItsFiles() > bounds_.disk) its_fault(too_much);
        if (kept_out_ == 3) its_fault("this job kept the node from looking at its files");
        // Many files take a while
        next_count_ = now + std::max<steady_clock::duration>(2s, 20 * (steady_clock::now() - now));
    }
    if (RoomForJobs(NodeDataRoot()) == 0) {
        // What it hid in files without a name comes back with its end
        const auto free = [] {
            std::error_code no_answer;
            const auto disk = LookAtDisk()(NodeDataRoot(), no_answer);
            return no_answer ? 0 : disk.available;
        };
        const auto before = free();
        program_->End();
        const auto after = free();
        if (ItsFiles() + (after - std::min(after, before)) > bounds_.disk) its_fault(too_much);
        had_no_room_ = true;
        throw JobProgramError(TrainingFailureKind::Internal, std::string(kDiskIsFull) + ", so the node ended the job");
    }
}

TrainingFailureKind JobProgram::Blame() const {
    return words_.HadItsDevice() ? TrainingFailureKind::Crashed : TrainingFailureKind::Internal;
}

// Before it had its device nothing of the job took memory yet
TrainingFailureKind JobProgram::BlameForMemory() {
    had_no_room_ = true;
    return words_.HadItsDevice() ? TrainingFailureKind::OutOfMemory : TrainingFailureKind::Internal;
}

void JobProgram::MadeNoSense(const std::string& what) {
    program_->End();
    throw JobProgramError(Blame(), "the program that trained this job made no sense any more (" + what + "), so the node ended it");
}

void JobProgram::BrokeOff() {
    for (int i = 0; i < 500 && program_->Running(); ++i) std::this_thread::sleep_for(10ms);
    if (program_->Running()) MadeNoSense("it stopped talking");
    const int signal = program_->Signal();
    const auto code = static_cast<std::uint32_t>(program_->ExitCode());
    bool no_memory = program_->ExitCode() == kJobExitNoMemory;
#ifdef _WIN32
    no_memory = no_memory || code == 0xC0000017 || code == 0xC000012D;  // no memory, and no room to keep what it had
#else
    no_memory = no_memory || signal == SIGKILL;  // nobody else does that: the system had no memory left
#endif
    if (no_memory) {
        throw JobProgramError(BlameForMemory(), kNoMemoryLeft);
    }
    const auto how = signal != 0 ? fmt::format("signal {}", signal)
                     : code > 255 ? fmt::format("code 0x{:08X}", code)
                                  : fmt::format("code {}", code);
    throw JobProgramError(Blame(), words_.HadItsDevice()
                                       ? "the program that trained this job broke off (" + how + ")"
                                       : "the program that trains jobs broke off on this node before it had begun (" + how + ")");
}

void JobProgram::Tell(const nodejob::ToJob& message) {
    const auto packed = PackedForPipe(message);
    if (packed.size() > kMostToJob) {
        throw JobProgramError(TrainingFailureKind::Refused, "the job is larger than this node takes");
    }
    // It always listens, whatever it does besides
    if (!program_->Write(packed.data(), packed.size(), 30s)) BrokeOff();
}

void JobProgram::PassOnOrders() {
    const auto wanted = wanted_();
    if (wanted == told_) return;
    const auto until = [this](std::chrono::milliseconds limit) {
        const auto then = steady_clock::now() + limit;
        ends_at_ = ends_at_ ? std::min(*ends_at_, then) : then;
    };
    if (wanted.stop && !told_.stop) until(saving_ ? limits_.save : limits_.stop);
    if (wanted.stop_with_checkpoint && !told_.stop_with_checkpoint) until(limits_.save);
    told_ = wanted;
    if (has_job_) TellOrders();
}

void JobProgram::TellOrders() {
    nodejob::ToJob message;
    auto& orders = *message.mutable_orders();
    orders.set_stop(told_.stop);
    orders.set_stop_with_checkpoint(told_.stop_with_checkpoint);
    orders.set_pause(told_.pause);
    Tell(message);
}

void JobProgram::Give(const nodejob::TrainingJob& job) {
    nodejob::ToJob message;
    *message.mutable_job() = job;
    Tell(message);
    has_job_ = true;
    if (told_ != JobOrders{}) TellOrders();
}

void JobProgram::Answer(const AdmissionDecision& decision) {
    PassOnOrders();  // first: it goes on with the answer
    nodejob::ToJob message;
    auto& answer = *message.mutable_answer();
    answer.set_go_on(decision.accepted);
    if (!decision.accepted) {
        answer.set_failure(static_cast<int>(decision.failure));
        answer.set_reason(decision.reason);
    }
    Tell(message);
}

// The next message. False: a whole one has not come yet; ask again soon.
bool JobProgram::Receive(nodejob::FromJob& message) {
    const auto whole = [this] {
        if (came_.size() < kPipeLengthBytes) return false;
        const std::size_t length = PipeLength(came_.data());
        if (length > kMostFromJob) MadeNoSense("a message too long");
        return came_.size() >= kPipeLengthBytes + length;
    };
    if (!whole()) {
        char part[4096];
        const auto read = program_->Read(part, sizeof(part), 50ms);
        if (read < 0) BrokeOff();
        came_.append(part, static_cast<std::size_t>(read));
        if (!whole()) return false;
    }
    const std::size_t length = PipeLength(came_.data());
    if (!message.ParseFromArray(came_.data() + kPipeLengthBytes, static_cast<int>(length))) MadeNoSense("no message");
    came_.erase(0, kPipeLengthBytes + length);
    return true;
}

std::optional<nodejob::FromJob> JobProgram::Hear() {
    nodejob::FromJob said;
    while (true) {
        PassOnOrders();
        LookAtWhatItTakes();
        if (ends_at_ && steady_clock::now() >= *ends_at_) {
            spdlog::warn("The program of a job (process {}) did not stop in its time: the node ends it. Its log: {}", Id(),
                         PathText(log_));
            program_->End();
            return std::nullopt;
        }
        if (Receive(said)) break;
    }
    if (const auto wrong = words_.Wrong(said, told_.stop || told_.stop_with_checkpoint); !wrong.empty()) MadeNoSense(wrong);
    if (said.has_ready() && !said.ready().problem().empty()) {
        program_->End();
        throw JobProgramError(TrainingFailureKind::Internal,
                              "the program that trains jobs cannot do it here: " + Readable(said.ready().problem()));
    }
    if (said.has_ended()) {
        auto& ended = *said.mutable_ended();
        ended.set_error(Readable(ended.error()));
        if (ended.failure() == static_cast<int>(TrainingFailureKind::OutOfMemory)) {
            ended.set_failure(static_cast<int>(BlameForMemory()));
        }
    }
    if (said.has_model_written()) said.mutable_model_written()->set_problem(Readable(said.model_written().problem()));
    return said;
}

bool JobProgram::SaveModel(const std::filesystem::path& file, std::string& problem) {
    if (!words_.AskForModel()) {
        problem = "the job has no model any more";
        return false;
    }
    // Beside its other files: to where the model belongs it does not get
    const auto written = records_ / file.filename();
    std::error_code ec;
    std::filesystem::create_directories(records_, ec);
    saving_ = true;
    if (ends_at_) ends_at_ = steady_clock::now() + limits_.save;
    nodejob::ToJob message;
    message.mutable_save_model()->set_file(PathText(std::filesystem::absolute(written)));
    Tell(message);
    const auto said = Hear();
    // Before the node looks at the file: nobody changes it from here on
    program_->End();
    problem = said ? said->model_written().problem() : "it took too long";
    if (problem.empty()) problem = WrongWithModelFile(written);
    if (!problem.empty()) return false;
    std::filesystem::rename(written, file, ec);
    if (ec) problem = "it cannot be moved to its place (" + core::Utf8(ec.message()) + ")";
    return !ec;
}

}  // namespace cyxwiz::servernode
