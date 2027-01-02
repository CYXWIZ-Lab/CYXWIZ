#include "machine_account.h"

#include "core/jwt_expiry.h"
#include "core/lent_devices.h"
#include "core/node_devices.h"
#include "core/processor.h"
#include "core/utf8_text.h"
#include "node_client.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <ctime>
#include <random>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace cyxwiz::servernode {

namespace {

std::string ComputerName() {
#ifdef _WIN32
    wchar_t wide[256] = {};
    DWORD size = 256;
    char name[1024] = {};
    if (!GetComputerNameExW(ComputerNameDnsHostname, wide, &size) ||
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, name, sizeof(name), nullptr, nullptr) == 0) {
        name[0] = '\0';
    }
#else
    char name[256] = {};
    if (gethostname(name, sizeof(name) - 1) != 0) name[0] = '\0';
#endif
    return name[0] ? core::Utf8(name) : "CyxWiz node";
}

constexpr const char* kSystem =
#ifdef _WIN32
    "Windows";
#elif defined(__APPLE__)
    "macOS";
#else
    "Linux";
#endif

// The node may be ending, and Windows gives it 5 seconds when the user signs out
constexpr auth::Limit kGoodbye = std::chrono::seconds(3);

std::string NewMachineId() {
    std::random_device random;
    char id[32];
    std::snprintf(id, sizeof(id), "machine-%08x%08x", static_cast<unsigned>(random()), static_cast<unsigned>(random()));
    return id;
}

}  // namespace

MachineAccount::MachineAccount(NodeClient& node, core::NodeMemoryFile& memory, std::string name,
                               FindDevices find_devices, std::chrono::milliseconds interval)
    : node_(node)
    , memory_(memory)
    , name_(name.empty() ? ComputerName() : std::move(name))
    , find_devices_(std::move(find_devices))
    , interval_(interval) {}

void MachineAccount::Start() {
    if (!thread_.joinable()) thread_ = std::thread([this] { Run(); });
}

void MachineAccount::Stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        over_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool MachineAccount::Known() const {
    const auto memory = memory_.Get();
    return !memory.sign_in.empty() && !memory.machine_key.empty() &&
           memory.machine_account == cyxwiz::JwtSubject(memory.sign_in);
}

std::string MachineAccount::Problem() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return problem_;
}

void MachineAccount::Run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!over_) {
        lock.unlock();
        Round();
        lock.lock();
        // Looks for news every second: a sign-in, a change of what is lent, the central server
        wake_.wait_for(lock, std::min<std::chrono::milliseconds>(interval_, std::chrono::seconds(1)), [this] { return over_; });
    }
    lock.unlock();
    std::lock_guard<std::mutex> round(round_mutex_);
    // The goodbye. A service that does not answer must not hold up the end of the node
    const auto memory = memory_.Get();
    if (!answers_ || memory.machine_key.empty()) return;
    if (memory.machine_account != cyxwiz::JwtSubject(memory.sign_in)) {
        Leave(memory);  // now: at another server the next start knows nothing of it
    } else if (said_online_) {
        auth::BeatMachine(node_.AuthApiUrl(), memory.machine_id, memory.machine_key, false, kGoodbye);
    }
}

void MachineAccount::Round() {
    std::lock_guard<std::mutex> round(round_mutex_);
    auto memory = memory_.Get();
    if (Clock::now() < next_try_ && memory == failed_with_) return;

    bool done = true;
    if (!memory.machine_key.empty() && memory.machine_account != cyxwiz::JwtSubject(memory.sign_in)) {
        done = Leave(memory);
    } else if (memory.sign_in.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        problem_.clear();
    } else if (memory.machine_key.empty()) {
        if (node_.NeedsSignIn()) return;  // this one would be refused here too
        done = Register(memory);
    } else {
        done = KeepUpToDate(memory);
    }
    if (!done) {
        next_try_ = Clock::now() + interval_;
        failed_with_ = memory;
    }
}

auth::ServiceAnswer MachineAccount::AskForCode() {
    auto memory = memory_.Get();
    GiveId(memory);
    return auth::AskForCode(node_.AuthApiUrl(), memory.machine_id, Describe(memory));
}

auth::ServiceAnswer MachineAccount::Collect(const std::string& code_secret, const TakeSignIn& take) {
    std::lock_guard<std::mutex> round(round_mutex_);
    const auto answer = auth::CollectByCode(node_.AuthApiUrl(), code_secret);
    if (answer.machine_key.empty()) return answer;

    // The next round says anew what it lends, and whether others can have it
    sent_ = nullptr;
    said_online_ = false;
    next_beat_ = next_try_ = {};
    refused_id_.clear();
    const auto before = memory_.Get();
    const auto account = cyxwiz::JwtSubject(answer.token);
    if (!take(answer)) {
        // The node can be signed in to this very account by now. It has the
        // machine once, and the key from before counts no more.
        bool same = false;
        memory_.Change([&](core::NodeMemory& now) {
            same = cyxwiz::JwtSubject(now.sign_in) == account;
            if (!same) return;
            now.machine_id = answer.machine_id;
            now.machine_key = answer.machine_key;
            now.machine_account = account;
        });
        if (same) return answer;
        const auto gone = auth::RemoveMachine(node_.AuthApiUrl(), answer.token, answer.machine_id);
        if (!gone.Done()) {
            spdlog::warn("The account that allowed this machine still lists it as {} ({}). Remove it there on the website.",
                         answer.machine_id, gone.error);
        }
        return answer;
    }
    if (!before.machine_key.empty() && before.machine_account != account && !Leave(before)) {
        spdlog::warn("The account this machine was in still lists it as {}. Remove it there on the website.",
                     before.machine_id);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    problem_.clear();
    return answer;
}

void MachineAccount::GiveId(core::NodeMemory& memory) {
    if (!memory.machine_id.empty()) return;
    memory_.Change([&](core::NodeMemory& now) {
        if (now.machine_id.empty()) now.machine_id = now.node_id.empty() ? NewMachineId() : now.node_id;
        memory.machine_id = now.machine_id;
    });
}

bool MachineAccount::Register(core::NodeMemory& memory) {
    GiveId(memory);
    const auto machine = Describe(memory);
    const auto answer = auth::RegisterMachine(node_.AuthApiUrl(), memory.sign_in, memory.machine_id, machine);
    NoteAnswer(answer);
    NoteProblem(answer);
    if (!answer.Done()) return false;

    // Also when the owner signed out meanwhile: the next round then removes it again
    memory_.Change([&](core::NodeMemory& now) {
        now.machine_id = answer.machine_id;
        now.machine_key = answer.machine_key;
        now.machine_account = cyxwiz::JwtSubject(memory.sign_in);
    });
    sent_ = machine;
    next_beat_ = {};
    refused_id_.clear();
    // From here on a sign-in that ends with this machine: the owner's own would
    // still count for whoever has this file after the machine was removed
    if (const auto own = auth::RenewByKey(node_.AuthApiUrl(), answer.machine_key); own.Done()) {
        node_.SignInRenewed(memory.sign_in, own.token);
    }
    spdlog::info("This machine is on your account's Devices page now, as {}", name_);
    return true;
}

// Its owner signed out, or another account signed in: the account it was in
// lists it no more.
bool MachineAccount::Leave(const core::NodeMemory& memory) {
    const auto end = Clock::now() + kGoodbye;
    auto answer = auth::RenewByKey(node_.AuthApiUrl(), memory.machine_key, kGoodbye);
    if (answer.Done()) {
        const auto left = std::chrono::duration_cast<auth::Limit>(end - Clock::now());
        answer = auth::RemoveMachine(node_.AuthApiUrl(), answer.token, answer.machine_id, std::max(left, auth::Limit(500)));
    }
    NoteAnswer(answer);
    // Refused, or not found: it is not listed, or this key can change nothing about it
    if (!answer.Done() && !answer.Refused() && !(answer.in_its_words && answer.http_status == 404)) {
        if (!memory.sign_in.empty()) NoteProblem(answer);  // the next account waits for it
        return false;
    }
    memory_.Change([&](core::NodeMemory& now) {
        if (now.machine_key != memory.machine_key) return;
        now.machine_id.clear();
        now.machine_key.clear();
        now.machine_account.clear();
    });
    said_online_ = false;
    spdlog::info("This machine left the account it was in");
    return true;
}

bool MachineAccount::KeepUpToDate(core::NodeMemory& memory) {
    const auto& service = node_.AuthApiUrl();

    // Under the central server's id, so that both name the machine alike
    if (!memory.node_id.empty() && memory.node_id != memory.machine_id &&
        (memory.node_id != refused_id_ || Clock::now() >= ask_again_)) {
        const auto answer = auth::RenameMachine(service, memory.machine_id, memory.machine_key, memory.node_id);
        if (answer.Done()) {
            memory_.Change([&](core::NodeMemory& now) {
                if (now.machine_key == memory.machine_key) now.machine_id = memory.node_id;
            });
            memory.machine_id = memory.node_id;
        } else if (answer.http_status == 409 || answer.http_status == 400) {
            if (refused_id_ != memory.node_id) {
                spdlog::warn("Your account lists this machine as {}, not as {}: {}", memory.machine_id, memory.node_id,
                             answer.error);
            }
            refused_id_ = memory.node_id;
            ask_again_ = Clock::now() + 10 * interval_;
        } else {
            return Failed(answer, memory);
        }
    }

    const bool online = node_.OffersJobs();
    if (online != said_online_ || Clock::now() >= next_beat_) {
        const auto answer = auth::BeatMachine(service, memory.machine_id, memory.machine_key, online);
        if (!answer.Done()) return Failed(answer, memory);
        said_online_ = online;
        next_beat_ = Clock::now() + interval_;
        NoteAnswer(answer);
    }

    if (const auto machine = Describe(memory); machine != sent_) {
        const auto answer = auth::UpdateMachine(service, memory.machine_id, memory.machine_key, machine);
        if (!answer.Done()) return Failed(answer, memory);
        sent_ = machine;
        NoteAnswer(answer);
    }
    return true;
}

bool MachineAccount::Failed(const auth::ServiceAnswer& answer, const core::NodeMemory& memory) {
    if (answer.http_status != 401 && answer.http_status != 404) {
        NoteAnswer(answer);
        return false;
    }
    // It knows no machine of this id and key. By the key alone it says whether
    // the machine was removed, or what its id is after an answer that got lost.
    const auto known = auth::RenewByKey(node_.AuthApiUrl(), memory.machine_key);
    if (known.Refused()) {
        said_online_ = false;
        node_.SignInEnded(memory.sign_in, known.error);
        return true;
    }
    if (known.Done() && known.machine_id != memory.machine_id) {
        memory_.Change([&](core::NodeMemory& now) {
            if (now.machine_key == memory.machine_key) now.machine_id = known.machine_id;
        });
        return true;
    }
    NoteAnswer(known.Done() ? answer : known);
    return false;
}

void MachineAccount::NoteAnswer(const auth::ServiceAnswer& answer) {
    answers_ = answer.http_status != 0;
    if (answer.Done()) {
        said_.Over();
    } else if (said_.Say(answer.error, static_cast<std::int64_t>(std::time(nullptr)))) {
        spdlog::warn("The accounts service at {} {}: {}. The node tries again by itself.", node_.AuthApiUrl(),
                     answers_ ? "said no" : "does not answer", answer.error);
    }
}

void MachineAccount::NoteProblem(const auth::ServiceAnswer& answer) {
    std::string problem;
    if (answer.http_status == 0) {
        problem = "The CyxWiz service couldn't be reached.";
    } else if (!answer.Done()) {
        problem = "The CyxWiz service didn't accept it: " + answer.error;
        if (problem.back() != '.') problem += '.';
    }
    std::lock_guard<std::mutex> lock(mutex_);
    problem_ = problem;
}

nlohmann::json MachineAccount::Describe(const core::NodeMemory& memory) const {
    auto cards = nlohmann::json::array();
    auto processors = nlohmann::json::array();
    auto lent = nlohmann::json::array();
    const int threads = core::ProcessorThreads();
    auto devices = memory.devices;
    if (const auto paths = core::GetLentPaths(); paths && core::LentProblem().empty()) {
        for (std::size_t i = 0; i < devices.size(); ++i) {  // one that does not work closed in is left out
            devices[i].lent = devices[i].lent && std::any_of(paths->begin(), paths->end(), [&](const auto& path) {
                                  return path.device == i;
                              });
        }
    }
    // Without the checks: here it only counts what there is, and what of it is lent
    for (const auto& device : core::DescribeDevices(find_devices_(), threads, devices, {})) {
        const auto& choice = device.choice;
        const auto number = choice.gpu ? cards.size() : processors.size();
        if (choice.gpu) {
            cards.push_back({{"device_id", number}, {"name", choice.name}, {"vendor", ""}, {"vram_mb", choice.memory_total_mb}});
        } else {
            processors.push_back({{"name", choice.name}, {"cores", core::ProcessorCores()}, {"threads", threads}});
        }
        if (!memory.takes_part || !choice.lent) continue;
        nlohmann::json part = {{"device_type", choice.gpu ? "gpu" : "cpu"}, {"device_id", number}, {"is_enabled", true}};
        if (choice.gpu) {
            part["vram_allocated_mb"] = device.memory_for_jobs_mb;
        } else {
            part["cores_allocated"] = choice.cores_lent > 0 ? std::min(choice.cores_lent, threads) : threads;
        }
        lent.push_back(std::move(part));
    }
    return {{"hostname", name_},
            {"os", kSystem},
            {"hardware",
             {{"cpus", std::move(processors)},
              {"gpus", std::move(cards)},
              {"ram_total_mb", HardwareDetector::GetTotalRAM() / (1024 * 1024)}}},
            {"allocations", std::move(lent)}};
}

}  // namespace cyxwiz::servernode
