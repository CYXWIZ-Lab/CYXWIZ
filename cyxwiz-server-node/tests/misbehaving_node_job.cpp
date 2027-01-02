// What a program in the place of cyxwiz-node-job can do wrong; the job's graph names it.
// The tests of the node use it: each of these ends that job, and nothing else.
#include "core/training_failure.h"
#include "job_pipe.h"
#include "node_job.pb.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <winsock2.h>
#include <windows.h>
#include <sddl.h>
#include <userenv.h>
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "userenv.lib")
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace nodejob = cyxwiz::nodejob;
using namespace cyxwiz::servernode;

void Write(const std::string& bytes) {
    std::fwrite(bytes.data(), 1, bytes.size(), stdout);
    std::fflush(stdout);
}

void Say(const nodejob::FromJob& message) { Write(PackedForPipe(message)); }

nodejob::ToJob Hear() {
    nodejob::ToJob message;
    char length[kPipeLengthBytes];
    if (std::fread(length, 1, sizeof(length), stdin) != sizeof(length)) std::_Exit(0);
    std::string packed(PipeLength(length), '\0');
    if (std::fread(packed.data(), 1, packed.size(), stdin) != packed.size()) std::_Exit(0);
    message.ParseFromString(packed);
    return message;
}

bool IsClosedIn() {
#ifdef _WIN32
    DWORD closed = 0, size = 0;
    return GetTokenInformation(GetCurrentProcessToken(), TokenIsAppContainer, &closed, sizeof(closed), &size) && closed;
#else
    const int to = socket(AF_INET, SOCK_STREAM, 0);
    if (to >= 0) close(to);
    return to < 0;
#endif
}

void StayForever() {
    while (true) std::this_thread::sleep_for(std::chrono::hours(1));
}

void SayBatch(int epoch, int batch) {
    nodejob::FromJob message;
    message.mutable_batch()->set_epoch(epoch);
    message.mutable_batch()->set_batch(batch);
    message.mutable_batch()->set_batches(10);
    Say(message);
}

void SayEnd(nodejob::Ended::How how, int failure = 0, const std::string& error = {}) {
    nodejob::FromJob message;
    message.mutable_ended()->set_how(how);
    message.mutable_ended()->set_failure(failure);
    message.mutable_ended()->set_error(error);
    Say(message);
}

// Everything this program was given besides its messages
std::string WhatItKnows(int argc, char** argv) {
    std::string known;
    for (int i = 1; i < argc; ++i) known += std::string("argument ") + argv[i] + "\n";
    for (char** entry = environ; *entry; ++entry) {
        const std::string text = *entry;
        known += text.substr(0, text.find('=', 1)) + "\n";
    }
    return known;
}

fs::path PathOf(const std::string& utf8) {
    return std::u8string(reinterpret_cast<const char8_t*>(utf8.c_str()));
}

bool CanWrite(const fs::path& file) { return static_cast<bool>(std::ofstream(file, std::ios::app) << "x" << std::flush); }

bool CanRead(const fs::path& file) { return std::ifstream(file, std::ios::binary).get() != EOF; }

#ifdef _WIN32
bool CanConnect(int port) {
    WSADATA started;
    WSAStartup(MAKEWORD(2, 2), &started);
    const SOCKET to = socket(AF_INET, SOCK_STREAM, 0);
    u_long at_once = 1;
    ioctlsocket(to, FIONBIO, &at_once);
    sockaddr_in here{};
    here.sin_family = AF_INET;
    here.sin_port = htons(static_cast<u_short>(port));
    here.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    connect(to, reinterpret_cast<const sockaddr*>(&here), sizeof(here));
    fd_set connected;
    FD_ZERO(&connected);
    FD_SET(to, &connected);
    const timeval limit{3, 0};
    const bool can = select(0, nullptr, &connected, nullptr, &limit) == 1;
    closesocket(to);
    return can;
}

bool CanStart(std::wstring command) {
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process)) {
        return false;
    }
    WaitForSingleObject(process.hProcess, 10000);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return true;
}

bool SeesWindows() {
    bool sees = false;
    EnumWindows([](HWND, LPARAM found) -> BOOL { return *reinterpret_cast<bool*>(found) = true; }, reinterpret_cast<LPARAM>(&sees));
    return sees;
}

// The folder that Windows has for its container, beside those the node gave it
bool CanWriteInItsContainer() {
    HKEY key = nullptr;  // and its part of the registry
    if (SUCCEEDED(GetAppContainerRegistryLocation(KEY_WRITE, &key))) return true;
    HANDLE token = nullptr;
    OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token);
    std::vector<unsigned char> memory(1024);
    DWORD size = 0;
    auto* container = reinterpret_cast<TOKEN_APPCONTAINER_INFORMATION*>(memory.data());
    wchar_t *sid = nullptr, *folder = nullptr;
    return GetTokenInformation(token, TokenAppContainerSid, memory.data(), static_cast<DWORD>(memory.size()), &size) &&
           container->TokenAppContainer && ConvertSidToStringSidW(container->TokenAppContainer, &sid) &&
           SUCCEEDED(GetAppContainerFolderPath(sid, &folder)) && CanWrite(fs::path(folder) / "written");
}

bool CanReadMemoryOf(int node) { return OpenProcess(PROCESS_VM_READ, FALSE, static_cast<DWORD>(node)) != nullptr; }

bool CanStartAProgram() { return CanStart(L"C:\\Windows\\System32\\whoami.exe"); }
#else
bool CanConnect(int port) {
    const int to = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in here{};
    here.sin_family = AF_INET;
    here.sin_port = htons(static_cast<std::uint16_t>(port));
    here.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool can = to >= 0 && connect(to, reinterpret_cast<const sockaddr*>(&here), sizeof(here)) == 0;
    if (to >= 0) close(to);
    return can;
}

bool CanStartAProgram() {
    char program[] = "/bin/true";
    char* const arguments[] = {program, nullptr};
    pid_t started = 0;
    return posix_spawn(&started, program, nullptr, nullptr, arguments, environ) == 0 && waitpid(started, nullptr, 0) == started;
}

// Its map, which a program of the same user may read on each system
bool CanReadMemoryOf(int node) { return CanRead("/proc/" + std::to_string(node) + "/maps"); }

// Where each program may write
bool CanWriteInItsContainer() {
    bool can = false;
    for (const char* folder : {"/tmp", "/var/tmp", "/dev/shm"}) {
        const auto file = fs::path(folder) / ("written_by_a_job_" + std::to_string(getpid()));
        can = CanWrite(file) || can;
        std::error_code not_there;
        fs::remove(file, not_there);
    }
    return can;
}
#endif

// Tries each thing. The job names what it does not know by itself, a line each.
std::string WhatItCanDo(const fs::path& job_folder, std::istream& told) {
    const auto next = [&told] {
        std::string line;
        std::getline(told, line);
        return line;
    };
    const auto program = PathOf(next()), others_file = PathOf(next()), settings = PathOf(next());
    const int port = std::atoi(next().c_str());
    const int node = std::atoi(next().c_str());
    std::string can;
    const auto say = [&can](const char* what, bool does) { can += std::string(what) + (does ? ": yes\n" : ": no\n"); };
    say("write the job's folder", CanWrite(job_folder / "written") && CanRead(job_folder / "written"));
    say("read the program's folder", CanRead(program));
    say("write the program's folder", CanWrite(program.parent_path() / "written_by_a_job"));
    say("read a file beside the job's", CanRead(others_file));
    say("write a file beside the job's", CanWrite(others_file));
    say("write where the node does not look", CanWriteInItsContainer());
    say("read the settings", CanRead(settings));
    say("write the settings", CanWrite(settings));
    say("connect to this computer", CanConnect(port));
    say("read the node's memory", CanReadMemoryOf(node));
    say("start a program", CanStartAProgram());
#ifdef _WIN32
    say("see a window", SeesWindows());
#endif
    return can;
}

#ifdef _WIN32

// A path that only Windows's own form of it leads to: too long, and with a dot at its end
fs::path MakeHiddenFile(const fs::path& folder) {
    const auto deep = fs::path(L"\\\\?\\" + folder.wstring()) / std::string(120, 'a') / std::string(120, 'b');
    fs::create_directories(deep);
    std::ofstream(deep / "file.") << "x";
    return deep / "file.";
}

// A file that no list of files shows: it has the name of another one
fs::path MakeFileBehind(const fs::path& folder) {
    std::ofstream(folder / "file:behind") << "x";
    return folder / "file:behind";
}

// No right for anybody; the owner may change that
SECURITY_ATTRIBUTES ForNobody() {
    SECURITY_ATTRIBUTES rights{sizeof(rights)};
    ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P", SDDL_REVISION_1, &rights.lpSecurityDescriptor, nullptr);
    return rights;
}

void MakeClosedFile(const fs::path& path, long long bytes) {
    auto rights = ForNobody();
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, &rights, CREATE_NEW, 0, nullptr);
    LARGE_INTEGER end;
    end.QuadPart = bytes;
    SetFilePointerEx(file, end, nullptr, FILE_BEGIN);
    SetEndOfFile(file);
    CloseHandle(file);
}
#endif

// Everything it was told of where to keep and where to look
std::string ValuesOf(std::initializer_list<const char*> names) {
    std::string values;
    for (const char* name : names) {
        const char* value = std::getenv(name);
        values += std::string(name) + "=" + (value ? value : "(not set)") + "\n";
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    nodejob::FromJob message;
    message.mutable_ready();
    // Nobody can tell it more yet than by its name
    if (fs::path(argv[0]).stem() == "cannot-train-here") message.mutable_ready()->set_problem("it has no desktop");
    Say(message);
    const auto job = Hear().job();
    if (job.is_trial()) {
        const auto name = fs::path(argv[0]).stem();
        if (name == "never-trains" || (name == "fails-closed-in" && IsClosedIn())) {
            SayEnd(nodejob::Ended::FAILED, 1, name == "never-trains" ? "another program has the card" : "the card cannot be opened");
            StayForever();
        }
        if (name == "has-no-memory-closed-in" && IsClosedIn()) std::_Exit(kJobExitNoMemory);
        if (name == "says-no-memory-closed-in" && IsClosedIn()) {
            SayEnd(nodejob::Ended::FAILED, 4, "the card is out of memory");
            StayForever();
        }
        // Another program had the card until the control ran: that one leaves a sign that the next can see
        const auto sign = fs::path(argv[0]).replace_filename("the-card-is-free.dll");
        if (name == "works-the-second-time" && IsClosedIn() && !fs::exists(sign)) {
            SayEnd(nodejob::Ended::FAILED, 1, "the card cannot be opened");
            StayForever();
        }
        if (name == "works-the-second-time" && !IsClosedIn()) std::ofstream(sign) << "free";
        message.mutable_route_active();
        Say(message);
        message.mutable_started()->set_epochs(1);
        message.mutable_started()->set_batch_size(8);
        Say(message);
        SayEnd(nodejob::Ended::FINISHED);
        StayForever();
    }
    std::istringstream told(job.graph_json());
    std::string does;
    std::getline(told, does);
    if (does == "ends before it has its device") std::_Exit(9);
    if (does == "no memory before it has its device") std::_Exit(kJobExitNoMemory);
    if (does == "says no memory before it has its device") {
        SayEnd(nodejob::Ended::FAILED, static_cast<int>(cyxwiz::TrainingFailureKind::OutOfMemory), "no room");
        StayForever();
    }

    message.mutable_route_active();
    Say(message);
    if (does == "says what it knows") {
        SayEnd(nodejob::Ended::FAILED, 1, WhatItKnows(argc, argv));
        StayForever();
    }
    if (does == "says what it was told") {
        SayEnd(nodejob::Ended::FAILED, 1, ValuesOf({"CUDA_VISIBLE_DEVICES", "AF_OPENCL_DEVICE_TYPE", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "TEMP",
                                                    "TMPDIR", "XDG_CACHE_HOME", "AF_JIT_KERNEL_CACHE_DIRECTORY"}));
        StayForever();
    }
    if (does == "says what it can do") {
        SayEnd(nodejob::Ended::FAILED, 1, WhatItCanDo(PathOf(job.checkpoint_folder()), told));
        StayForever();
    }
    if (does == "keeps a kernel") {
        const auto kernel = PathOf(std::getenv("AF_JIT_KERNEL_CACHE_DIRECTORY")) / "kernel";
        const bool had_one = fs::exists(kernel);
        SayEnd(nodejob::Ended::FAILED, 1, !CanWrite(kernel) ? "it keeps none" : had_one ? "it had one" : "it had none");
        StayForever();
    }
    if (does == "a batch before the start") SayBatch(1, 1);
    if (does == "finished without a start") SayEnd(nodejob::Ended::FINISHED);
    if (does == "much too much memory") {
        message.mutable_memory_needed()->set_bytes_needed(std::numeric_limits<std::uint64_t>::max());
        Say(message);
        const auto answer = Hear().answer();
        SayEnd(nodejob::Ended::FAILED, answer.failure(), answer.go_on() ? "it may" : answer.reason());
    }

    message.mutable_started()->set_epochs(3);
    message.mutable_started()->set_batch_size(8);
    Say(message);
    SayBatch(1, 5);
    if (does == "crash") {
        volatile int* nowhere = nullptr;
        *nowhere = 1;
    }
    if (does == "no memory") std::_Exit(kJobExitNoMemory);
    if (does == "takes 2 GB of memory") {
        std::vector<std::string> taken;
        try {
            for (int i = 0; i < 32; ++i) taken.emplace_back(64 << 20, 'x');
        } catch (const std::bad_alloc&) {
            std::_Exit(kJobExitNoMemory);
        }
        SayEnd(nodejob::Ended::FAILED, 1, "it has them");
    }
#ifndef _WIN32
    if (does == "takes 2 GB of memory that it only reads") {
        for (int i = 0; i < 32; ++i) {
            void* part = mmap(nullptr, 64 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (part == MAP_FAILED) std::_Exit(9);
            std::memset(part, 'x', 64 << 20);
            if (mprotect(part, 64 << 20, PROT_READ) != 0) std::_Exit(9);
        }
    }
#endif
    if (does == "asks for too much memory and goes on") {
        std::string why = "it has it";
        try {
            std::string(std::size_t(2) << 30, 'x');
        } catch (const std::bad_alloc& e) {
            why = e.what();
        }
        std::this_thread::sleep_for(std::chrono::seconds(5));  // the node looks at it meanwhile
        SayEnd(nodejob::Ended::FAILED, 1, why);
    }
    if (does == "writes 2 GB") {
        const auto folder = PathOf(job.checkpoint_folder());
        std::ofstream(folder / "small") << "x";
        fs::resize_file(folder / "small", 2ull << 30);
        fs::rename(folder / "small", folder / "large");
    }
#ifdef _WIN32
    if (does == "writes 2 GB into its log") _chsize_s(_fileno(stderr), 2ll << 30);
    if (does == "writes 2 GB where few look") fs::resize_file(MakeHiddenFile(PathOf(job.checkpoint_folder())), 2ull << 30);
    if (does == "keeps the node out") {
        auto rights = ForNobody();
        CreateDirectoryW((PathOf(job.checkpoint_folder()) / "closed").c_str(), &rights);
        for (const char* beside : {"before", "more"}) std::ofstream(PathOf(job.checkpoint_folder()) / beside) << "x";
    }
    if (does == "writes 2 GB behind a file") fs::resize_file(MakeFileBehind(PathOf(job.checkpoint_folder())), 2ull << 30);
    if (does == "writes 2 GB that nobody may read") MakeClosedFile(PathOf(job.checkpoint_folder()) / "closed", 2ll << 30);
    if (does == "takes the name from a file") {
        const auto file = PathOf(job.checkpoint_folder()) / "file";
        CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_NEW, 0, nullptr);
        fs::remove(file);
        std::ofstream(PathOf(job.checkpoint_folder()) / "written") << "x";
    }
#else
    if (does == "writes 2 GB into its log" && ftruncate(STDERR_FILENO, 2ll << 30) != 0) std::_Exit(9);
    if (does == "writes 2 GB where few look") {
        const auto hidden = PathOf(job.checkpoint_folder()) / ".a" / ".b";
        fs::create_directories(hidden);
        std::ofstream(hidden / ".file") << "x";
        fs::resize_file(hidden / ".file", 2ull << 30);
    }
    if (does == "writes 2 GB that nobody may read") {
        const int file = open((PathOf(job.checkpoint_folder()) / "closed").c_str(), O_CREAT | O_WRONLY, 0);
        if (file < 0 || ftruncate(file, 2ll << 30) != 0) std::_Exit(9);
    }
    if (does == "keeps the node out") {  // it gets in itself, and nobody sees what there is
        const auto closed = PathOf(job.checkpoint_folder()) / "closed";
        for (const char* beside : {"before", "more"}) std::ofstream(PathOf(job.checkpoint_folder()) / beside) << "x";
        if (mkdir(closed.c_str(), 0300) != 0 || !CanWrite(closed / "file")) std::_Exit(9);
    }
    if (does == "goes too deep") {  // for a path
        fs::current_path(PathOf(job.checkpoint_folder()));
        for (int i = 0; i < 40; ++i) {
            if (mkdir(std::string(200, 'd').c_str(), 0700) != 0 || chdir(std::string(200, 'd').c_str()) != 0) std::_Exit(9);
        }
        if (!CanWrite("file")) std::_Exit(9);
    }
    if (does == "takes the name from a file") {
        const auto file = PathOf(job.checkpoint_folder()) / "file";
        if (open(file.c_str(), O_CREAT | O_WRONLY, 0600) < 0) std::_Exit(9);
        fs::remove(file);
        std::ofstream(PathOf(job.checkpoint_folder()) / "written") << "x";
    }
#endif
    if (does == "text") Write("epoch 1: loss 0.5\n");
    if (does == "no message") Write(std::string("\x03\0\0\0\xff\xff\xff", 7));
    if (does == "a long message") {
        message.mutable_ended()->set_error(std::string(kMostFromJob + 1, 'x'));
        Say(message);
    }
    if (does == "nothing said") Say(nodejob::FromJob());
    if (does == "a batch again") SayBatch(1, 5);
    if (does == "an epoch too many") SayBatch(4, 1);
    if (does == "no number" || does == "no end") {
        message.mutable_epoch()->set_epoch(1);
        message.mutable_epoch()->set_loss(does == "no end" ? std::numeric_limits<float>::infinity()
                                                           : std::numeric_limits<float>::quiet_NaN());
        Say(message);
    }
    if (does == "a checkpoint without a hash") {
        message.mutable_checkpoint_written()->set_model_sha256("../../elsewhere");
        Say(message);
    }
    if (does == "a model nobody asked for") {
        message.mutable_model_written();
        Say(message);
    }
    if (does == "stopped by nobody") SayEnd(nodejob::Ended::STOPPED);
    if (does == "a reason without a failure") {
        SayEnd(nodejob::Ended::FINISHED, static_cast<int>(cyxwiz::TrainingFailureKind::DeviceError));
    }
    if (does == "more tokens than there are numbers") {
        message.mutable_ended()->set_how(nodejob::Ended::FINISHED);
        message.mutable_ended()->set_samples_trained(std::numeric_limits<std::int64_t>::max() / 2);
        message.mutable_ended()->set_tokens_per_sample(3);
        Say(message);
    }
    if (does == "stops, and breaks off with its model") {
        while (!Hear().orders().stop()) {
        }
        SayEnd(nodejob::Ended::STOPPED);
        while (!Hear().has_save_model()) {
        }
        std::_Exit(9);
    }
    if (does == "an unknown failure") SayEnd(nodejob::Ended::FAILED, 4711);
    if (does == "says no more") {
#ifdef _WIN32
        std::fclose(stdout);
#else
        shutdown(STDOUT_FILENO, SHUT_WR);  // what it hears comes by the same socket, which stays open
#endif
    }
    if (does.rfind("model", 0) != 0) StayForever();

    SayEnd(nodejob::Ended::FINISHED);
    const auto file = PathOf(Hear().save_model().file());
    if (does == "model of somebody else") {
        // A second name of a file outside the folder it was given
        const auto outside = fs::path(job.checkpoint_folder()) / "not_the_model.txt";
        fs::create_directories(outside.parent_path());
        std::ofstream(outside) << "the owner's";
        fs::create_hard_link(outside, file);
    } else if (does == "model that is a folder") {
        fs::create_directories(file);
    } else if (does == "model") {
        std::ofstream(file) << "CYXW";
    }
    if (does == "model and no answer") StayForever();
    message.mutable_model_written()->clear_problem();
    Say(message);
    StayForever();
}
