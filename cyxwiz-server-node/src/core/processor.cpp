#include "core/processor.h"
#include "core/own_programs.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sched.h>
#include <unistd.h>

#include <filesystem>
#endif

namespace cyxwiz::servernode::core {

namespace {

std::string Trimmed(const std::string& text) {
    const auto first = text.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

std::string NameFromTheSystem() {
#ifdef _WIN32
    char name[256] = {};
    DWORD size = sizeof(name) - 1;
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString",
                     RRF_RT_REG_SZ, nullptr, name, &size) != ERROR_SUCCESS) {
        return {};
    }
    return name;
#elif defined(__APPLE__)
    char name[256] = {};
    size_t size = sizeof(name) - 1;
    return sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0) == 0 ? name : "";
#else
    std::ifstream info("/proc/cpuinfo");
    for (std::string line; std::getline(info, line);) {
        const auto colon = line.find(':');
        if (line.rfind("model name", 0) == 0 && colon != std::string::npos) return line.substr(colon + 1);
    }
    return {};
#endif
}

int CoresFromTheSystem() {
#ifdef _WIN32
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    std::vector<char> found(size);
    const auto entry = [&](DWORD at) { return reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(found.data() + at); };
    if (size == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, entry(0), &size)) return 0;
    int cores = 0;
    for (DWORD at = 0; at < size; at += entry(at)->Size) ++cores;
    return cores;
#elif defined(__APPLE__)
    int cores = 0;
    size_t size = sizeof(cores);
    return sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 ? cores : 0;
#else
    // Threads of one core name the same list
    std::set<std::string> cores;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/sys/devices/system/cpu", ec)) {
        std::ifstream file(entry.path() / "topology/thread_siblings_list");
        if (std::string threads; std::getline(file, threads)) cores.insert(threads);
    }
    return static_cast<int>(cores.size());
#endif
}

#ifndef __APPLE__
// Only then is there something to undo
bool g_limited = false;
#endif

#ifdef _WIN32
// What this program was started with, asked before the first limit: whoever gave
// it some of the threads only meant it. 0: Windows does not say.
DWORD_PTR Allowed() {
    static const DWORD_PTR first = [] {
        DWORD_PTR mine = 0, system = 0;
        return GetProcessAffinityMask(GetCurrentProcess(), &mine, &system) ? mine : DWORD_PTR{0};
    }();
    return first;
}
#elif !defined(__APPLE__)
// What this program was started with, asked before the first limit: whoever gave
// it some of the threads only (a container, taskset) meant it.
const cpu_set_t& Allowed() {
    static const cpu_set_t first = [] {
        cpu_set_t mine;
        CPU_ZERO(&mine);
        sched_getaffinity(0, sizeof(mine), &mine);
        return mine;
    }();
    return first;
}

// A limit holds for one thread, and for those it starts later
bool ForEveryThread(const std::string& process, const cpu_set_t& threads) {
    std::error_code ec;
    bool any = false;
    // Twice: a thread can start one while the first round goes through them
    for (int round = 0; round < 2; ++round) {
        for (std::filesystem::directory_iterator entry("/proc/" + process + "/task", ec), end; !ec && entry != end;
             entry.increment(ec)) {
            const auto id = static_cast<pid_t>(std::atoi(entry->path().filename().c_str()));
            any = sched_setaffinity(id, sizeof(threads), &threads) == 0 || any;
        }
    }
    return any;
}

#endif

}  // namespace

std::string ProcessorName() {
    static const std::string name = [] {
        const std::string found = Trimmed(NameFromTheSystem());
        return found.empty() ? std::string("Processor") : found;
    }();
    return name;
}

int ProcessorThreads() {
    // Not what the standard library says: on Linux it counts what is left after UseThreads
#ifdef _WIN32
    if (CanLimitThreads() && Allowed() != 0) return std::popcount(static_cast<unsigned long long>(Allowed()));
#elif !defined(__APPLE__)
    if (const int threads = CPU_COUNT(&Allowed()); threads > 0) return threads;
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

int ProcessorCores() {
    static const int cores = CoresFromTheSystem();
    return cores > 0 ? std::min(cores, ProcessorThreads()) : ProcessorThreads();
}

#ifdef _WIN32

bool CanLimitThreads() { return GetActiveProcessorGroupCount() == 1; }  // more than 64 threads: several groups

std::string UseThreads(int threads) {
    std::lock_guard<std::mutex> lock(OwnProgramsChange());
    if (threads <= 0 && !g_limited) return {};
    if (!CanLimitThreads()) return threads > 0 ? "this processor has more than 64 threads" : "";
    const DWORD_PTR all = Allowed();
    if (all == 0) return "Windows does not say which threads this program has";
    // The last ones: the first belong to what the owner does meanwhile
    DWORD_PTR chosen = 0;
    int left = threads;
    for (int i = 63; i >= 0 && left > 0; --i) {
        const DWORD_PTR one = DWORD_PTR{1} << i;
        if (all & one) chosen |= one, --left;
    }
    if (threads <= 0 || left > 0) chosen = all;  // it has no more than that
    if (!SetProcessAffinityMask(GetCurrentProcess(), chosen)) return "Windows error " + std::to_string(GetLastError());
    for (const auto id : OwnPrograms()) {
        const HANDLE program = OpenProcess(PROCESS_SET_INFORMATION, FALSE, id);
        if (!program) continue;  // it has just ended
        SetProcessAffinityMask(program, chosen);
        CloseHandle(program);
    }
    g_limited = chosen != all;
    return {};
}

int UsedThreads() {
    DWORD_PTR mine = 0, system = 0;
    if (!CanLimitThreads() || !GetProcessAffinityMask(GetCurrentProcess(), &mine, &system)) return ProcessorThreads();
    return std::popcount(static_cast<unsigned long long>(mine));
}

#elif defined(__APPLE__)

int UsedThreads() { return ProcessorThreads(); }
bool CanLimitThreads() { return false; }

std::string UseThreads(int threads) { return threads > 0 ? "macOS does not limit a program's threads" : ""; }

#else

bool CanLimitThreads() { return true; }

std::string UseThreads(int threads) {
    std::lock_guard<std::mutex> lock(OwnProgramsChange());
    if (threads <= 0 && !g_limited) return {};
    cpu_set_t chosen = Allowed();
    const bool fewer = threads > 0 && threads < CPU_COUNT(&chosen);
    if (fewer) {
        // The last ones: the first belong to what the owner does meanwhile
        int left = threads;
        for (int i = CPU_SETSIZE - 1; i >= 0; --i) {
            if (!CPU_ISSET(i, &chosen)) continue;
            if (left > 0) --left;
            else CPU_CLR(i, &chosen);
        }
    }
    if (!ForEveryThread("self", chosen)) return std::strerror(errno);
    for (const auto id : OwnPrograms()) ForEveryThread(std::to_string(id), chosen);
    g_limited = fewer;
    return {};
}

int UsedThreads() {
    cpu_set_t mine;
    CPU_ZERO(&mine);
    sched_getaffinity(0, sizeof(mine), &mine);
    return CPU_COUNT(&mine);
}

#endif

}  // namespace cyxwiz::servernode::core
