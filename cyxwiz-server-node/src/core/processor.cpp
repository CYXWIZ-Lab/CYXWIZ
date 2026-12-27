#include "core/processor.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <thread>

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
#include <optional>
#endif

namespace cyxwiz::servernode::core {

namespace {

// Only then is there something to undo: whoever started this program with some
// of the threads only meant it.
bool g_limited = false;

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

#if !defined(_WIN32) && !defined(__APPLE__)
// A limit holds for one thread, and for those it starts later
bool ForEveryThread(const cpu_set_t& threads) {
    std::error_code ec;
    bool any = false;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        const auto id = static_cast<pid_t>(std::atoi(entry.path().filename().c_str()));
        any = sched_setaffinity(id, sizeof(threads), &threads) == 0 || any;
    }
    return any;
}

// What the system gives this process: a container can have fewer than the machine
cpu_set_t Allowed() {
    cpu_set_t before, all;
    CPU_ZERO(&before);
    CPU_ZERO(&all);
    sched_getaffinity(0, sizeof(before), &before);
    for (int i = 0; i < CPU_SETSIZE; ++i) CPU_SET(i, &all);
    cpu_set_t allowed = before;
    if (sched_setaffinity(0, sizeof(all), &all) == 0) {
        sched_getaffinity(0, sizeof(allowed), &allowed);
        sched_setaffinity(0, sizeof(before), &before);
    }
    return allowed;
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
#if !defined(_WIN32) && !defined(__APPLE__)
    const cpu_set_t allowed = Allowed();  // the standard library counts what is left after UseThreads
    return std::max(1, CPU_COUNT(&allowed));
#else
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#endif
}

#ifdef _WIN32

bool CanLimitThreads() { return GetActiveProcessorGroupCount() == 1; }  // more than 64 threads: several groups

std::string UseThreads(int threads) {
    if (threads <= 0 && !g_limited) return {};
    if (!CanLimitThreads()) return threads > 0 ? "this processor has more than 64 threads" : "";
    DWORD_PTR mine = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &mine, &system)) {
        return "Windows error " + std::to_string(GetLastError());
    }
    // The last ones: the first belong to what the owner does meanwhile
    DWORD_PTR chosen = 0;
    int left = threads;
    for (int i = 63; i >= 0 && left > 0; --i) {
        const DWORD_PTR one = DWORD_PTR{1} << i;
        if (system & one) chosen |= one, --left;
    }
    if (threads <= 0 || left > 0) chosen = system;  // it has no more than that
    if (chosen != mine && !SetProcessAffinityMask(GetCurrentProcess(), chosen)) {
        return "Windows error " + std::to_string(GetLastError());
    }
    g_limited = chosen != system;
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
    // Twice: a thread can start one while the first round goes through them
    if (!ForEveryThread(chosen) || !ForEveryThread(chosen)) return std::strerror(errno);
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
