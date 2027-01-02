#include "device.h"

#include "processor.h"

#include <algorithm>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>

#include <cstdio>
#include <set>
#include <utility>
#endif

namespace cyxwiz::text_runtime {

#if defined(_WIN32)

Memory ComputerMemory() {
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return {};
    return {status.ullTotalPhys, true, status.ullAvailPhys};
}

uint32_t PhysicalCores() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<unsigned char> buffer(bytes);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    uint32_t cores = 0;
    if (bytes > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, first, &bytes)) {
        DWORD_PTR process = 0;
        DWORD_PTR system = 0;
        // With more than 64 processors a process spans groups and the mask says 0: every core counts
        const bool masked = GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0;
        for (DWORD at = 0; at < bytes;) {
            const auto* core = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
            if (!masked || (core->Processor.GroupMask[0].Mask & process) != 0) ++cores;
            at += core->Size;
        }
    }
    return cores > 0 ? cores : (std::max)(1u, std::thread::hardware_concurrency());
}

#elif defined(__APPLE__)

Memory ComputerMemory() {
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0) bytes = 0;
    return {bytes, false, 0};
}

uint32_t PhysicalCores() {
    int cores = 0;
    size_t size = sizeof(cores);
    // The fast cores where there are two kinds: a job waits for its slowest thread
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nullptr, 0) != 0 || cores <= 0) {
        size = sizeof(cores);
        if (sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) != 0) cores = 0;
    }
    return cores > 0 ? static_cast<uint32_t>(cores) : (std::max)(1u, std::thread::hardware_concurrency());
}

#else

namespace {

// The number in a small file of the system's, or -1.
long long NumberIn(const std::string& path) {
    long long number = -1;
    if (std::FILE* file = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(file, "%lld", &number) != 1) number = -1;
        std::fclose(file);
    }
    return number;
}

}  // namespace

Memory ComputerMemory() {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGESIZE);
    Memory memory;
    if (pages > 0 && page > 0) memory.bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page);
    if (std::FILE* file = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kilobytes = 0;
        while (std::fgets(line, sizeof(line), file) != nullptr)
            if (std::sscanf(line, "MemAvailable: %llu kB", &kilobytes) == 1) {
                memory.tells_free = true;
                memory.free_bytes = kilobytes * 1024;
            }
        std::fclose(file);
    }
    return memory;
}

uint32_t PhysicalCores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::set<std::pair<long long, long long>> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            const std::string place = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
            const long long core = NumberIn(place + "core_id");
            if (core >= 0) cores.insert({NumberIn(place + "physical_package_id"), core});
        }
        if (!cores.empty()) return static_cast<uint32_t>(cores.size());
    }
    return (std::max)(1u, std::thread::hardware_concurrency());
}

#endif

void StayLoaded() {
#if defined(_WIN32)
    HMODULE itself = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCSTR>(&StayLoaded), &itself);
#else
    Dl_info here = {};
    // Opened once more and never closed
    if (dladdr(reinterpret_cast<void*>(&StayLoaded), &here) != 0 && here.dli_fname != nullptr)
        dlopen(here.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
#endif
}

std::string DeviceName() {
    const char* name = ProcessorName();
    return name != nullptr ? name : "Processor";
}

}  // namespace cyxwiz::text_runtime
