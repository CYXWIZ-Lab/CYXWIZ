#include "core/stay_awake.h"

#include <fstream>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace cyxwiz::servernode::core {

bool OnBattery(const std::filesystem::path& supplies) {
    const auto word = [](const std::filesystem::path& file) {
        std::ifstream in(file);
        std::string text;
        std::getline(in, text);
        return text;
    };
    bool discharging = false;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(supplies, ec), end; !ec && it != end; it.increment(ec)) {
        const auto type = word(it->path() / "type");
        // A mouse has a battery too: its scope is "Device"
        if (type == "Battery") {
            discharging |= word(it->path() / "scope") != "Device" && word(it->path() / "status") == "Discharging";
        } else if (word(it->path() / "online") == "1") {
            return false;  // the cable
        }
    }
    return discharging;
}

#ifdef _WIN32

bool OnBattery() {
    SYSTEM_POWER_STATUS power{};
    return GetSystemPowerStatus(&power) && power.ACLineStatus == 0;
}

struct StayAwake::Request {
    HANDLE handle = INVALID_HANDLE_VALUE;
    bool on = false;

    // `powercfg /requests` shows the reason
    bool Begin() {
        if (handle == INVALID_HANDLE_VALUE) {
            REASON_CONTEXT why{};
            why.Version = POWER_REQUEST_CONTEXT_VERSION;
            why.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
            why.Reason.SimpleReasonString = const_cast<wchar_t*>(L"This computer is lent on CyxWiz");
            handle = PowerCreateRequest(&why);
            if (handle == INVALID_HANDLE_VALUE) return false;
        }
        return PowerSetRequest(handle, PowerRequestSystemRequired) != 0;
    }
    void End() { PowerClearRequest(handle, PowerRequestSystemRequired); }
    ~Request() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }
};

#elif defined(__APPLE__)

bool OnBattery() { return IOPSGetTimeRemainingEstimate() != kIOPSTimeRemainingUnlimited; }

struct StayAwake::Request {
    IOPMAssertionID id = kIOPMNullAssertionID;
    bool on = false;

    // `pmset -g assertions` shows the reason
    bool Begin() {
        return IOPMAssertionCreateWithName(kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
                                           CFSTR("This computer is lent on CyxWiz"), &id) == kIOReturnSuccess;
    }
    void End() { IOPMAssertionRelease(id); }
};

#else

bool OnBattery() { return OnBattery("/sys/class/power_supply"); }

struct StayAwake::Request {
    int lock = -1;  // logind's lock is held for as long as this file is open
    bool on = false;

    // `systemd-inhibit --list` shows it. Through systemd's own library, when it is there.
    bool Begin() {
        void* library = dlopen("libsystemd.so.0", RTLD_NOW | RTLD_LOCAL);
        if (!library) return false;
        const auto open = reinterpret_cast<int (*)(void**)>(dlsym(library, "sd_bus_open_system"));
        const auto call = reinterpret_cast<int (*)(void*, const char*, const char*, const char*, const char*, void*, void**,
                                                   const char*, ...)>(dlsym(library, "sd_bus_call_method"));
        const auto read = reinterpret_cast<int (*)(void*, const char*, ...)>(dlsym(library, "sd_bus_message_read"));
        const auto drop = reinterpret_cast<void* (*)(void*)>(dlsym(library, "sd_bus_message_unref"));
        const auto close = reinterpret_cast<void* (*)(void*)>(dlsym(library, "sd_bus_flush_close_unref"));
        void* bus = nullptr;
        if (open && call && read && drop && close && open(&bus) >= 0) {
            void* answer = nullptr;
            int theirs = -1;  // closed with the answer
            if (call(bus, "org.freedesktop.login1", "/org/freedesktop/login1", "org.freedesktop.login1.Manager", "Inhibit",
                     nullptr, &answer, "ssss", "idle", "CyxWiz Server Node", "This computer is lent on CyxWiz",
                     "block") >= 0 &&
                read(answer, "h", &theirs) >= 0) {
                lock = fcntl(theirs, F_DUPFD_CLOEXEC, 3);
            }
            if (answer) drop(answer);
            close(bus);
        }
        dlclose(library);
        return lock >= 0;
    }
    void End() {
        ::close(lock);
        lock = -1;
    }
};

#endif

StayAwake::StayAwake() : request_(std::make_unique<Request>()) {}

StayAwake::~StayAwake() { Set(false); }

bool StayAwake::Set(bool on) {
    if (on && !request_->on) request_->on = request_->Begin();
    if (!on && request_->on) {
        request_->End();
        request_->on = false;
    }
    return request_->on == on;
}

bool StayAwake::On() const { return request_->on; }

}  // namespace cyxwiz::servernode::core
