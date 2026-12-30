#include "app_activity.h"

#include <cstdint>

#include <spdlog/spdlog.h>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

namespace cyxwiz {

#ifdef __APPLE__
namespace {

// NSProcessInfo's activities through the Objective-C runtime, looked up when
// first needed: this file stays plain C++ and adds nothing to a target's link.
// Null in a program without an application object (a test, a command line): it
// has no window, so no App Nap. The classes alone say nothing: in a program
// not linked with Foundation the runtime named them and a call still crashed.
struct ObjC {
    using Object = void*;
    using Selector = void*;

    Object (*get_class)(const char*) = nullptr;
    Selector (*selector)(const char*) = nullptr;
    void* send = nullptr;  // objc_msgSend: called with the method's own types
    void* (*push_pool)() = nullptr;
    void (*pop_pool)(void*) = nullptr;

    template <typename Result, typename... Args>
    Result Send(Object target, const char* name, Args... args) const {
        return reinterpret_cast<Result (*)(Object, Selector, Args...)>(send)(target, selector(name), args...);
    }

    static const ObjC* Get() {
        static const ObjC runtime = [] {
            ObjC r;
            r.get_class = reinterpret_cast<Object (*)(const char*)>(dlsym(RTLD_DEFAULT, "objc_getClass"));
            r.selector = reinterpret_cast<Selector (*)(const char*)>(dlsym(RTLD_DEFAULT, "sel_registerName"));
            r.send = dlsym(RTLD_DEFAULT, "objc_msgSend");
            r.push_pool = reinterpret_cast<void* (*)()>(dlsym(RTLD_DEFAULT, "objc_autoreleasePoolPush"));
            r.pop_pool = reinterpret_cast<void (*)(void*)>(dlsym(RTLD_DEFAULT, "objc_autoreleasePoolPop"));
            return r;
        }();
        const bool whole = runtime.get_class && runtime.selector && runtime.send && runtime.push_pool && runtime.pop_pool;
        const auto* application = static_cast<const Object*>(dlsym(RTLD_DEFAULT, "NSApp"));
        return whole && application && *application ? &runtime : nullptr;
    }
};

// NSActivityOptions (Foundation, NSProcessInfo.h). User-initiated is Apple's
// kind for work the user started. A hidden application then runs at priority 28
// (other programs: 31), which costs little: beside 16 busy programs its thread
// got 335 turns a second, against 11 without an activity and 354 with no window
// at all. The latency-critical bits gave those 354 too, but Apple keeps them
// for audio and video recording.
constexpr std::uint64_t kIdleSystemSleepDisabled = 1ULL << 20;
constexpr std::uint64_t kUserInitiated = 0x00FFFFFFULL | kIdleSystemSleepDisabled;

}  // namespace
#endif

void AppActivity::Begin(Kind kind, const char* reason) {
    if (active_) return;
    active_ = true;
#ifdef __APPLE__
    const ObjC* objc = ObjC::Get();
    if (!objc) return;
    void* pool = objc->push_pool();
    const std::uint64_t options = kind == Kind::Work ? kUserInitiated : kUserInitiated & ~kIdleSystemSleepDisabled;
    void* process = objc->Send<void*>(objc->get_class("NSProcessInfo"), "processInfo");
    void* text = objc->Send<void*>(objc->get_class("NSString"), "stringWithUTF8String:", reason);
    void* token = objc->Send<void*>(process, "beginActivityWithOptions:reason:", options, text);
    if (token) token_ = objc->Send<void*>(token, "retain");
    objc->pop_pool(pool);
    spdlog::debug("macOS: full speed while the window is covered: {}{}", reason, token_ ? "" : " (refused)");
#else
    (void)kind;
    (void)reason;
#endif
}

void AppActivity::End() {
    if (!active_) return;
    active_ = false;
#ifdef __APPLE__
    const ObjC* objc = token_ ? ObjC::Get() : nullptr;
    if (!objc) return;
    void* pool = objc->push_pool();
    objc->Send<void>(objc->Send<void*>(objc->get_class("NSProcessInfo"), "processInfo"), "endActivity:", token_);
    objc->Send<void>(token_, "release");
    token_ = nullptr;
    objc->pop_pool(pool);
#endif
}

}  // namespace cyxwiz
