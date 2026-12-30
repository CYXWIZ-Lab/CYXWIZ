#pragma once

namespace cyxwiz {

// Work the user waits for, told to macOS while it goes on.
//
// macOS slows an application down when its window is covered or minimised
// (App Nap): the process falls from priority 46 to 4. While other programs
// kept the computer busy, a training batch then took 23.5 s instead of 6.5 s,
// and a served model answered at less than half its speed. An application that
// says what it is doing for the user is not held down like that. Elsewhere this
// only remembers that it is on.
class AppActivity {
public:
    enum class Kind {
        Work,    // a run or a task that ends: the idle timer does not put the computer to sleep either
        Serving  // open-ended (the model server): the computer may still go to sleep when idle
    };

    AppActivity() = default;
    ~AppActivity() { End(); }
    AppActivity(const AppActivity&) = delete;
    AppActivity& operator=(const AppActivity&) = delete;

    // `reason` is what macOS shows for it (pmset -g assertions). Begun twice,
    // it stays the first one.
    void Begin(Kind kind, const char* reason);
    void End();
    bool Active() const { return active_; }

private:
    bool active_ = false;
    void* token_ = nullptr;  // macOS: the activity to end; null where the system has none
};

}  // namespace cyxwiz
