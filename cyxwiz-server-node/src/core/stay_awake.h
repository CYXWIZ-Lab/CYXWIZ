// stay_awake.h - keeps this computer from going to sleep by itself while it is lent:
// a sleeping node is offline, and somebody's job stops with it.
#pragma once

#include <filesystem>
#include <memory>

namespace cyxwiz::servernode::core {

// The computer runs on its battery now. False where there is none, or nobody says.
bool OnBattery();
// Linux: the same from another folder than /sys/class/power_supply
bool OnBattery(const std::filesystem::path& supplies);

// The system's word that it stays awake. The screen still goes dark; its user who
// sends it to sleep, a closed lid and an empty battery still win. Ends with the program.
class StayAwake {
public:
    StayAwake();
    ~StayAwake();
    StayAwake(const StayAwake&) = delete;
    StayAwake& operator=(const StayAwake&) = delete;

    // False when the system does not take it: there is nobody to ask, or it said no
    bool Set(bool on);
    bool On() const;

private:
    struct Request;
    std::unique_ptr<Request> request_;
};

}  // namespace cyxwiz::servernode::core
