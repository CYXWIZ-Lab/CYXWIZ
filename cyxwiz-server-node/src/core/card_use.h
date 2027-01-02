// card_use.h - which programs use a graphics card. Windows counts it for each program
// and each engine of a card. No other system is asked here.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

// Parts of a card, from 0 to 1
struct CardUse {
    float all = 0.0f;  // its busiest engine, as the Task Manager says it
    // For graphics and computing only: a video or a copy takes nothing from a training
    float node = 0.0f;    // this program and those that train its jobs
    float others = 0.0f;  // all other programs together
    std::uint32_t busiest = 0;  // the process of those that uses the most; 0: none
};

// A line of the counters: "pid_4312_luid_0x00000000_0x0000C787_phys_0_eng_0_engtype_3D", 12.5
struct EngineUse {
    std::string name;
    double percent = 0.0;
};
// `card`: "luid_0x00000000_0x0000C787_"; `node`: the processes that are the node
CardUse UseOf(const std::vector<EngineUse>& lines, const std::string& card, const std::vector<std::uint32_t>& node);

class CardCounters {
public:
    CardCounters();
    ~CardCounters();
    CardCounters(const CardCounters&) = delete;
    CardCounters& operator=(const CardCounters&) = delete;

    void Read();
    // On average between the last two reads. Empty: this system does not say it, or not yet
    std::optional<CardUse> Of(const std::string& card) const;

    static bool Known();  // whether this kind of system counts it
    // Whether this computer does: some lost these counters. Known with the first read, which
    // opens them; that takes half a second in a program that has asked for none before
    bool Work() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// "Blender", as the program calls itself, else its file. Empty: this system does not say it
std::string ProgramName(std::uint32_t process);

}  // namespace cyxwiz::servernode::core
