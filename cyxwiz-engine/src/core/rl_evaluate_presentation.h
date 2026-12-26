#pragma once

// What the RL Training Dashboard's Evaluate tab says (TOFIX273 4n): the
// conditions being set up, an evaluation while it runs, its results and one
// condition's episodes. The episodes are core/rl/policy_evaluation's. Pure data
// in and out (no ImGui, no plugin call).

#include "rl/policy_evaluation.h"
#include "../plugin/interfaces/i_environment_provider.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::rl_evaluate {

// The seed of the first condition unless the user types another
inline constexpr uint64_t kFirstSeed = 2000000;
// Each condition's own seed. They lie further apart than a condition has
// starts, for an environment that seeds copy i with seed + i.
uint64_t ConditionSeed(uint64_t first_seed, size_t condition);

// A condition as the user writes it: the settings that differ from the policy's own
struct Draft {
    std::string name;
    std::map<std::string, std::string> settings;
    rl::EvaluationUse use = rl::EvaluationUse::SeenInTraining;
};

const char* UseText(rl::EvaluationUse use);  // "Held out", "Seen in training", "Not said"
// "Grounds Slopes, Difficulty 0.5"; "The policy's own settings" when none differ
std::string SettingsText(const plugin::PluginEnvironmentInfo& info, const std::map<std::string, std::string>& settings);
// What the policies were trained with differently and a condition leaves alone,
// so that each plays its own there; empty when nothing
std::string OwnSettingsNote(const plugin::PluginEnvironmentInfo& info, const rl::EvaluationSpec& spec);
// A name no other condition has: "Slopes", "Slopes 2"
std::string UniqueName(const std::vector<Draft>& drafts, const std::string& name);
// "8 conditions × 10 episodes × 2 policies"; baselines are counted as players
std::string SizeText(size_t conditions, int episodes, size_t policies, size_t baselines);
// "Condition 4 of 8, go1_flat · 7 of 16 parts done": the players are played in
// turn, each on every condition
std::string ProgressText(const rl::EvaluationSpec& spec, size_t parts_done);
// An ending in words: "tipped_over" is "Tipped over"
std::string EndingText(const std::string& name);

enum class Tone { Good, Plain, Caution, Other };

// One way episodes ended, in the order of the bars and the legend
struct Ending {
    std::string text;
    Tone tone = Tone::Plain;
};
struct Tile {
    std::string label, value;
    std::vector<std::string> others;  // the other players' values: "go1_flat 356"
};
struct Cell {
    bool done = false;
    std::string mean_return;  // "593.1"
    std::vector<int> counts;  // episodes, by Results::endings
    std::string hover;        // "8 Reached the step limit, 2 Tipped over"
};
struct Row {
    std::string condition;
    rl::EvaluationUse use = rl::EvaluationUse::Unmarked;
    std::vector<Cell> cells;  // by player
};
struct Results {
    std::vector<std::string> players;
    std::vector<Ending> endings;
    std::vector<Tile> tiles;  // over conditions every player has finished
    std::string caution;      // return and endings disagree about which player is better
    std::vector<Row> rows;    // conditions at least one player has finished
};
// goals: the endings that mean success, by the environment's names
Results BuildResults(const rl::EvaluationSpec& spec, const std::vector<std::string>& goals,
                     const std::vector<std::vector<rl::EvaluatedCondition>>& results);

struct StartCell {
    bool done = false;
    std::string total_return, ended;  // "288.0", "Tipped over at 311"
    Tone tone = Tone::Plain;
};
struct Opened {
    std::string title, subtitle;
    rl::EvaluationUse use = rl::EvaluationUse::Unmarked;
    std::string difference;  // "go1_flat less go1_rough_look, start by start: mean -76.4, spread 210.8"
    std::vector<std::vector<StartCell>> starts;  // [start][player]
};
Opened OpenCondition(const plugin::PluginEnvironmentInfo& info, const rl::EvaluationSpec& spec, const std::vector<std::string>& goals,
                     const std::vector<std::vector<rl::EvaluatedCondition>>& results, size_t condition);

}  // namespace cyxwiz::rl_evaluate
