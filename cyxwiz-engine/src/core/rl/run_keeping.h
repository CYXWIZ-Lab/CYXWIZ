#pragma once

// What a training run keeps of itself (TOFIX262 RL-3): how often it writes a
// checkpoint, how many stay, and how it chooses its policy at its end. Set on
// the learner node (PPO, SAC, TD3, DQN) in its Checkpoints settings; this
// header is the one home of their names, defaults and limits, for the nodes,
// Compile and Preferences > Training.

namespace cyxwiz {

// As a run takes them. Not part of what the run was compiled as: a run that
// goes on may change them.
struct RLRunKeeping {
    // A resume checkpoint this often, in seconds; 0: only at a Stop and at the end
    double save_every_seconds = 300.0;
    // The newest resume checkpoints kept; 0: none is written
    int keep = 2;
    // At the end, the best policy and the last one are played on this many
    // starts, and the better one is kept; 0: the last one is kept
    int compare_starts = 100;
};

namespace rl_keeping {

// The learner node's settings
inline constexpr const char* kSaveEveryMinutes = "save_every_minutes";
inline constexpr const char* kKeep = "keep_resume_checkpoints";
inline constexpr const char* kCompare = "compare_best_last";
inline constexpr const char* kCompareStarts = "compare_starts";

// Minutes between two checkpoints; 0: only at a Stop and at the end
inline constexpr int kDefaultSaveEveryMinutes = 5;
inline constexpr int kMaxSaveEveryMinutes = 1440;
// Checkpoints kept; 0: none is written
inline constexpr int kDefaultKeep = 2;
inline constexpr int kMaxKeep = 100;
// Starts the best policy and the last one each play at the end
inline constexpr bool kDefaultCompare = true;
inline constexpr int kDefaultCompareStarts = 100;
inline constexpr int kMinCompareStarts = 10;
inline constexpr int kMaxCompareStarts = 1000;

}  // namespace rl_keeping

}  // namespace cyxwiz
