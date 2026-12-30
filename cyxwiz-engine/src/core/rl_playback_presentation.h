#pragma once

// What the Policy Playback panel, the dashboard and the learner node's
// Properties say about a trained policy and its playback (TOFIX195 S5.3), and
// the dashboard's SAC cards (TOFIX216 S4). Pure data in and out (no ImGui).

#include "../plugin/interfaces/i_environment_provider.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl_playback {

enum class Status { None, Playing, Paused, Stopped, Failed };
// Where the played copy is seen
enum class ViewKind { PluginView, CartPole, None };

struct Inputs {
    Status status = Status::None;
    std::string message;           // why it failed
    std::string environment_key;   // "<provider>:<id>"
    std::string environment_id;    // "CartPole-v1"
    bool discrete = false;
    std::string source;            // PolicySource(...)
    std::string device;            // "CPU": where the policy acts (empty: not said)
    int episode = 0;
    int step = 0;
    double episode_return = 0.0;
    std::vector<double> returns;   // finished episodes, oldest first
    std::vector<float> action;
    bool shown_in_view = false;
    // the plugin view's window title ("MuJoCo Viewport"); empty: the environment has no view
    std::string view_title;
};

struct View {
    Status status = Status::None;
    std::string status_text;       // "Playing"
    std::string title;             // "CartPole-v1"
    std::string source_line;       // "policy from this session's run (88,320 steps)"
    std::string primary_label;     // "Pause", "Resume" or "Play policy"
    bool can_new_episode = false;
    bool can_stop = false;
    std::vector<std::pair<std::string, std::string>> facts;  // Episode, Step, Return, Last returns, Action
    ViewKind view = ViewKind::None;
    std::string view_note;
    std::string view_link;         // "Show the MuJoCo Viewport" (PluginView only)
};

View Build(const Inputs& in);

// The playback's choices, as the panel and Preferences > Simulation show them
// (indices: 0 best / 1 sampled; the PlaybackSpeed order)
inline constexpr const char* kActionChoices[] = {"Best", "Sampled"};
inline constexpr const char* kSpeedChoices[] = {"Real time", "x4", "As fast as possible"};
inline constexpr const char* kActionChoicesHint = "Best: the most likely action; Sampled: drawn as in training";

// Where a policy came from: "this session's run (88,320 steps)" or
// "ppo_cartpole.cyxmodel (88,320 steps)"
std::string PolicySource(const std::string& file_name, int64_t steps);
// The PPO node's and the dashboard's one line: "From this session's run ·
// 88,320 steps · mean return 475.1"; "None yet: Train, or load a saved policy"
std::string PolicyLine(bool has_policy, const std::string& file_name, int64_t steps, float mean_return);
// The action in words: CartPole's "push left" / "push right", another
// discrete choice "choice 2", continuous "[-0.083, 0.512]"
std::string ActionText(const std::string& environment_id, bool discrete, const std::vector<float>& action);

// Watching a run while it trains (TOFIX212 P5): the dashboard's choice
// (the RLTrainingRun::Watch order) and Preferences > Simulation's default
inline constexpr const char* kWatchChoices[] = {"Off", "Live preview", "Raw training copy"};
inline constexpr int kWatchChoiceCount = 3;
inline constexpr const char* kWatchHint =
    "The preview plays a copy of the networks on its own copy of the environment, so training is not slowed or "
    "changed (a little GPU time each update it is taken). Raw training copy shows copy 0 of the training as it "
    "learns: at training pace, with the exploring (sampled) actions.";
// "46.5 s", "23 s" (tenths under a minute, without ".0"), "1 m 55 s", "2 h 5 m"; a dash for a time that is not one
std::string Duration(double seconds);
// Which networks a preview plays: a PPO run's "update 1,580"; a SAC run
// (by_steps: it copies them at a report, every so many steps) "step 212,000"
std::string NetworksAt(int update, int64_t steps, bool by_steps);
// How the plugin's view names the preview: "Preview of update 1,580", the
// status "Training preview", a first row "Networks of: update 1,580"
plugin::PluginShownCopyLabel PreviewLabel(int update, int64_t steps, bool by_steps);
// ... and a training copy shown as it trains: "Training copy 0", "Training",
// watch only (the view cannot disturb what training learns)
plugin::PluginShownCopyLabel TrainingCopyLabel(int copy);
// The dashboard's preview card: "update 1,580 (810,240 steps)" (a SAC run:
// "step 212,000"), or "waiting for the next update" before the first networks
std::string PreviewOf(int update, int64_t steps, bool by_steps);
// "3 played · last return 1912.4 (update 1,560)", "none played yet": every
// episode the preview finished, and the networks that played the last one
std::string PreviewEpisodes(int episodes, bool has_last_return, double last_return, int last_return_update,
                            int64_t last_return_steps, bool by_steps);

// A SAC, TD3 or DQN run on the dashboard (TOFIX216 S4, approved board 2; TD3's
// and DQN's board 2). The progress line: "212,480 of 1,000,000 steps · 202,480 updates ·
// learning started at 10,000 (random steps before)"; before then "... ·
// random actions until 10,000"; with a policy delay (TD3) "· the policy every
// 2nd (101,240)" after the updates
std::string OffPolicyProgress(int64_t steps, int64_t total, int64_t updates, int64_t learning_starts,
                              int policy_delay = 1);
struct CardText {
    std::string value;
    std::string detail;
};
// The replay buffer card: "21 %", "212,480 of 1,000,000 · 36 MB of 168 MB on
// the GPU" (place: where it lives; empty: "the device")
CardText ReplayBufferCard(int64_t size, int64_t capacity, uint64_t bytes, const std::string& place);
// The entropy weight card's detail: "learned (started at 1.0) · target -6", "fixed"
std::string SacEntropyDetail(bool learned, float start, float target);
// TD3's exploration card: "0.1" / "Gaussian noise std · targets smoothed 0.2,
// clipped at 0.5"; without noise "none" / "the policy's own actions · ..."
CardText Td3ExplorationCard(bool noise, float noise_std, float target_policy_noise, float target_noise_clip);
// DQN's exploration card: the share of random choices now, "4 %", and its
// schedule, "random actions now · from 100 % to 4 % over 8,000 steps" (or
// "... · 5 % throughout" when it does not fall)
CardText DqnExplorationCard(float rate, float initial_eps, float final_eps, float fraction, int64_t total_timesteps);
// DQN's loss card detail: "Huber, last 128 updates"; before any update
// "learning starts at 1,000"
std::string DqnLossDetail(int64_t updates_since_report, int64_t learning_starts);
// The speed card's detail: "steps a second (one update each)", "(0.25 updates each)"
std::string OffPolicySpeedDetail(double updates_per_step);
// The critic loss card's detail: "both Q networks, last 1,000 updates"; before
// any update "learning starts at 10,000"
std::string CriticDetail(int64_t updates_since_report, int64_t learning_starts);

// A second policy played beside the first as a ghost (TOFIX212 P3d): a
// policy's short name in the view ("half_cheetah_robust" from its file,
// "this session's run")
std::string PolicyName(const std::string& file_name);
// The Play tab's line about the ghost: "Ghost Â· episode 2 Â· step 412 Â·
// return 1203.4 Â· last 2415.7", then the note (why the view does not draw
// it); not playing: the note alone (why it does not play)
std::string GhostLine(bool playing, int episode, int step, double episode_return, const std::vector<double>& returns,
                      const std::string& note);

}  // namespace cyxwiz::rl_playback
