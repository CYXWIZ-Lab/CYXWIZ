#pragma once

// What the RL Training Dashboard says (TOFIX129 B4-8, approved mockup
// RL-1..RL-6): the header in plain words, the figure cards and the updates
// CSV, from a PPO run's updates or a script's reported values. Pure data in
// and out (no ImGui, no ArrayFire); the panel only draws it.

#include "rl/engine_terms.h"
#include "rl/policy_health.h"
#include "rl_device_presentation.h"

#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz::rl_dashboard {

// One PPO update as the dashboard keeps it (rl::PpoUpdateMetrics' figures),
// or one report of a SAC, TD3 or DQN run (rl::OffPolicyUpdateMetrics').
// NaN where the update has no value (no episode finished yet, a discrete
// action space's action std, a report without a gradient step).
struct Update {
    int update = 0;    // PPO: the update; SAC, TD3, DQN: the report
    double steps = 0;  // environment steps so far
    double mean_return = NAN;
    double mean_length = NAN;
    double learning_rate = NAN;  // the rate its gradient steps were taken with; NaN: recorded without it
    double policy_loss = 0;
    double value_loss = 0;
    double entropy = 0;  // the policy's entropy (minus the entropy loss)
    double approx_kl = 0;
    double clip_fraction = 0;
    double explained_variance = NAN;
    double action_std = NAN;
    double steps_per_second = 0;
    bool reached_target = false;

    // A SAC, TD3 or DQN report: the gradient steps so far, and how many of
    // them the losses average (those since the last report; 0: none, the
    // losses are NaN)
    long long gradient_steps = 0;
    long long averaged = 0;
    double critic_loss = NAN;  // both Q networks (DQN: its Huber loss)
    double actor_loss = NAN;
    double mean_q = NAN;            // the critics' value of the actor's actions (DQN: of the chosen ones)
    double ent_coef = NAN;          // SAC: the entropy weight
    double exploration_rate = NAN;  // DQN: the share of random choices now
    long long buffer_size = 0;
    long long buffer_capacity = 0;
    unsigned long long buffer_bytes = 0;  // the whole table on the device

    // Each reward term's part of an episode's return, the mean over the same
    // last 100 episodes as mean_return, in the order of RunFacts::reward_terms.
    // Empty: the environment names no terms, or no episode has finished.
    std::vector<double> reward_terms;
    std::optional<rl::PolicyHealth> policy_health;
};

// A part of the reward the environment names (rl::RewardTermPart): "forward",
// and a few words beside it ("travel_speed x 2"; may be empty)
struct RewardTerm {
    std::string name, note;
};

// The share (0 to 1) of the last 100 episodes that ended this way
// (rl::EpisodeEnding), as the last update reported it
struct EndingShare {
    std::string name;
    double share = 0;
};

// A SAC, TD3 or DQN run's settings the header and the cards show
struct OffPolicySettings {
    bool td3 = false;
    bool dqn = false;
    long long learning_starts = 0;  // random actions before
    double updates_per_step = 1.0;  // gradient steps per environment step
    // SAC's entropy weight
    bool ent_coef_auto = true;
    float ent_coef_start = 1.0f;
    float target_entropy = 0.0f;
    // TD3's exploration and policy delay
    bool action_noise = true;
    float action_noise_std = 0.1f;
    float target_policy_noise = 0.2f;
    float target_noise_clip = 0.5f;
    int policy_delay = 1;
    // DQN's epsilon schedule
    float exploration_initial_eps = 1.0f;
    float exploration_final_eps = 0.05f;
    float exploration_fraction = 0.1f;
    std::string memory_place;  // where the replay buffer lives: "the GPU"; empty: the device
};

enum class State {
    NoRun,             // nothing reported yet
    FromScript,        // a script's values (pycyxwiz.rl_update_metric)
    Starting,          // a PPO run before its device is known
    WaitingForGpu,
    Training,
    Paused,
    ReachedTarget,
    RanAllSteps,
    Stopped,
    Failed,
};

enum class Tone { Good, Caution, Error, Info, Plain, Faint };

// How a PPO run ended, as the run says it
enum class End { None, Finished, Stopped, Failed };

struct RunFacts {
    // The Engine's run (absent: a script's values, or nothing): PPO, or a
    // SAC, TD3 or DQN run when off_policy is set
    bool ppo = false;
    std::string learner = "PPO";  // "PPO", "SAC", "TD3", "DQN"
    std::optional<OffPolicySettings> off_policy;
    std::string environment;  // "CartPole-v1"
    int copies = 1;
    long long total_steps = 0;
    double target = NAN;  // mean return of the last 100 episodes it stops at; NaN: none
    bool continuous = false;
    bool running = false;
    bool paused = false;
    std::string waiting;  // why it waits for the GPU; empty: it does not
    End end = End::None;
    std::string end_message;  // the run's own words ("Stopped", the failure)
    bool resumed = false;     // it goes on from a checkpoint: its earlier updates are here too
    bool has_policy = false;  // a trained policy to play or save
    rl_device::RunDevice device;
    std::string compute_path;  // "ArrayFire operations (...)"
    // The run's record against the expected path, in one line
    // (ComputePathRecordLine): "Compute path as expected on CUDA: ..."
    std::string compute_record;
    std::string device_note;   // rl_device::DashboardNote
    std::string reference_label;  // "SB3 2.7.1, 3 seeds"; empty: none for these settings
    std::optional<double> reference_now;  // the reference's return at the last update's step
    // Views of the panel's own lists (read every frame, never copied)
    std::span<const Update> updates;
    std::span<const RewardTerm> reward_terms;  // the terms the updates' reward_terms count
    std::span<const EndingShare> endings;      // at the last update

    // A script's values (no PPO run)
    std::span<const double> script_rewards, script_lengths, script_policy_losses;
    bool script_recent = false;  // a value arrived in the last few seconds
};

struct Row {
    std::string key, value;
};

struct Header {
    State state = State::NoRun;
    std::string pill;  // "Reached its target"
    Tone pill_tone = Tone::Faint;
    std::string beside;  // "Update 121 · 30,976 of 200,000 steps"
    // Pause / Resume beside Stop: not while the run waits for the GPU (it has
    // not started, so Stop only); a run paused before its wait keeps Resume.
    bool pause_offered = true;
    bool show_progress = false;
    double progress = 0;  // 0..1
    Tone progress_tone = Tone::Info;  // Info while it trains, the end's tone after
    std::string run_line;    // "PPO on CartPole-v1 × 8 · stops early at ..."
    std::string where_line;  // "Runs on the CPU (Intel, ArrayFire CPU) · compatibility policy"
    Tone where_tone = Tone::Faint;
    std::string note;  // the device note
    Tone note_tone = Tone::Faint;
    std::string result;  // how it ended, in a sentence
    Tone result_tone = Tone::Plain;
    rl::FailedTerm failed_term;  // the task's Python term whose code stopped the run; no name: none did
    std::string code_words;   // Python's own words about it (the traceback)
    std::string policy_line;  // what to do with the trained policy
    std::string hint;         // no run: how to start one
    std::vector<Row> details;  // Run details: route, compute path, updates, reference, note
};
Header BuildHeader(const RunFacts& facts);

// One figure card. series: the dot's colour, the chart's registration order
// on the panel (0 return, 1 length, 2 policy loss; 9 critic loss, 10 actor
// loss, 11 entropy weight, 12 mean Q, 13 loss, 14 exploration rate; -1 the
// info tone).
struct Card {
    std::string id, label, value, tooltip{};
    int series = -1;
    std::string change{};  // "17.5 since update 111" (the panel adds the arrow)
    int direction = 0;     // +1 up, -1 down, 0 none
    Tone change_tone = Tone::Good;
    std::string line2{}, line3{};
};
std::vector<Card> BuildCards(const RunFacts& facts);

// Where the return comes from: a row per reward term the environment names,
// the mean return under them, and how the last episodes ended.
struct TermRow {
    std::string name, note;
    std::string value;  // "+961.9": the term's part of an episode
    std::string share;  // "83 %": its size among the sizes of all the parts
    double bar = 0;     // -1..1: the bar's length on its side of zero, over the longest on that side
    int series = 0;     // the dot's colour and the chart line's; -1: the part no term names (dim)
};
struct ReturnParts {
    std::string title, subtitle;  // empty when the environment names endings only
    std::vector<TermRow> rows;
    double zero = 0;  // where zero is across the bars: the longest loss over (longest loss + longest gain)
    std::string total_label, total;  // "Mean return", "1147.6"
    std::string endings_label;       // "How episodes ended (last 100)"
    std::vector<std::string> endings;  // "time limit 97 %"
    bool Shown() const { return !rows.empty() || !endings.empty(); }
};
ReturnParts BuildReturnParts(const RunFacts& facts);

// The chart of the parts over the run: one line per reward term, by
// environment step, from the updates that have them. Names are unique: a
// second term of the same name reads "alive (2)".
struct TermSeries {
    std::vector<double> steps;
    std::vector<std::string> names;
    std::vector<std::vector<double>> values;  // [term][update]
};
TermSeries BuildTermSeries(const RunFacts& facts);

// The time the updates took (each update's steps at its own speed), which
// leaves out the time a run was paused or waited
double TrainingSeconds(std::span<const Update> updates);
// "46.5 s", "23 s" (tenths under a minute, without ".0"), "1 m 55 s", "2 h 5 m"
std::string Duration(double seconds);

// Every update, one row each: steps, the returns, the losses, speed. Empty
// cells where an update has no value. off_policy: a SAC, TD3 or DQN run's
// reports, with their own columns (gradient steps, the Q and actor losses,
// mean Q, entropy weight, exploration, replay buffer). reward_terms: a
// column per term after those ("reward_forward"), its part of an episode at
// that update. Then the learning rate, when the updates have it.
std::string UpdatesCsv(std::span<const Update> updates, bool off_policy = false,
                       std::span<const RewardTerm> reward_terms = {});

// The hover text of Stop on a run that trains, on the dashboard and on the
// graph's toolbar. off_policy: a SAC, TD3 or DQN run, which stops after a
// step. keeps_checkpoints: the run writes resume checkpoints (Keep resume
// checkpoints on its learner node is not 0), so its Stop saves one.
std::string StopHelp(bool off_policy, bool keeps_checkpoints);

}  // namespace cyxwiz::rl_dashboard
