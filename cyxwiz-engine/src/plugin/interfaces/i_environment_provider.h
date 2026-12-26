// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Environments for reinforcement learning (plugin API 1.4; reward terms,
// endings and measured quantities by name since 1.7). The Engine finds
// this through IPlugin::QueryInterface("IEnvironmentProvider") when the plugin
// starts (Training permission). The Engine is the learner: it asks for many
// copies of one environment, sends one action per copy and reads back what
// each copy observed and earned. The plugin only simulates.
//
// Every buffer is flat and row-major, one row per copy, so the Engine moves
// all copies' data in one piece per step:
//   observations [count x observation_size]  the info's observation groups, one after the other
//   actions      [count x action_size]       one number for each of the info's actions
//   rewards, terminated, truncated [count]

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::plugin {

// How the Engine draws a setting on the Environment node (plugin API 1.4).
// Every value travels as text:
//   Number   a typed number ("5", "0.1"), kept within [min, max] when min < max
//   Flag     "1" on, "0" off (a checkbox)
//   Choice   one option's value (a segmented control)
//   Choices  option values joined by "," ("rough,slopes"; empty: none), as chips
enum class PluginSettingKind { Number, Flag, Choice, Choices };

struct PluginSettingOption {
    std::string value;  // what the plugin reads ("rough")
    std::string label;  // what the user sees ("Rough")
};

// A setting the environment takes, as a graph node parameter would be.
struct PluginEnvironmentSetting {
    std::string key;            // "frame_skip"
    std::string label;          // "Frame skip"
    std::string default_value;  // "5"
    std::string description;    // what it changes
    PluginSettingKind kind = PluginSettingKind::Number;
    std::vector<PluginSettingOption> options{};  // Choice and Choices
    std::string section{};      // drawn under this heading with the others of it; empty: the main list
    double min = 0.0;           // Number: the range a typed value is kept in, when min < max
    double max = 0.0;
    std::string unit{};         // Number: shown after the value ("m/s", "%")
};

// A number the batch reports while it runs, shown on the RL Training
// Dashboard beside the return ("Difficulty", "0.35", "curriculum, rising").
struct PluginEnvironmentStat {
    std::string label;
    std::string value;
    std::string note;
};

// How the plugin's view names the copy it shows (IEnvironmentBatch::
// LabelShownCopy), each part optional: the line under the task's name
// ("Preview of update 1,580"), the view's status ("Training preview"), and
// rows put first in its live numbers ({"Networks of", "update 1,580"}).
struct PluginShownCopyLabel {
    std::string subtitle;
    std::string status;
    std::vector<std::pair<std::string, std::string>> rows;
    // The copy is a training's own: the view must not change it (no pushes,
    // throws or ground changes from the view), or training would learn them
    bool watch_only = false;
};

// One part of a step's reward (plugin API 1.7): its name ("forward") and,
// optional, a few words shown beside it ("travel_speed x 2"; UTF-8).
struct PluginEnvironmentRewardTerm {
    std::string name;
    std::string note;
};

// Something the environment can measure, by name (plugin API 1.7): a joint's
// position, a body's place, a room's temperature. Some are picked by name and
// read for every copy after each step (IEnvironmentBatch::SelectQuantities,
// ReadQuantities).
struct PluginEnvironmentQuantity {
    std::string name;         // stable, unique in the environment: "body/torso.position"
    std::string label;        // for people: "Torso position"
    std::string group;        // how a picker groups them: "Bodies"
    std::string description;
    int size = 1;             // numbers per copy, 1 or more
    std::string unit;         // the unit its numbers are in, as SI text: "m", "rad/s"; "1" for a
                              // number without one; empty when you do not know it
};

// Numbers of the observation that belong together, in its order.
struct PluginObservationGroup {
    std::string name;   // "Joint positions"; never empty
    int size = 1;       // how many numbers, 1 or more
    std::string unit{}; // the unit they are in, as SI text: "rad", "m/s"; empty: none, or several
    // False: only a value network may see them, while it trains. For what the
    // machine cannot sense where the policy will run (the friction of the
    // ground, a push). Such groups come after every group the policy sees.
    bool policy_sees = true;
};

// One number of an action. A number lies in [low, high]; a choice is one of
// `choices` options, given as its index from 0.
struct PluginEnvironmentAction {
    std::string name{};  // "Left hip"; may be empty
    std::string unit{};  // of a number, as SI text: "N m"; empty: none, or you do not know it
    float low = -std::numeric_limits<float>::infinity();  // infinite: no limit on that side
    float high = std::numeric_limits<float>::infinity();
    int choices = 0;     // 0: a number; 2 or more: a choice of that many
    std::vector<std::string> choice_names{};  // none, or one for each choice ("left", "right")
};

struct PluginEnvironmentInfo {
    std::string id;           // unique within the plugin ("InvertedPendulum-v5")
    std::string name;         // shown to the user ("Inverted Pendulum")
    std::string description;
    std::string category;     // "Classic Control", "Locomotion", ...

    // What a copy observes: the groups one after the other are its row of
    // PluginEnvironmentStepBuffers::observations.
    std::vector<PluginObservationGroup> observation;
    // What a copy is told to do each step, one number for each entry.
    std::vector<PluginEnvironmentAction> actions;

    int max_episode_steps = 0;  // an episode is truncated after this many steps; 0 = never
    double step_seconds = 0.0;  // simulated time one Step covers (for playback at real speed)
    // The plugin panel that shows a copy (IEnvironmentBatch::ShowCopy): the
    // Engine opens it when it plays a policy. Empty: no picture.
    std::string view_panel_id;
    std::vector<PluginEnvironmentSetting> settings;

    // Optional (plugin API 1.7): the parts a step's reward is the sum of, by
    // name. An environment that names them fills
    // PluginEnvironmentStepBuffers::reward_terms when the Engine gives that
    // buffer, and its batch says how many it writes
    // (IEnvironmentBatch::RewardTermCount); the dashboard then shows where
    // the return comes from. Empty: the reward is one number. A name is
    // never empty.
    std::vector<PluginEnvironmentRewardTerm> reward_terms;
    // Optional (plugin API 1.7): the reasons an episode can end before its
    // step limit, by name ("tipped_over"). An environment that names them
    // fills PluginEnvironmentStepBuffers::ended_by when the Engine gives that
    // buffer, and its batch says how many there are
    // (IEnvironmentBatch::EndingCount); the dashboard then shows how episodes
    // ended. A name is never empty.
    std::vector<std::string> endings;

    // Optional (plugin API 1.7): this environment runs a task built in the
    // graph (i_task_provider.h). The key of the setting that takes the task
    // document; the Engine fills it from the task nodes wired into the
    // Environment node and never draws it as a field. As GetEnvironments
    // lists such an environment it has no task yet, so its sizes may be 0;
    // DescribeEnvironment with the task gives them. The key need not be in
    // `settings` (it is never drawn), and no other setting may use it. Empty:
    // an ordinary environment.
    std::string task_setting{};

    // Optional (plugin API 1.7): what the environment can measure, by name.
    // The Engine reads the list from DescribeEnvironment.
    // A name is never empty and is there once; a size is 1 or more. An
    // environment that lists quantities implements
    // IEnvironmentBatch::SelectQuantities, QuantityWidth and ReadQuantities.
    // Empty: nothing can be read by name (the observation and the reward
    // still can).
    std::vector<PluginEnvironmentQuantity> quantities{};

    // Optional (plugin API 1.7): the batch implements
    // IEnvironmentBatch::RestartCopies, so the Engine can end a copy's
    // episode itself: a task can then have endings written in Python. False:
    // the Engine refuses a task with one.
    bool restarts_copies = false;

    // Numbers in a copy's observation, and those of them the policy sees
    int ObservationSize() const { return Observed(false); }
    int PolicyObservationSize() const { return Observed(true); }
    // Numbers in a copy's action
    int ActionSize() const { return static_cast<int>(actions.size()); }
    // Whether an action is one choice and nothing else, and of how many
    bool OneChoice() const { return actions.size() == 1 && actions[0].choices > 0; }
    int ChoiceCount() const { return OneChoice() ? actions[0].choices : 0; }
    // Each action's lowest and highest number
    std::vector<float> ActionLow() const { return Limits(&PluginEnvironmentAction::low); }
    std::vector<float> ActionHigh() const { return Limits(&PluginEnvironmentAction::high); }

private:
    int Observed(bool policy) const {
        int64_t size = 0;
        for (const auto& group : observation)
            if (group.policy_sees || !policy) size += group.size;
        return static_cast<int>(std::min<int64_t>(size, std::numeric_limits<int>::max()));
    }
    std::vector<float> Limits(float PluginEnvironmentAction::*limit) const {
        std::vector<float> out(actions.size());
        for (size_t i = 0; i < actions.size(); ++i) out[i] = actions[i].*limit;
        return out;
    }
};

// Where Step writes. final_observations holds, for each copy that ended in
// this Step (terminated or truncated), the observation it ended on; the row
// of `observations` is then already the first observation of its next
// episode. Rows of copies that did not end are left as they were.
struct PluginEnvironmentStepBuffers {
    float* observations = nullptr;
    float* rewards = nullptr;
    uint8_t* terminated = nullptr;  // 1: the episode reached a terminal state
    uint8_t* truncated = nullptr;   // 1: the episode was cut (step limit)
    // A copy that ends both ways reports terminated: the trainer bootstraps a cut
    // episode from its last observation only when it was not terminated (as
    // Stable-Baselines3 reads Gymnasium's flags).
    float* final_observations = nullptr;
    // Plugin API 1.7. Null unless the environment's info names reward terms
    // and the caller wants them. [count x info.reward_terms.size()]: each
    // term's part of this step's reward, weight included, so a row adds up
    // to the copy's reward.
    float* reward_terms = nullptr;
    // Plugin API 1.7. Null unless the environment's info names endings and
    // the caller wants them. [count]: for a copy that terminated in this
    // Step, the index in info.endings of the reason; -1 otherwise (it goes
    // on, or it was cut at the step limit).
    int32_t* ended_by = nullptr;
};

// Copies of one environment. It is the plugin's object but stands alone: it
// must not use the plugin object, because it may outlive the plugin's
// OnShutdown (the Engine keeps the library loaded until Release). One
// thread at a time calls it.
class IEnvironmentBatch {
public:
    virtual int Count() const = 0;
    virtual int ObservationSize() const = 0;
    virtual int ActionSize() const = 0;

    // Starts every copy. Copy i's randomness comes from (seed, i) alone, so a
    // seed gives the same runs whatever the number of threads. Writes
    // [count x observation_size].
    virtual bool Reset(uint64_t seed, float* observations) = 0;

    // Applies one action per copy and advances every copy by one step. A
    // copy whose episode ends starts its next episode in the same call.
    // False: the step failed; LastError says why.
    virtual bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) = 0;

    virtual std::string LastError() const = 0;

    // Optional: shows copy `copy` in the plugin's own view (the MuJoCo
    // plugin's viewport) as later Resets and Steps move it, until
    // ShowCopy(-1) or Release. False: these environments have no picture
    // (the Engine then draws what it can, or says there is no view).
    virtual bool ShowCopy(int /*copy*/) { return false; }

    // Frees the batch inside the plugin's own module.
    virtual void Release() = 0;

    // Optional: numbers about the copies so far (a curriculum's level, how
    // many episodes ended in a fall), read between steps for the dashboard.
    // Declared last, so the order of the earlier functions stays as it was.
    virtual std::vector<PluginEnvironmentStat> Stats() const { return {}; }

    // Optional: how the view names the copy ShowCopy shows (the Engine's
    // training preview, or a training copy). ShowCopy starts it empty: the
    // view's own words. Declared last, like Stats.
    virtual void LabelShownCopy(const PluginShownCopyLabel& /*label*/) {}

    // Optional: shows copy `copy` see-through in the plugin's view, beside the
    // copy another batch shows (ShowCopy), as later Resets and Steps move it,
    // until ShowCopyAsGhost(-1, "") or Release: a second policy to compare.
    // `name` names it in the view (the policy). False: the view draws no
    // ghost. Declared last, like LabelShownCopy.
    virtual bool ShowCopyAsGhost(int /*copy*/, const std::string& /*name*/) { return false; }

    // Plugin API 1.7: how many numbers per copy Step writes into
    // PluginEnvironmentStepBuffers::reward_terms. A batch whose environment
    // names reward terms returns their number; the Engine refuses a batch
    // whose number is not the description's, so a Step never writes past the
    // Engine's buffer. Default: none. Declared last, like ShowCopyAsGhost.
    virtual int RewardTermCount() const { return 0; }

    // Plugin API 1.7: how many endings Step's ended_by counts (the largest
    // index it writes, plus one). Checked against the description like
    // RewardTermCount. Default: none. Declared last.
    virtual int EndingCount() const { return 0; }

    // Plugin API 1.7, named quantities (PluginEnvironmentInfo::quantities).
    // Called by the thread that steps; the buffers are the Engine's; values
    // are float, in each quantity's unit. Declared last, like EndingCount.
    //
    // SelectQuantities: once, before the first Reset. The quantities
    // ReadQuantities gives, by name, in this order, for as long as the batch
    // lives. Resolve the names here, so that reading copies numbers only.
    // False (LastError says why) for a name the environment lacks. The
    // Engine asks only for names the description lists, each once.
    virtual bool SelectQuantities(const std::vector<std::string>& /*names*/) { return false; }
    // The numbers per copy of the selection: the sizes of the selected
    // quantities, added up. The Engine refuses a batch whose width is not
    // the description's, so ReadQuantities never writes past its buffers.
    virtual int QuantityWidth() const { return 0; }
    // After a Reset or a Step that returned true. `values` is [count x
    // QuantityWidth()]: each copy's values now (for a copy whose episode
    // ended in the last Step: its new episode's start). `final_values` (may
    // be null), the same shape: for each copy whose episode ended in the
    // last Step, the values that episode ended on; the rows of the other
    // copies are left as they were (the rule of final_observations).
    virtual bool ReadQuantities(float* /*values*/, float* /*final_values*/) { return false; }

    // Plugin API 1.7 (PluginEnvironmentInfo::restarts_copies): ends the
    // episode of each copy with which[i] != 0 and starts its next one, as
    // Step does for an episode that reached a terminal state: your counts
    // and your view see an episode that ended, and the copy's randomness
    // stays its own. Called at most once after a Step that returned true, by
    // the thread that steps, only for copies whose episode went on in that
    // Step. `which` is [count]; `observations` is [count x
    // observation_size]: write the marked copies' first observations and
    // leave the other rows. ReadQuantities then gives the marked copies' new
    // start and, as final values, what they ended on. False: LastError says
    // why. Declared last, like ReadQuantities.
    virtual bool RestartCopies(const uint8_t* /*which*/, float* /*observations*/) { return false; }

protected:
    ~IEnvironmentBatch() = default;
};

struct PluginEnvironmentCreateResult {
    IEnvironmentBatch* batch = nullptr;  // null: error says why
    std::string error;
};

class IEnvironmentProvider {
public:
    virtual ~IEnvironmentProvider() = default;

    virtual std::vector<PluginEnvironmentInfo> GetEnvironments() = 0;

    // count copies of environment `id`. Settings it does not name keep their
    // defaults; a value it cannot use is an error, not a silent default.
    virtual PluginEnvironmentCreateResult CreateEnvironments(const std::string& id,
                                                             const std::map<std::string, std::string>& settings,
                                                             int count) = 0;

    // Environment `id` as it is with these settings: what it observes may
    // follow them (an extra observation switched on). Default: as
    // GetEnvironments lists it. False with error: no such environment, or the
    // settings are not valid. Declared last, so the order of the earlier
    // functions stays as it was.
    virtual bool DescribeEnvironment(const std::string& id, const std::map<std::string, std::string>& /*settings*/,
                                     PluginEnvironmentInfo& info, std::string& error) {
        for (const auto& listed : GetEnvironments()) {
            if (listed.id == id) {
                info = listed;
                return true;
            }
        }
        error = "No environment " + id + ".";
        return false;
    }
};

} // namespace cyxwiz::plugin
