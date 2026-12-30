#pragma once

// Plugin environments for reinforcement learning (plugin/environment_api.h),
// and the Engine's own (builtin/classic_control_environments, provider id
// "cyxwiz.builtin", registered when the registry is first used).
// Keyed by "<plugin id>:<environment id>". A batch the Engine creates keeps
// its plugin's library loaded until the batch goes, so a training run survives
// the plugin being disabled under it.

#include "../../core/rl/engine_terms.h"
#include "../environment_client.h"
#include "../environment_state_api.h"
#include "../interfaces/i_environment_evaluation_provider.h"
#include "../interfaces/i_environment_provider.h"
#include "../interfaces/i_environment_rules_provider.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::plugin {

// The Engine's handle on copies of one plugin environment. Calls into the
// plugin are crash-isolated: a crash comes back as an error. A task's Python
// terms (core/rl/engine_terms.h) run here, inside Step: Info names them with
// the environment's own reward terms, and the plugin does not know of them.
class EnvironmentBatch {
public:
    ~EnvironmentBatch();
    EnvironmentBatch(const EnvironmentBatch&) = delete;
    EnvironmentBatch& operator=(const EnvironmentBatch&) = delete;

    const std::string& Key() const { return key_; }
    const std::string& PluginId() const { return plugin_id_; }
    const PluginEnvironmentInfo& Info() const { return info_; }
    int Count() const { return count_; }
    int ObservationSize() const { return info_.ObservationSize(); }
    int ActionSize() const { return info_.ActionSize(); }

    bool Reset(uint64_t seed, float* observations, std::string& error);
    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out, std::string& error);
    // Shows one copy in the plugin's own view (-1: stop showing). False when
    // the environment has no picture, or the plugin failed (error says why).
    bool ShowCopy(int copy, std::string& error);
    // The batch's own numbers for the dashboard (none when it has none or
    // fails), and what the task's Python terms cost
    std::vector<PluginEnvironmentStat> Stats() const;
    // How the view names the shown copy (a plugin without it ignores it)
    void LabelShownCopy(const PluginShownCopyLabel& label);
    // Shows one copy see-through beside the shown one (-1: stop), named
    // `name`. False when the view draws no ghost, or the plugin failed (error
    // says why).
    bool ShowCopyAsGhost(int copy, const std::string& name, std::string& error);

    // Named quantities (PluginEnvironmentInfo::quantities). Once, before the
    // first Reset: the quantities ReadQuantities gives, in this order (a
    // task's Python terms select theirs when the batch is made). False with
    // the reason: a name the environment does not list, one given twice, a
    // second selection, one after a Reset, more than kMaxQuantityNumbers
    // numbers per copy, or a plugin that refuses or makes a selection of
    // another width than its description's sizes give.
    static constexpr int kMaxQuantityNumbers = 1 << 20;
    bool SelectQuantities(const std::vector<std::string>& names, std::string& error);
    // Numbers per copy of the selection (0 without one), and each selected
    // quantity's size, in the order given
    int QuantityWidth() const { return quantity_width_; }
    const std::vector<int>& QuantitySizes() const { return quantity_sizes_; }
    // After a Reset or a Step: each copy's values now [count x width] and,
    // in `final_values` (may be null), the values each copy that ended in
    // the last Step ended on (other rows are left). Without a selection it
    // writes nothing and is true. False before the first Reset.
    bool ReadQuantities(float* values, float* final_values, std::string& error);

    // PluginEnvironmentInfo::restarts_copies: ends the episode of each copy
    // with which[i] != 0 after a Step it went on in, and writes its next one's
    // first observation, in a batch without Python terms (with them, Step does
    // it for the copies their endings end). False with the reason.
    bool RestartCopies(const uint8_t* which, float* observations, std::string& error);

    // The copies in the middle of their episodes, as bytes of the plugin's own
    // (plugin/environment_state_api.h), for a training that goes on later.
    // CanSaveState: the plugin offers it and the task has no Python terms,
    // whose code may remember what no one can save. SaveState: after a
    // Reset, a Step, a RestartCopies or a RestoreState that returned true.
    // False with the reason: the plugin's, or that it gave no bytes, a piece
    // at no address or more than kMaxStateBytes. Nothing is refused after
    // it. RestoreState: bytes SaveState gave for a batch of the same key,
    // settings and count; the next Step then gives what the saved batch's
    // would have. False with the reason. Without bytes the plugin is not
    // asked and the copies are as they were. Else they are in no known
    // state: Step, RestartCopies, ReadQuantities and SaveState are refused
    // until a Reset returned true (the view's calls and Stats still reach
    // the plugin).
    static constexpr uint64_t kMaxStateBytes = uint64_t{1} << 30;
    const std::string& TrainingWorld() const { return training_world_; }
    bool CanSaveState() const { return state_.save != nullptr && !terms_; }
    bool SaveState(std::vector<uint8_t>& state, std::string& error);
    bool RestoreState(const std::vector<uint8_t>& state, std::string& error);

private:
    friend class PluginEnvironmentRegistry;
    EnvironmentBatch();
    // One call into the plugin. False with the reason: the plugin's own
    // words, or that it did not `what` ("step").
    template <class Call> bool Run(const char* what, Call&& call, std::string& error);
    template <class With> PluginReply Ask(const char* question, const With& with, std::string& words) const;
    bool Show(const char* question, const text::BatchQuestion& with, std::string& error);
    bool ResetPlugin(uint64_t seed, float* observations, std::string& error);
    bool StepPlugin(const float* actions, const PluginEnvironmentStepBuffers& out, std::string& error);
    bool RestartPlugin(const uint8_t* which, float* observations, std::string& error);

    std::string key_;
    std::string plugin_id_;
    PluginEnvironmentInfo info_;
    int count_ = 0;
    int quantity_width_ = 0;
    std::vector<int> quantity_sizes_;
    bool quantities_selected_ = false;
    bool started_ = false;  // a Reset or a RestoreState returned true
    bool lost_ = false;     // a RestoreState was refused: the copies wait for a Reset
    std::unique_ptr<rl::EngineTermRun> terms_;  // null: the task has no Python terms
    std::string training_world_;
    CyxwizEnvironmentState state_{};            // save null: the plugin does not offer its copies' state
    const CyxwizEnvironmentBatch* batch_ = nullptr;
    std::shared_ptr<void> library_lease_;  // declared last: released after the batch
};

class PluginEnvironmentRegistry {
public:
    static PluginEnvironmentRegistry& Instance();

    PluginEnvironmentRegistry(const PluginEnvironmentRegistry&) = delete;
    PluginEnvironmentRegistry& operator=(const PluginEnvironmentRegistry&) = delete;

    struct Environment {
        std::string key;  // "<plugin id>:<environment id>"
        std::string plugin_id;
        PluginEnvironmentInfo info;
    };

    // Adds the environments a plugin lists; one the Engine cannot use, or has
    // already, is left out with a warning. library_lease keeps the plugin's
    // library loaded while a batch lives (may be null in tests).
    PluginOffer Register(const std::string& plugin_id, const CyxwizEnvironmentApi* api, std::shared_ptr<void> library_lease);
    void RemoveByPlugin(const std::string& plugin_id);

    // As registered, without their quantities (there can be hundreds): Describe
    // gives them
    std::vector<Environment> Environments() const;
    bool Find(const std::string& key, Environment& out) const;
    // The environment as these settings make it (what it observes may follow
    // them; the question "describe"), the task's Python terms
    // (rl::kEngineTermsSetting, which the plugin is not handed) included. False
    // with the reason.
    bool Describe(const std::string& key, const std::map<std::string, std::string>& settings, Environment& out,
                  std::string& error) const;

    // An environment's rules in words, as these settings make them
    struct Rules {
        PluginEnvironmentInfo info;  // as its plugin describes it, without the task's Python terms
        bool described = false;      // the plugin gave `rules`, and they fit `info`
        PluginEnvironmentRules rules;
        std::string problem;         // why the plugin's rules are not here (it failed, or gave wrong ones);
                                     // empty without `described`: the plugin offers none
        std::vector<rl::EngineTerm> engine_terms;  // the task's Python terms, which the Engine runs
    };
    // False with the reason when the environment itself cannot be described (as
    // Describe); a plugin that gives no rules, or wrong ones, is still true.
    bool DescribeRules(const std::string& key, const std::map<std::string, std::string>& settings, Rules& out,
                       std::string& error) const;

    // What the plugin says of testing a policy trained with these settings
    struct Evaluation {
        bool described = false;  // the plugin gave `evaluation`, and it fits the environment
        PluginEnvironmentEvaluation evaluation;
        std::string problem;     // as Rules::problem
    };
    // False and true as DescribeRules
    bool DescribeEvaluation(const std::string& key, const std::map<std::string, std::string>& settings, Evaluation& out,
                            std::string& error) const;

    // Whether training covered a condition, as the plugin says
    struct Coverage {
        bool known = false;  // the plugin answered
        PluginTrainingCoverage coverage;
        std::string problem;  // as Rules::problem
    };
    // Both are whole settings
    Coverage CompareWithTraining(const std::string& key, const std::map<std::string, std::string>& trained,
                                 const std::map<std::string, std::string>& played) const;
    size_t GetCount() const;
    // Counts every environment added and every plugin's removed: what was read
    // before a change of this number is out of date
    uint64_t Changes() const;

    // count copies of the environment. Null with the reason when the key is
    // unknown, the plugin refuses or crashes, or the batch it returns does
    // not match what it describes for these settings.
    std::unique_ptr<EnvironmentBatch> Create(const std::string& key, const std::map<std::string, std::string>& settings,
                                             int count, std::string& error);

private:
    PluginEnvironmentRegistry();

    struct Registered {
        Environment environment;
        EnvironmentClient client;
    };
    // As Describe, without the task's Python terms; `settings` are the plugin's
    bool DescribePlugin(const std::string& key, const std::map<std::string, std::string>& settings, Environment& out,
                        std::string& error) const;

    // A copy, whose client keeps the library loaded while the plugin is called. False with the reason: not here
    bool Entry(const std::string& key, Registered& out, std::string& error) const;

    mutable std::mutex mutex_;
    std::map<std::string, Registered> environments_;
    uint64_t changes_ = 0;
};

// What one step's named parts get wrong, for `copies` copies of an environment
// that names `reward_terms` terms and `endings` endings; empty when nothing.
// A copy's terms add up to its reward (within what float sums of their sizes
// allow), a copy is ended by an ending the environment names or by none (-1),
// and only a copy that terminated names one. `terms` is [copies x
// reward_terms] and `ended_by` [copies]; either may be null when the
// environment names none. The task check (core/rl/task_check.h) runs it on every step.
std::string EnvironmentStepProblem(int copies, int reward_terms, int endings, const float* rewards,
                                   const uint8_t* terminated, const float* terms, const int32_t* ended_by);

} // namespace cyxwiz::plugin
