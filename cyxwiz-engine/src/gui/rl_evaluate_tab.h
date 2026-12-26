#pragma once

// The Evaluate tab of the RL Training Dashboard (TOFIX273 4n): sets up an
// evaluation (core/rl/policy_evaluation), runs it on the Engine's background
// tasks, where it is listed and can be cancelled too, and draws what came out.
// The words are core/rl_evaluate_presentation's. Main thread only.

#include "../core/rl/evaluation_report.h"
#include "../core/rl/policy_playback.h"
#include "../core/rl_evaluate_presentation.h"
#include "../plugin/registries/plugin_environment_registry.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gui {

class RLEvaluateTab {
public:
    // A policy and where it came from
    struct Choice {
        std::shared_ptr<cyxwiz::rl::TrainedPolicy> policy;
        std::filesystem::path file;  // empty: this session's run
    };
    // One start of a condition, to play again
    struct Watched {
        Choice policy;
        Choice ghost;  // the policy it is compared with; without one its `policy` is null
        cyxwiz::rl::PolicyPlayback::EvaluatedStart start;
    };
    struct Host {
        std::function<Choice()> policy;  // the Engine's policy: the last run's, or a loaded one
        std::function<bool(const Watched& watched, std::string& error)> watch;
        std::function<void()> starting;  // an evaluation starts: what plays the policies lets go of them
    };

    RLEvaluateTab();
    ~RLEvaluateTab();  // asks a running evaluation to stop, and does not wait for it
    RLEvaluateTab(const RLEvaluateTab&) = delete;
    RLEvaluateTab& operator=(const RLEvaluateTab&) = delete;

    void SetHost(Host host) { host_ = std::move(host); }
    void Draw(bool training);
    // Asks a running evaluation to stop: a training run starts, which needs the device
    void Stop();
    // Stops an evaluation of an environment `uses` owns, and waits until it has let go of its copies
    // (its plugin is stopping)
    void StopIfUses(const std::function<bool(const std::string& environment_key)>& uses);

private:
    struct Job;
    // What the plugin and the evaluator say of the set-up, asked again when something changed
    struct Checked {
        uint64_t environments = ~0ull;  // the registry's change count
        std::string problem;            // why it cannot run
        std::string note;               // what the plugin cannot tell
        std::string own_settings;       // what each policy plays of its own
    };

    Choice First() const;
    void TakePolicy();  // the environment and its suggestions, when the policy changed
    void Check();
    cyxwiz::rl::EvaluationSpec Spec() const;
    void Start();

    void DrawSetUp(bool training);
    void DrawPolicies();
    void DrawConditions();
    void DrawEditor();
    void DrawRunning();
    void DrawResults();
    void Open(size_t condition);
    void DrawOpened();
    void DrawTable(bool can_open);
    void Load(Choice& into);
    void Export();

    Host host_;
    std::optional<Choice> chosen_;  // a file chosen here; absent: the Engine's policy
    Choice compare_;
    std::string load_error_;
    bool no_action_ = false, random_actions_ = false;
    std::vector<cyxwiz::rl_evaluate::Draft> drafts_;
    int episodes_ = 10;
    int first_seed_ = static_cast<int>(cyxwiz::rl_evaluate::kFirstSeed);

    // The first policy's environment, as its settings make it
    std::weak_ptr<cyxwiz::rl::TrainedPolicy> environment_of_;
    std::string environment_key_;
    uint64_t environment_at_ = ~0ull;
    cyxwiz::plugin::PluginEnvironmentInfo info_;
    std::string environment_error_;
    cyxwiz::plugin::PluginEnvironmentRegistry::Evaluation suggested_;
    Checked checked_;

    std::optional<size_t> editing_;  // the draft in the editor
    bool open_editor_ = false;

    std::shared_ptr<Job> job_;  // the last evaluation; its worker holds it too
    bool show_job_ = false;     // the results, not the set-up
    std::optional<size_t> opened_;
    cyxwiz::rl_evaluate::Opened open_;       // its episodes, made when it is opened
    std::vector<std::string> widest_ended_;  // by player: the widest text of its Ended column
    size_t shown_parts_ = ~size_t{0};  // what results_ was built from
    cyxwiz::rl_evaluate::Results results_;
    std::vector<std::vector<cyxwiz::rl::EvaluatedCondition>> parts_;
    std::string note_;  // where the report went, or why a start did not play
    bool note_failed_ = false;
};

}  // namespace gui
