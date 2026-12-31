#pragma once

// Task terms the Engine runs itself (TOFIX258): a reward, an observation or an
// ending whose code is in a Python bundle, beside the term kinds of the environment's plugin. The
// plugin never sees one: its task document has them taken out, they travel
// in the environment's settings under kEngineTermsSetting, and the registry's
// environment batch (plugin/registries/plugin_environment_registry) is the
// one place that runs them, so training, policy playback and the stress test
// all do. Nothing here knows Python: the code behind a kind is reached
// through IEngineTerms, which a test can script.

#include "task_document.h"
#include "../../plugin/interfaces/i_environment_provider.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// The environment setting the registry keeps for itself; a plugin is never
// handed it.
inline constexpr const char* kEngineTermsSetting = "cyxwiz.engine_terms";
// A task term of this kind is the Engine's: "py:<bundle id>/<Name>"
inline constexpr const char* kPythonTermPrefix = "py:";
bool IsEngineTermKind(const std::string& kind);
// The weight every reward term has; a term's own setting cannot take the name
inline constexpr const char* kTermWeight = "weight";

// A setting a kind declares
struct EngineTermParameter {
    enum class Kind { Number, Integer, Flag, Text, Choice, Quantity };
    std::string name;
    Kind kind = Kind::Number;
    std::string default_value{};
    std::string description{};
    std::vector<std::string> choices{};  // Choice
    int size = 0;                        // Quantity: how many numbers per copy it needs (0: any)
};

// One kind of term that can be picked
struct EngineTermKind {
    std::string id;     // "py:project.hopper.terms/Upright"
    int group = 1;      // the task document's group (0: observations, 1: rewards, 2: ends)
    int size = 1;       // numbers it gives per copy (a reward or an ending: 1)
    std::string label;  // "Upright"
    std::string description{};
    std::string provider{};      // the bundle's id ("project.hopper.terms")
    std::string version{};
    std::string content_hash{};  // of its code
    std::string code_path{};     // the file its code is in
    std::string entry{};         // the class in it
    bool approved = false;       // its code may run on this PC
    bool changed = false;        // not approved, but other code of this bundle was
    std::vector<EngineTermParameter> parameters{};
    // What is wrong with these settings, in words that begin with the setting's name; empty: nothing
    std::function<std::string(const std::map<std::string, std::string>&)> check{};
};

// A term of a task, ready to be made
struct EngineTerm {
    EngineTermKind kind;
    std::string name;  // the user's
    double weight = 1.0;
    std::map<std::string, std::string> settings{};  // as text; what the user left empty is not here
};

// One step of every copy, as a term reads it. For a copy whose episode ended
// in the step, every row is the one it ended on. A copy at the start of an
// episode (an observation is asked for then too) has taken no action: zeros,
// and neither flag. An ending is asked first, with the flags the environment's
// own endings and step limit set; the rewards and the observations after it see
// the copies it ended as terminated. The memory is the caller's and good only
// during the call.
struct EngineTermStep {
    struct Quantity {
        std::string name;
        int size = 1;
        const float* values = nullptr;  // [copies x size]
    };
    int copies = 0;
    double seconds = 0.0;  // one step's length (0: the environment does not say)
    std::vector<Quantity> quantities{};
    const float* actions = nullptr;  // [copies x action_size]
    int action_size = 0;
    const float* observations = nullptr;  // [copies x observation_size]
    int observation_size = 0;
    const float* terminated = nullptr;  // [copies], 0 or 1
    const float* truncated = nullptr;   // [copies], 0 or 1
};

// The code behind a run's terms. One thread at a time calls it.
class IEngineTerms {
public:
    virtual ~IEngineTerms() = default;
    // What each term of the group answers for the step, the terms one after
    // another in the task's order, each [copies x its size]; a reward before
    // its weight; an ending 1 for a copy it ends and 0 for one that goes on.
    // False with the reason, which names the term.
    virtual bool Answer(const EngineTermStep& step, int group, float* answers, std::string& error) = 0;
};
using EngineTermsMaker =
    std::function<std::unique_ptr<IEngineTerms>(const std::vector<EngineTerm>& terms, std::string& error)>;

// The kinds there are now, and what makes their code ready to run. Any thread.
class EngineTermRegistry {
public:
    static EngineTermRegistry& Instance();

    // The whole list, replacing the last one (the Python bundles were read again)
    void Set(std::vector<EngineTermKind> kinds, EngineTermsMaker maker);
    std::vector<EngineTermKind> Kinds() const;  // by label
    bool Find(const std::string& id, EngineTermKind& out) const;
    uint64_t Changes() const;  // grows with every Set
    std::unique_ptr<IEngineTerms> Make(const std::vector<EngineTerm>& terms, std::string& error) const;

private:
    mutable std::mutex mutex_;
    std::vector<EngineTermKind> kinds_;
    EngineTermsMaker maker_;
    uint64_t changes_ = 0;
};

// ---- Out of the task

// The task as its plugin gets it, and the Engine's terms of it
struct SplitTask {
    TaskDocument plugin;
    std::string engine_terms{};  // the value of kEngineTermsSetting; empty: the task has none
    int engine_term_count = 0;
    // Where each term of the plugin's document is in the whole one, by group
    std::array<std::vector<int>, kTaskGroupCount> places{};
};
// The Engine's terms are written with their numbers worked out: a value that
// takes a task setting is the number it comes to.
SplitTask SplitTaskDocument(const TaskDocument& document);

// What is wrong with the Engine's terms of a task before the environment is
// known: a kind that is not here, code that is not approved, a setting out of
// its range, a quantity that is not picked. The first one, or an empty
// message. With the environment (it may be null), also a quantity it does not
// measure, or measures in another size than the term needs.
TaskProblem FindEngineTermProblem(const TaskDocument& document,
                                  const plugin::PluginEnvironmentInfo* environment = nullptr);

// ---- In a run

// The terms of kEngineTermsSetting's text. False with the reason, which
// names the term at fault. Empty text: no terms.
bool ReadEngineTerms(const std::string& text, std::vector<EngineTerm>& terms, std::string& error);

// The text with the version and the hash of each term's code as it is now:
// what a training run keeps with its policy. Empty text stays empty.
std::string StampEngineTerms(const std::string& text);
// One line when the code of a stamped term is no longer the code it was
// stamped with; empty when it is (or the text was never stamped).
std::string EngineTermsCodeChange(const std::string& text);
// The rewards and endings of one setting's text with the observations of another's; empty: neither has any
std::string MixEngineTerms(const std::string& task_of, const std::string& observations_of);

// What a run says when a term's code fails: "Reward '<name>' failed: ", then
// where and why; lines after the first are the code's own words.
std::string TermFailedWords(const EngineTerm& term);
// The term such a message is about; no name: it is about something else.
struct FailedTerm {
    int group = -1;
    std::string name{};
};
FailedTerm FindFailedTerm(const std::string& message);

// An environment's terms in its description and in its steps. Made by the
// registry's environment batch.
class EngineTermRun {
public:
    // What the terms add to an environment as its plugin describes it: the
    // observation terms' numbers after its observation, the reward terms' and
    // the endings' names after its own (an environment that names none gets
    // one for its own reward, or its own endings). False with the reason,
    // which names the term: a quantity this environment does not measure, or
    // measures in another size than the term needs, or an ending where the
    // plugin restarts no copy by itself.
    static bool Describe(const std::vector<EngineTerm>& terms, plugin::PluginEnvironmentInfo& info, std::string& error);

    // `described`: the environment after Describe; `plugin`: before it. Makes the terms' code ready. Null
    // with the reason.
    static std::unique_ptr<EngineTermRun> Create(std::vector<EngineTerm> terms,
                                                 const plugin::PluginEnvironmentInfo& described,
                                                 const plugin::PluginEnvironmentInfo& plugin, int copies,
                                                 std::string& error);

    // The quantities to select, none twice
    const std::vector<std::string>& Quantities() const { return quantity_names_; }

    using Reset = std::function<bool(float* observations, std::string& error)>;
    using Step = std::function<bool(const plugin::PluginEnvironmentStepBuffers& out, std::string& error)>;
    using ReadQuantities = std::function<bool(float* values, float* final_values, std::string& error)>;
    using Restart = std::function<bool(const uint8_t* which, float* observations, std::string& error)>;
    // The first observation of every copy: the plugin's, then the observation terms'
    bool RunReset(float* observations, const Reset& reset, const ReadQuantities& read, std::string& error);
    // One step: the plugin's, its quantities, then each term once, group by
    // group in the task's order. The endings first: a copy that none of the
    // plugin's own terminated terminates by the first that answers 1, and the
    // plugin restarts it (one cut at the step limit in this step restarted
    // already). Then weight x answer of a reward is added to the copy's reward
    // and is the term's column, after the plugin's. An observation term's numbers follow
    // the plugin's observation; when copies ended it is asked once more, for
    // the first observation of their next episodes. Two answers to one
    // question stop the run: a reward or an ending is asked twice in the first
    // step, an observation at the first reset and in the first step.
    bool RunStep(const float* actions, const plugin::PluginEnvironmentStepBuffers& out, const Step& step,
                 const ReadQuantities& read, const Restart& restart, std::string& error);

    // What the terms cost, for the dashboard (no label before the second step)
    plugin::PluginEnvironmentStat Cost() const;

private:
    EngineTermRun() = default;
    // Each group is checked independently on its first real step.
    struct Group {
        std::vector<EngineTerm> terms;
        int width = 0;               // numbers per copy of all of them
        std::vector<float> answers;  // term after term, each [copies x its size]
        bool check_first_step = true;
    };
    Group& Of(int group);
    // Asks a group's terms, adding the time it took to `seconds`
    bool Ask(int group, std::string& error, double* seconds, bool reset = false);
    bool AskOnce(int group, std::vector<float>& answers, std::string& error);
    // Each copy's quantities as the terms are shown them: the values now, or
    // (the flags given) for a copy that ended the values it ended on
    void ShowQuantities(const uint8_t* terminated, const uint8_t* truncated);
    // A copy's plugin observation, then the terms' numbers, into a wide row
    // Into the plugin's narrower rows, what the caller's rows hold where the plugin's numbers go: one the
    // plugin does not write stays as the caller left it, as without terms
    static void TakeRows(const float* rows, size_t wide, size_t copies, size_t narrow, std::vector<float>& plugin_rows);
    // A row as the environment is described: what the policy sees of the
    // plugin's, the terms' answers, then what only a value network may see
    void WriteObservation(const float* plugin_row, size_t copy, float* row) const;
    // The plugin's part of such rows, for every copy
    void TakeObservations(const float* rows, std::vector<float>& plugin_rows) const;

    // The endings' part of a step: which copies they end, and their restart
    bool EndCopies(const plugin::PluginEnvironmentStepBuffers& out, const plugin::PluginEnvironmentStepBuffers& plugin_out,
                   const Restart& restart, double& seconds, std::string& error);

    Group observing_, rewarding_, ending_;
    bool check_first_reset_ = true;
    std::unique_ptr<IEngineTerms> code_;
    int copies_ = 0;
    int plugin_terms_ = 0;
    int plugin_endings_ = 0;
    int endings_before_ = 0;  // the ones named before these: the plugin's, or the environment's own
    int columns_ = 0;  // reward terms a copy as described: the plugin's (or its own reward), then these
    int observation_size_ = 0;  // the plugin's
    int policy_size_ = 0;       // of those, the ones the policy sees
    int action_size_ = 0;
    double seconds_ = 0.0;
    std::vector<std::string> quantity_names_;
    std::vector<int> quantity_sizes_;
    int quantity_width_ = 0;
    // Sized once: the plugin's narrower columns, and what the terms are shown
    std::vector<float> plugin_columns_;       // [copies x the plugin's reward terms]
    std::vector<float> plugin_observations_;  // [copies x the plugin's observation], after the step
    std::vector<float> final_observations_;   // and what ended copies ended on
    std::vector<float> observations_;         // as the terms are shown them
    std::vector<float> actions_;              // for a first observation: zeros for a copy that starts
    std::vector<float> quantities_;           // [copies x width], as the plugin gives them
    std::vector<float> final_quantities_;
    std::vector<float> shown_quantities_;     // quantity after quantity, each [copies x its size]
    std::vector<float> terminated_, truncated_;
    std::vector<uint8_t> restarted_;          // the copies a term ended in this step
    EngineTermStep shown_{};                  // the view of these buffers; its actions are each step's
    double terms_seconds_ = 0.0;
    double step_seconds_ = 0.0;
    uint64_t steps_ = 0;
};

}  // namespace cyxwiz::rl
