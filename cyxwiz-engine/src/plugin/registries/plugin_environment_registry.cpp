#include "plugin_environment_registry.h"
#include "../environment_world_api.h"

#include "../../core/extension_node_contract.h"
#include "../builtin/classic_control_environments.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <string_view>

namespace cyxwiz::plugin {

namespace {

// The first name that is there twice; empty when each is there once. No name is no repetition.
template <class T, class Name> std::string Twice(const std::vector<T>& list, Name name) {
    std::set<std::string_view> seen;
    for (const auto& one : list)
        if (const std::string& its = std::invoke(name, one); !its.empty() && !seen.insert(its).second) return its;
    return {};
}

// What makes what it observes or is told to do unusable; empty when nothing
std::string SpacesProblem(const PluginEnvironmentInfo& info) {
    if (info.observation.empty()) return "it observes nothing";
    bool value_only = false;
    int64_t observed = 0;
    for (const auto& group : info.observation) {
        if (group.name.empty()) return "a group of its observation has no name";
        if (group.size < 1) return "the observation group '" + group.name + "' has no numbers (its size must be 1 or more)";
        if (group.policy_sees && value_only)
            return "the observation group '" + group.name + "' comes after one the policy does not see";
        value_only = value_only || !group.policy_sees;
        observed += group.size;
    }
    if (const auto name = Twice(info.observation, &PluginObservationGroup::name); !name.empty())
        return "two observation groups are named '" + name + "'";
    if (!info.observation.front().policy_sees) return "its policy sees nothing";
    if (observed > std::numeric_limits<int>::max()) return "it observes more numbers than can be counted";
    if (info.actions.empty()) return "it takes no action";
    if (const auto name = Twice(info.actions, &PluginEnvironmentAction::name); !name.empty())
        return "two actions are named '" + name + "'";
    for (size_t i = 0; i < info.actions.size(); ++i) {
        const auto& action = info.actions[i];
        const std::string which = action.name.empty() ? "action " + std::to_string(i) : "the action '" + action.name + "'";
        if (action.choices != 0 && action.choices < 2) return which + " needs 2 or more choices";
        // (a limit that is no number, or infinite on the wrong side, does not get here: text::UnwritableLimits)
        if (action.low > action.high) return which + " has its low limit above its high one";
        if (!action.choice_names.empty() && action.choice_names.size() != static_cast<size_t>(action.choices))
            return which + " names " + std::to_string(action.choice_names.size()) + " of its " +
                   std::to_string(action.choices) + " choices";
    }
    return {};
}

// What makes an environment usable at all; empty when it is. `listed`: as the plugin lists it, where
// an environment whose task comes from the graph has no task yet, and so no sizes.
std::string InfoProblem(const PluginEnvironmentInfo& info, bool listed) {
    if (info.id.empty()) return "it has no id";
    if (info.max_episode_steps < 0) return "its episode limit is below 0";
    if (info.step_seconds < 0.0) return "its step takes less than 0 s";
    for (const auto& setting : info.settings) {
        if (setting.key.empty()) return "a setting has no key";
        if (setting.min > setting.max) return "the setting '" + setting.key + "' has its min above its max";
    }
    if (const auto key = Twice(info.settings, &PluginEnvironmentSetting::key); !key.empty())
        return "two settings have the key '" + key + "'";
    for (const auto& term : info.reward_terms)
        if (term.name.empty()) return "a reward term has no name";
    if (const auto name = Twice(info.reward_terms, &PluginEnvironmentRewardTerm::name); !name.empty())
        return "two reward terms are named '" + name + "'";
    for (const auto& ending : info.endings)
        if (ending.empty()) return "an ending has no name";
    if (const auto name = Twice(info.endings, std::identity{}); !name.empty()) return "two endings are named '" + name + "'";
    for (const auto& q : info.quantities) {
        if (q.name.empty()) return "a quantity has no name";
        if (q.size < 1) return "the quantity '" + q.name + "' has no numbers (its size must be 1 or more)";
    }
    if (const auto name = Twice(info.quantities, &PluginEnvironmentQuantity::name); !name.empty())
        return "two quantities are named '" + name + "'";
    if (listed && !info.task_setting.empty()) return {};
    return SpacesProblem(info);
}

// What makes rules wrong for the environment they are about; empty when they fit
std::string RulesProblem(const PluginEnvironmentRules& rules, const PluginEnvironmentInfo& info) {
    int64_t observed = 0, acted = 0;
    for (const auto& rule : rules.rules) {
        if (rule.name.empty()) return "a rule has no name";
        if (rule.size < 1) return "the rule '" + rule.name + "' covers no numbers (its size must be 1 or more)";
        if (rule.kind == PluginRuleKind::Observation) observed += rule.size;
        if (rule.kind == PluginRuleKind::Action) acted += rule.size;
    }
    // No rule of a kind: the plugin does not describe it, which is not wrong
    if (observed > 0 && observed != info.ObservationSize())
        return "its observation rules cover " + std::to_string(observed) + " numbers, but the environment observes " +
               std::to_string(info.ObservationSize());
    if (acted > 0 && acted != info.ActionSize())
        return "its action rules cover " + std::to_string(acted) + " numbers, but the environment takes " +
               std::to_string(info.ActionSize());
    return {};
}

// What makes an evaluation wrong for the environment it is about; empty when it fits
std::string EvaluationProblem(const PluginEnvironmentEvaluation& evaluation, const PluginEnvironmentInfo& info) {
    std::set<std::string> names;
    for (const auto& condition : evaluation.conditions) {
        if (condition.name.empty()) return "a condition has no name";
        if (!names.insert(condition.name).second) return "two conditions are named '" + condition.name + "'";
        for (const auto& [key, value] : condition.settings)
            if (std::none_of(info.settings.begin(), info.settings.end(), [&](const auto& s) { return s.key == key; }))
                return "the condition '" + condition.name + "' sets '" + key + "', which the environment does not have";
    }
    for (const auto& goal : evaluation.goals)
        if (std::find(info.endings.begin(), info.endings.end(), goal) == info.endings.end())
            return "the goal '" + goal + "' is not one of its endings";
    return {};
}

// The plugin's settings, and the Engine's own one taken out of them
std::map<std::string, std::string> PluginSettings(std::map<std::string, std::string> settings, std::string& engine_terms) {
    engine_terms.clear();
    if (auto own = settings.extract(rl::kEngineTermsSetting); !own.empty()) engine_terms = std::move(own.mapped());
    return settings;
}

}  // namespace

std::string EnvironmentStepProblem(int copies, int reward_terms, int endings, const float* rewards,
                                   const uint8_t* terminated, const float* terms, const int32_t* ended_by) {
    for (int i = 0; i < copies; ++i) {
        const std::string copy = "copy " + std::to_string(i);
        if (reward_terms > 0 && terms) {
            // The terms are floats: what their sum may be off by grows with their sizes, not with the reward's
            double sum = 0.0, sizes = 0.0;
            for (int t = 0; t < reward_terms; ++t) {
                const double term = terms[static_cast<size_t>(i) * static_cast<size_t>(reward_terms) + static_cast<size_t>(t)];
                sum += term;
                sizes += std::abs(term);
            }
            const double reward = rewards[i];
            if (!(std::abs(sum - reward) <= 1e-3 + 1e-5 * (std::abs(reward) + sizes)))
                return copy + "'s reward terms add up to " + std::to_string(sum) + ", its reward is " +
                       std::to_string(reward);
        }
        if (endings > 0 && ended_by) {
            const int32_t by = ended_by[i];
            if (by < -1 || by >= endings)
                return copy + " was ended by number " + std::to_string(by) + ", but the environment names " +
                       std::to_string(endings) + (endings == 1 ? " ending" : " endings");
            if (by >= 0 && !terminated[i]) return copy + " names an ending but did not terminate";
        }
    }
    return {};
}

EnvironmentBatch::EnvironmentBatch() = default;

EnvironmentBatch::~EnvironmentBatch() { ReleaseEnvironmentBatch(plugin_id_, batch_); }

template <class Call> bool EnvironmentBatch::Run(const char* what, Call&& call, std::string& error) {
    std::string words;
    const PluginReply reply = CallPlugin(plugin_id_, what, std::forward<Call>(call), words);
    if (reply == PluginReply::Done) return true;
    if (reply == PluginReply::Failed) error = "The plugin " + plugin_id_ + " failed to " + what + " " + info_.name + ": " + words;
    else error = words.empty() ? "The plugin " + plugin_id_ + " did not " + what + " " + info_.name + "." : words;
    return false;
}

bool EnvironmentBatch::Reset(uint64_t seed, float* observations, std::string& error) {
    if (!terms_) return ResetPlugin(seed, observations, error);
    return terms_->RunReset(
        observations, [this, seed](float* plugin_out, std::string& why) { return ResetPlugin(seed, plugin_out, why); },
        [this](float* values, float* final_values, std::string& why) { return ReadQuantities(values, final_values, why); },
        error);
}

bool EnvironmentBatch::ResetPlugin(uint64_t seed, float* observations, std::string& error) {
    const bool ok = Run(
        "reset", [&](const CyxwizText* words) { return batch_->reset(batch_->self, seed, observations, words); }, error);
    started_ = started_ || ok;
    lost_ = lost_ && !ok;
    return ok;
}

bool EnvironmentBatch::Step(const float* actions, const PluginEnvironmentStepBuffers& out, std::string& error) {
    if (!terms_) return StepPlugin(actions, out, error);
    return terms_->RunStep(
        actions, out,
        [this, actions](const PluginEnvironmentStepBuffers& plugin_out, std::string& why) {
            return StepPlugin(actions, plugin_out, why);
        },
        [this](float* values, float* final_values, std::string& why) { return ReadQuantities(values, final_values, why); },
        [this](const uint8_t* which, float* observations, std::string& why) {
            return RestartPlugin(which, observations, why);
        },
        error);
}

bool EnvironmentBatch::RestartCopies(const uint8_t* which, float* observations, std::string& error) {
    if (terms_) {
        error = "The Python terms of " + info_.name + " end its copies' episodes in Step.";
        return false;
    }
    return RestartPlugin(which, observations, error);
}

bool EnvironmentBatch::RestartPlugin(const uint8_t* which, float* observations, std::string& error) {
    if (!started_ || lost_) {
        error = "Reset the environments before a copy is started again.";
        return false;
    }
    return Run(
        "restart copies of",
        [&](const CyxwizText* words) { return batch_->restart(batch_->self, which, observations, words); }, error);
}

namespace {

// Collects the bytes a plugin gives during one call
struct PluginBytes {
    std::vector<uint8_t>& bytes;
    bool too_many = false;
    bool no_address = false;  // a piece with a size and no address: the plugin's mistake, not fewer bytes
    static void Write(void* to, const uint8_t* piece, uint64_t size) noexcept {
        auto& all = *static_cast<PluginBytes*>(to);
        if (size == 0 || all.too_many || all.no_address) return;
        if (!piece) {
            all.no_address = true;
            return;
        }
        all.too_many = size > EnvironmentBatch::kMaxStateBytes - all.bytes.size();
        if (all.too_many) return;
        try {
            all.bytes.insert(all.bytes.end(), piece, piece + size);
        } catch (...) {  // no memory for it
            all.too_many = true;
        }
    }
};

}  // namespace

bool EnvironmentBatch::SaveState(std::vector<uint8_t>& state, std::string& error) {
    state.clear();
    if (!CanSaveState()) {
        error = info_.name + " does not save its copies.";
        return false;
    }
    if (!started_ || lost_) {
        error = "Reset the environments before their copies are saved.";
        return false;
    }
    PluginBytes given{state};
    const CyxwizBytes sink{&given, &PluginBytes::Write};
    const bool ok = Run(
        "save the copies of", [&](const CyxwizText* words) { return state_.save(batch_->self, &sink, words); }, error);
    // What the plugin called done and is not: a state is at least one byte, so that none is a mistake found here
    const char* wrong = !ok                ? nullptr
                        : given.no_address ? " gave bytes at no address for the copies of "
                        : given.too_many   ? " gives more than 1 GB for the copies of "
                        : state.empty()    ? " gave no bytes for the copies of "
                                           : nullptr;
    if (wrong) error = "The plugin " + plugin_id_ + wrong + info_.name + ".";
    if (!ok || wrong) state.clear();
    return ok && !wrong;
}

bool EnvironmentBatch::RestoreState(const std::vector<uint8_t>& state, std::string& error) {
    if (!CanSaveState()) {
        error = info_.name + " does not take saved copies back.";
        return false;
    }
    if (state.empty()) {  // SaveState gives at least one byte: the plugin is not asked, and the copies are as they were
        error = "No copies of " + info_.name + " were saved.";
        return false;
    }
    const bool ok = Run(
        "take back the copies of",
        [&](const CyxwizText* words) { return state_.restore(batch_->self, state.data(), state.size(), words); }, error);
    started_ = started_ || ok;
    lost_ = !ok;  // refused or failed: the copies are in no known state until a Reset
    return ok;
}

bool EnvironmentBatch::StepPlugin(const float* actions, const PluginEnvironmentStepBuffers& out, std::string& error) {
    if (lost_) {
        error = "Reset the environments before stepping them: they did not take their saved copies back.";
        return false;
    }
    const CyxwizEnvironmentStep step{sizeof(CyxwizEnvironmentStep), actions,         out.observations,
                                     out.rewards,                   out.terminated,  out.truncated,
                                     out.final_observations,        out.reward_terms, out.ended_by};
    return Run(
        "step", [&](const CyxwizText* words) { return batch_->step(batch_->self, &step, words); }, error);
}

template <class With>
PluginReply EnvironmentBatch::Ask(const char* question, const With& with, std::string& words) const {
    const std::string asked = text::Writer::Text(with);
    return CallPlugin(
        plugin_id_, question,
        [&](const CyxwizText* sink) { return batch_->ask(batch_->self, question, asked.c_str(), sink); }, words);
}

bool EnvironmentBatch::Show(const char* question, const text::BatchQuestion& with, std::string& error) {
    std::string words;
    const PluginReply reply = Ask(question, with, words);
    if (reply == PluginReply::Failed) error = "The plugin " + plugin_id_ + " failed to show " + info_.name + ": " + words;
    if (reply == PluginReply::Refused) error = words;
    return reply == PluginReply::Done;
}

bool EnvironmentBatch::ShowCopy(int copy, std::string& error) { return Show("show", {{}, copy, {}}, error); }

bool EnvironmentBatch::ShowCopyAsGhost(int copy, const std::string& name, std::string& error) {
    return Show("show_ghost", {{}, copy, name}, error);
}

std::vector<PluginEnvironmentStat> EnvironmentBatch::Stats() const {
    text::Stats said;
    std::string words;
    if (ReadAnswer(plugin_id_, Ask("stats", text::BatchQuestion{}, words), said, words) != PluginReply::Done) said.stats.clear();
    if (terms_)
        if (auto cost = terms_->Cost(); !cost.label.empty()) said.stats.push_back(std::move(cost));
    return std::move(said.stats);
}

void EnvironmentBatch::LabelShownCopy(const PluginShownCopyLabel& label) {
    std::string words;
    Ask("label", label, words);
}

bool EnvironmentBatch::SelectQuantities(const std::vector<std::string>& names, std::string& error) {
    if (quantities_selected_) {
        error = "The quantities of these " + info_.name + " copies are already selected.";
        return false;
    }
    if (started_) {
        error = "Select the quantities before the environments are reset the first time.";
        return false;
    }
    std::vector<int> sizes;
    int64_t width = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        const PluginEnvironmentQuantity* listed = nullptr;
        for (const auto& q : info_.quantities)
            if (q.name == names[i]) listed = &q;
        if (!listed) {
            error = info_.name + " has no quantity named '" + names[i] + "'.";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (names[j] != names[i]) continue;
            error = "The quantity '" + names[i] + "' is asked for twice.";
            return false;
        }
        sizes.push_back(listed->size);
        width += listed->size;
        if (width > kMaxQuantityNumbers) {
            error = "The quantities asked of " + info_.name + " have more than " + std::to_string(kMaxQuantityNumbers) +
                    " numbers per copy.";
            return false;
        }
    }
    if (!names.empty()) {
        text::Selected made;
        std::string words;
        const auto reply = ReadAnswer(plugin_id_, Ask("select_quantities", text::BatchQuestion{names, -1, {}}, words), made, words);
        if (reply == PluginReply::Failed) {
            error = "The plugin " + plugin_id_ + " failed to select the quantities of " + info_.name + ": " + words;
            return false;
        }
        if (reply != PluginReply::Done) {
            error = words.empty() ? "The plugin " + plugin_id_ + " lists quantities for " + info_.name +
                                        " but does not give them (it does not implement SelectQuantities)."
                                  : words;
            return false;
        }
        // ReadQuantities writes this many numbers per copy into buffers sized from the description
        if (made.width != width) {
            error = "The plugin " + plugin_id_ + " made a selection of " + std::to_string(made.width) + " numbers per copy of " +
                    info_.name + ", but the quantities it describes have " + std::to_string(width) +
                    ". The plugin is at fault.";
            return false;
        }
    }
    quantity_sizes_ = std::move(sizes);
    quantity_width_ = static_cast<int>(width);
    quantities_selected_ = true;
    return true;
}

bool EnvironmentBatch::ReadQuantities(float* values, float* final_values, std::string& error) {
    if (quantity_width_ == 0) return true;
    if (!started_ || lost_) {
        error = "Reset the environments before their quantities are read.";
        return false;
    }
    return Run(
        "give the quantities of",
        [&](const CyxwizText* words) { return batch_->read_quantities(batch_->self, values, final_values, words); }, error);
}

PluginEnvironmentRegistry::PluginEnvironmentRegistry() {
    const auto offer = Register(kBuiltinEnvironmentProviderId, ClassicControlEnvironments(), nullptr);
    if (offer.reply != PluginReply::Done) spdlog::error("The Engine's own environments are not there: {}", offer.words);
}

PluginEnvironmentRegistry& PluginEnvironmentRegistry::Instance() {
    static PluginEnvironmentRegistry instance;
    return instance;
}

PluginOffer PluginEnvironmentRegistry::Register(const std::string& plugin_id, const CyxwizEnvironmentApi* api,
                                                std::shared_ptr<void> library_lease) {
    PluginOffer offer;
    const EnvironmentClient client(plugin_id, api, std::move(library_lease));
    if (offer.words = client.Problem(); !offer.words.empty()) return offer;
    text::EnvironmentList list;
    offer.reply = client.Ask("environments", {}, list, offer.words);
    if (offer.reply != PluginReply::Done) return offer;
    offer.listed = static_cast<int>(list.environments.size());
    std::lock_guard lock(mutex_);
    for (auto& info : list.environments) {
        const std::string key = MakeExtensionTypeId(plugin_id, info.id);
        std::string problem = InfoProblem(info, true);
        if (problem.empty() && environments_.count(key)) problem = "it is there already";
        if (!problem.empty()) {
            spdlog::warn("PluginEnvironmentRegistry: {} environment '{}' not added: {}", plugin_id, info.id, problem);
            continue;
        }
        // The listing is copied often (the Environment node's picker, every frame) and needs none of the
        // quantities, which can be hundreds: Describe gives them
        info.quantities.clear();
        environments_[key] = {{key, plugin_id, std::move(info)}, client};
        ++changes_;
    }
    return offer;
}

void PluginEnvironmentRegistry::RemoveByPlugin(const std::string& plugin_id) {
    std::lock_guard lock(mutex_);
    for (auto it = environments_.begin(); it != environments_.end();) {
        it = it->second.environment.plugin_id == plugin_id ? environments_.erase(it) : std::next(it);
    }
    ++changes_;
}

std::vector<PluginEnvironmentRegistry::Environment> PluginEnvironmentRegistry::Environments() const {
    std::lock_guard lock(mutex_);
    std::vector<Environment> out;
    out.reserve(environments_.size());
    for (const auto& [key, entry] : environments_) out.push_back(entry.environment);
    return out;
}

bool PluginEnvironmentRegistry::Find(const std::string& key, Environment& out) const {
    std::lock_guard lock(mutex_);
    const auto it = environments_.find(key);
    if (it == environments_.end()) return false;
    out = it->second.environment;
    return true;
}

bool PluginEnvironmentRegistry::Describe(const std::string& key, const std::map<std::string, std::string>& settings,
                                         Environment& out, std::string& error) const {
    std::string engine_terms;
    if (!DescribePlugin(key, PluginSettings(settings, engine_terms), out, error)) return false;
    std::vector<rl::EngineTerm> terms;
    return rl::ReadEngineTerms(engine_terms, terms, error) && rl::EngineTermRun::Describe(terms, out.info, error);
}

bool PluginEnvironmentRegistry::DescribePlugin(const std::string& key, const std::map<std::string, std::string>& settings,
                                               Environment& out, std::string& error) const {
    Registered entry;
    if (!Entry(key, entry, error)) return false;
    out = std::move(entry.environment);
    PluginEnvironmentInfo described;
    std::string words;
    const std::string id = out.info.id, who = "The plugin " + out.plugin_id;
    const PluginReply reply = entry.client.Ask("describe", {id, settings}, described, words);
    if (reply == PluginReply::Failed) {
        error = who + " failed to describe " + out.info.name + ": " + words;
        return false;
    }
    if (reply != PluginReply::Done) {
        error = words.empty() ? who + " did not describe " + out.info.name + "." : words;
        return false;
    }
    if (const std::string problem = InfoProblem(described, false); !problem.empty() || described.id != id) {
        error = who + " described " + out.info.name + " wrongly: " +
                (problem.empty() ? std::string("another id") : problem);
        return false;
    }
    out.info = std::move(described);
    return true;
}

bool PluginEnvironmentRegistry::DescribeRules(const std::string& key, const std::map<std::string, std::string>& all_settings,
                                              Rules& out, std::string& error) const {
    out = {};
    std::string engine_terms;
    const auto settings = PluginSettings(all_settings, engine_terms);
    Environment environment;
    if (!DescribePlugin(key, settings, environment, error)) return false;
    // The Python terms must fit the environment, as when it is described or made
    PluginEnvironmentInfo with_terms = environment.info;
    if (!rl::ReadEngineTerms(engine_terms, out.engine_terms, error) ||
        !rl::EngineTermRun::Describe(out.engine_terms, with_terms, error))
        return false;
    out.info = std::move(environment.info);

    Registered entry;
    if (!Entry(key, entry, error)) return false;
    const std::string who = "The plugin " + environment.plugin_id;
    PluginEnvironmentRules rules;
    std::string words;
    const PluginReply reply = entry.client.Ask("rules", {out.info.id, settings}, rules, words);
    if (reply == PluginReply::NotOffered) return true;
    if (reply == PluginReply::Failed) {
        out.problem = who + " failed to describe the rules of " + out.info.name + ": " + words;
        return true;
    }
    if (reply == PluginReply::Refused) {
        out.problem = who + " did not describe the rules of " + out.info.name + (words.empty() ? "." : ": " + words);
        return true;
    }
    if (const std::string problem = RulesProblem(rules, out.info); !problem.empty()) {
        out.problem = who + " described the rules of " + out.info.name + " wrongly: " + problem + ".";
        return true;
    }
    out.rules = std::move(rules);
    out.described = true;
    return true;
}

bool PluginEnvironmentRegistry::Entry(const std::string& key, Registered& out, std::string& error) const {
    std::lock_guard lock(mutex_);
    const auto it = environments_.find(key);
    if (it == environments_.end()) {
        error = "The environment " + key + " is not available: its plugin is not loaded, or it no longer offers it.";
        return false;
    }
    out = it->second;
    return true;
}

bool PluginEnvironmentRegistry::DescribeEvaluation(const std::string& key,
                                                   const std::map<std::string, std::string>& all_settings, Evaluation& out,
                                                   std::string& error) const {
    out = {};
    std::string engine_terms;
    const auto settings = PluginSettings(all_settings, engine_terms);
    Environment environment;
    if (!DescribePlugin(key, settings, environment, error)) return false;
    Registered entry;
    if (!Entry(key, entry, error)) return false;
    const auto& info = environment.info;
    const std::string who = "The plugin " + environment.plugin_id;
    PluginEnvironmentEvaluation evaluation;
    std::string words;
    const PluginReply reply = entry.client.Ask("evaluation", {info.id, settings}, evaluation, words);
    if (reply == PluginReply::NotOffered) return true;
    if (reply == PluginReply::Failed) {
        out.problem = who + " failed to say how to test " + info.name + ": " + words;
        return true;
    }
    if (reply == PluginReply::Refused) {
        out.problem = who + " did not say how to test " + info.name + (words.empty() ? "." : ": " + words);
        return true;
    }
    if (const std::string problem = EvaluationProblem(evaluation, info); !problem.empty()) {
        out.problem = who + " said wrongly how to test " + info.name + ": " + problem + ".";
        return true;
    }
    out.evaluation = std::move(evaluation);
    out.described = true;
    return true;
}

PluginEnvironmentRegistry::Coverage PluginEnvironmentRegistry::CompareWithTraining(
    const std::string& key, const std::map<std::string, std::string>& trained,
    const std::map<std::string, std::string>& played) const {
    Coverage out;
    Registered entry;
    std::string words;
    if (!Entry(key, entry, words)) return out;
    // The Python terms are the Engine's: the plugin is not told of them
    std::string engine_terms;
    text::Question asked;
    asked.environment = entry.environment.info.id;
    asked.trained = PluginSettings(trained, engine_terms);
    asked.played = PluginSettings(played, engine_terms);
    const std::string who = "The plugin " + entry.environment.plugin_id, name = entry.environment.info.name;
    const PluginReply reply = entry.client.Ask("coverage", asked, out.coverage, words);
    out.known = reply == PluginReply::Done;
    if (reply == PluginReply::Failed) out.problem = who + " failed to say what a training of " + name + " covered: " + words;
    if (reply == PluginReply::Refused)
        out.problem = who + " cannot tell what a training of " + name + " covered" + (words.empty() ? "." : ": " + words);
    return out;
}

size_t PluginEnvironmentRegistry::GetCount() const {
    std::lock_guard lock(mutex_);
    return environments_.size();
}

uint64_t PluginEnvironmentRegistry::Changes() const {
    std::lock_guard lock(mutex_);
    return changes_;
}

std::unique_ptr<EnvironmentBatch> PluginEnvironmentRegistry::Create(const std::string& key,
                                                                    const std::map<std::string, std::string>& all_settings,
                                                                    int count, std::string& error) {
    if (count < 1) {
        error = "Ask for at least one copy of the environment.";
        return nullptr;
    }
    std::unique_ptr<EnvironmentBatch> batch(new EnvironmentBatch());
    std::string engine_terms;
    const auto settings = PluginSettings(all_settings, engine_terms);
    // What these settings make of it: the batch is checked against this
    Environment described;
    if (!DescribePlugin(key, settings, described, error)) return nullptr;
    Registered entry;
    if (!Entry(key, entry, error)) return nullptr;
    batch->key_ = key;
    batch->plugin_id_ = described.plugin_id;
    batch->info_ = std::move(described.info);
    batch->library_lease_ = entry.client.Library();
    batch->count_ = count;

    const std::string who = "The plugin " + batch->plugin_id_;
    const PluginEnvironmentInfo& info = batch->info_;
    PluginReply reply = PluginReply::Refused;
    std::string words;
    text::Question asked;
    asked.environment = info.id;
    asked.settings = settings;
    asked.count = count;
    const CyxwizEnvironmentBatch* made = entry.client.Create(asked, reply, words);
    if (!made) {
        if (reply == PluginReply::Failed) error = who + " failed to create " + info.name + ": " + words;
        else error = words.empty() ? who + " could not create " + info.name + "." : words;
        return nullptr;
    }
    // The table is the plugin's memory: it is read here once, where a pointer to nowhere is the plugin's
    // failure and not the Engine's. One too short for this Engine is read no further than its size.
    CyxwizEnvironmentBatch table{};
    const auto read = security::SafeExecute(batch->plugin_id_, "create environments", [&] {
        table.size = made->size;
        if (table.size >= sizeof table) table = *made;
    });
    if (!read.success) {
        error = who + " failed to create " + info.name + ": " + read.error_message;
        return nullptr;
    }
    // Copies with a `release` are the handle's to give back from here on, whatever else is wrong with them
    if (table.size >= sizeof table && table.release) batch->batch_ = made;
    if (table.size < sizeof table || !table.reset || !table.step || !table.restart || !table.read_quantities || !table.ask ||
        !table.extension || !table.release) {
        error = who + " made " + info.name + " copies without all of their functions. The plugin is at fault.";
        return nullptr;
    }
    if (table.count != count || table.observation_size != info.ObservationSize() || table.action_size != info.ActionSize()) {
        error = who + " made " + info.name +
                " copies that do not match the environment it describes (count, observation or action size).";
        return nullptr;
    }
    if (table.reserved != 0) {
        error = who + " made " + info.name + " copies with a number in `reserved`, which must be 0. The plugin is at fault.";
        return nullptr;
    }
    // A Step writes this many reward terms per copy into a buffer sized from the description
    if (table.reward_terms != static_cast<int>(info.reward_terms.size()) ||
        table.endings != static_cast<int>(info.endings.size())) {
        error = who + " made " + info.name + " copies that write " + std::to_string(table.reward_terms) +
                " reward terms and " + std::to_string(table.endings) + " endings, but it describes " +
                std::to_string(info.reward_terms.size()) + " and " + std::to_string(info.endings.size()) +
                ". Try again; if it stays, the plugin is at fault.";
        return nullptr;
    }
    // The copies' own state, when the plugin offers it (plugin/environment_state_api.h): its functions are
    // read here once. A group without them is the plugin's fault, and its copies are trained on all the same.
    bool broken_state = false;
    const auto state = security::SafeExecute(batch->plugin_id_, "create environments", [&] {
        const auto* world = static_cast<const CyxwizEnvironmentWorld*>(
            table.extension(table.self, CYXWIZ_ENVIRONMENT_WORLD_NAME));
        if (world && world->size >= sizeof(CyxwizEnvironmentWorld) && world->data &&
            world->length > 0 && world->length <= CYXWIZ_ENVIRONMENT_WORLD_LIMIT)
            batch->training_world_.assign(world->data, static_cast<size_t>(world->length));
        const auto* group =
            static_cast<const CyxwizEnvironmentState*>(table.extension(table.self, CYXWIZ_ENVIRONMENT_STATE_NAME));
        if (!group) return;
        if (group->size >= sizeof(CyxwizEnvironmentState) && group->save && group->restore) batch->state_ = *group;
        else broken_state = true;
    });
    if (!state.success) {
        error = who + " failed to create " + info.name + ": " + state.error_message;
        return nullptr;
    }
    if (broken_state)
        spdlog::warn("{} offers the state of {} copies without its functions: a training that goes on starts new episodes",
                     who, info.name);
    std::vector<rl::EngineTerm> terms;
    if (!rl::ReadEngineTerms(engine_terms, terms, error)) return nullptr;
    if (!terms.empty()) {
        const PluginEnvironmentInfo plugins = batch->info_;
        if (!rl::EngineTermRun::Describe(terms, batch->info_, error)) return nullptr;
        batch->terms_ = rl::EngineTermRun::Create(std::move(terms), batch->info_, plugins, count, error);
        if (!batch->terms_) return nullptr;
        const auto& quantities = batch->terms_->Quantities();
        if (!quantities.empty() && !batch->SelectQuantities(quantities, error)) return nullptr;
    }
    return batch;
}

} // namespace cyxwiz::plugin
