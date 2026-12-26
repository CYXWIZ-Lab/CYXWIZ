#include "plugin_environment_registry.h"

#include "../../core/extension_node_contract.h"
#include "../builtin/classic_control_environments.h"
#include "../security/safe_execute.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace cyxwiz::plugin {

namespace {

// The plugin's strings and vectors copied into the Engine's own.
PluginEnvironmentInfo CopyInfo(const PluginEnvironmentInfo& in) {
    PluginEnvironmentInfo out;
    out.id = std::string(in.id.c_str());
    out.name = std::string(in.name.c_str());
    out.description = std::string(in.description.c_str());
    out.category = std::string(in.category.c_str());
    for (const auto& group : in.observation)
        out.observation.push_back({std::string(group.name.c_str()), group.size, std::string(group.unit.c_str()), group.policy_sees});
    for (const auto& action : in.actions) {
        PluginEnvironmentAction copy{std::string(action.name.c_str()), std::string(action.unit.c_str()), action.low,
                                     action.high, action.choices, {}};
        for (const auto& name : action.choice_names) copy.choice_names.push_back(std::string(name.c_str()));
        out.actions.push_back(std::move(copy));
    }
    out.max_episode_steps = in.max_episode_steps;
    out.step_seconds = in.step_seconds;
    out.view_panel_id = std::string(in.view_panel_id.c_str());
    for (const auto& setting : in.settings) {
        PluginEnvironmentSetting copy;
        copy.key = std::string(setting.key.c_str());
        copy.label = std::string(setting.label.c_str());
        copy.default_value = std::string(setting.default_value.c_str());
        copy.description = std::string(setting.description.c_str());
        copy.kind = setting.kind;
        for (const auto& option : setting.options)
            copy.options.push_back({std::string(option.value.c_str()), std::string(option.label.c_str())});
        copy.section = std::string(setting.section.c_str());
        copy.min = setting.min;
        copy.max = setting.max;
        copy.unit = std::string(setting.unit.c_str());
        out.settings.push_back(std::move(copy));
    }
    for (const auto& term : in.reward_terms)
        out.reward_terms.push_back({std::string(term.name.c_str()), std::string(term.note.c_str())});
    for (const auto& ending : in.endings) out.endings.push_back(std::string(ending.c_str()));
    out.task_setting = std::string(in.task_setting.c_str());
    for (const auto& q : in.quantities)
        out.quantities.push_back({std::string(q.name.c_str()), std::string(q.label.c_str()), std::string(q.group.c_str()),
                                  std::string(q.description.c_str()), q.size, std::string(q.unit.c_str())});
    out.restarts_copies = in.restarts_copies;
    return out;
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
    if (!info.observation.front().policy_sees) return "its policy sees nothing";
    if (observed > std::numeric_limits<int>::max()) return "it observes more numbers than can be counted";
    if (info.actions.empty()) return "it takes no action";
    for (size_t i = 0; i < info.actions.size(); ++i) {
        const auto& action = info.actions[i];
        const std::string which = action.name.empty() ? "action " + std::to_string(i) : "the action '" + action.name + "'";
        if (action.choices != 0 && action.choices < 2) return which + " needs 2 or more choices";
        if (!action.choice_names.empty() && action.choice_names.size() != static_cast<size_t>(action.choices))
            return which + " names " + std::to_string(action.choice_names.size()) + " of its " +
                   std::to_string(action.choices) + " choices";
        if (std::isnan(action.low) || std::isnan(action.high)) return which + " has a bound that is not a number";
    }
    return {};
}

// What makes an environment usable at all; empty when it is. `listed`: as the plugin lists it, where
// an environment whose task comes from the graph has no task yet, and so no sizes.
std::string InfoProblem(const PluginEnvironmentInfo& info, bool listed) {
    if (info.id.empty()) return "it has no id";
    for (const auto& term : info.reward_terms)
        if (term.name.empty()) return "a reward term has no name";
    for (const auto& ending : info.endings)
        if (ending.empty()) return "an ending has no name";
    for (size_t i = 0; i < info.quantities.size(); ++i) {
        const auto& q = info.quantities[i];
        if (q.name.empty()) return "a quantity has no name";
        if (q.size < 1) return "the quantity '" + q.name + "' has no numbers (its size must be 1 or more)";
        for (size_t j = 0; j < i; ++j)
            if (info.quantities[j].name == q.name) return "two quantities are named '" + q.name + "'";
    }
    if (listed && !info.task_setting.empty()) return {};
    return SpacesProblem(info);
}

PluginEnvironmentRules CopyRules(const PluginEnvironmentRules& in) {
    PluginEnvironmentRules out;
    out.physics = std::string(in.physics.c_str());
    out.source = std::string(in.source.c_str());
    for (const auto& rule : in.rules)
        out.rules.push_back({rule.kind, std::string(rule.name.c_str()), std::string(rule.text.c_str()),
                             std::string(rule.unit.c_str()), rule.size});
    return out;
}

// What makes rules wrong for the environment they are about; empty when they fit
std::string RulesProblem(const PluginEnvironmentRules& rules, const PluginEnvironmentInfo& info) {
    int64_t observed = 0, acted = 0;
    for (const auto& rule : rules.rules) {
        if (rule.name.empty()) return "a rule has no name";
        if (rule.kind < PluginRuleKind::Start || rule.kind > PluginRuleKind::During)
            return "the rule '" + rule.name + "' is of no kind the Engine knows";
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

PluginEnvironmentEvaluation CopyEvaluation(const PluginEnvironmentEvaluation& in) {
    PluginEnvironmentEvaluation out;
    for (const auto& condition : in.conditions) {
        auto& copy = out.conditions.emplace_back();
        copy.name = std::string(condition.name.c_str());
        copy.text = std::string(condition.text.c_str());
        for (const auto& [key, value] : condition.settings) copy.settings[std::string(key.c_str())] = std::string(value.c_str());
    }
    for (const auto& goal : in.goals) out.goals.push_back(std::string(goal.c_str()));
    return out;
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

EnvironmentBatch::~EnvironmentBatch() {
    if (!batch_) return;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "ReleaseEnvironments", [batch]() { batch->Release(); });
    if (!result.success) spdlog::warn("Plugin {} failed to release its environments: {}", plugin_id_, result.error_message);
}

bool EnvironmentBatch::Reset(uint64_t seed, float* observations, std::string& error) {
    if (!terms_) return ResetPlugin(seed, observations, error);
    return terms_->RunReset(
        observations, [this, seed](float* plugin_out, std::string& why) { return ResetPlugin(seed, plugin_out, why); },
        [this](float* values, float* final_values, std::string& why) { return ReadQuantities(values, final_values, why); },
        error);
}

bool EnvironmentBatch::ResetPlugin(uint64_t seed, float* observations, std::string& error) {
    bool ok = false;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "ResetEnvironments",
                                              [&ok, batch, seed, observations]() { ok = batch->Reset(seed, observations); });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to reset " + info_.name + ": " + result.error_message;
        return false;
    }
    if (ok) started_ = true;
    else error = std::string(batch_->LastError().c_str());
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
    if (!started_) {
        error = "Reset the environments before a copy is started again.";
        return false;
    }
    bool ok = false;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "RestartEnvironmentCopies", [&ok, batch, which, observations]() {
        ok = batch->RestartCopies(which, observations);
    });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to restart copies of " + info_.name + ": " + result.error_message;
        return false;
    }
    if (!ok) {
        const std::string why(batch_->LastError().c_str());
        error = why.empty() ? "The plugin " + plugin_id_ + " did not start the ended copies of " + info_.name +
                                  " again."
                            : why;
    }
    return ok;
}

bool EnvironmentBatch::StepPlugin(const float* actions, const PluginEnvironmentStepBuffers& out, std::string& error) {
    bool ok = false;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "StepEnvironments",
                                              [&ok, batch, actions, &out]() { ok = batch->Step(actions, out); });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to step " + info_.name + ": " + result.error_message;
        return false;
    }
    if (!ok) error = std::string(batch_->LastError().c_str());
    return ok;
}

bool EnvironmentBatch::ShowCopy(int copy, std::string& error) {
    bool shown = false;
    auto* batch = batch_;
    const auto result =
        security::SafeExecute(plugin_id_, "ShowEnvironmentCopy", [&shown, batch, copy]() { shown = batch->ShowCopy(copy); });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to show " + info_.name + ": " + result.error_message;
        return false;
    }
    return shown;
}

std::vector<PluginEnvironmentStat> EnvironmentBatch::Stats() const {
    std::vector<PluginEnvironmentStat> stats;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "EnvironmentStats", [&stats, batch]() {
        for (const auto& s : batch->Stats())
            stats.push_back({std::string(s.label.c_str()), std::string(s.value.c_str()), std::string(s.note.c_str())});
    });
    if (!result.success) stats.clear();
    if (terms_)
        if (auto cost = terms_->Cost(); !cost.label.empty()) stats.push_back(std::move(cost));
    return stats;
}

void EnvironmentBatch::LabelShownCopy(const PluginShownCopyLabel& label) {
    auto* batch = batch_;
    security::SafeExecute(plugin_id_, "LabelEnvironmentCopy", [&label, batch]() { batch->LabelShownCopy(label); });
}

bool EnvironmentBatch::ShowCopyAsGhost(int copy, const std::string& name, std::string& error) {
    bool shown = false;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "ShowEnvironmentGhost", [&shown, batch, copy, &name]() {
        shown = batch->ShowCopyAsGhost(copy, name);
    });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to show " + info_.name + " as a ghost: " + result.error_message;
        return false;
    }
    return shown;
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
        bool ok = false;
        int made = -1;
        auto* batch = batch_;
        const auto result = security::SafeExecute(plugin_id_, "SelectEnvironmentQuantities", [&ok, &made, batch, &names]() {
            ok = batch->SelectQuantities(names);
            if (ok) made = batch->QuantityWidth();
        });
        if (!result.success) {
            error = "The plugin " + plugin_id_ + " failed to select the quantities of " + info_.name + ": " +
                    result.error_message;
            return false;
        }
        if (!ok) {
            const std::string why(batch_->LastError().c_str());
            error = why.empty() ? "The plugin " + plugin_id_ + " lists quantities for " + info_.name +
                                      " but does not give them (it does not implement SelectQuantities)."
                                : why;
            return false;
        }
        // ReadQuantities writes this many numbers per copy into buffers sized from the description
        if (made != width) {
            error = "The plugin " + plugin_id_ + " made a selection of " + std::to_string(made) + " numbers per copy of " +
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
    if (!started_) {
        error = "Reset the environments before their quantities are read.";
        return false;
    }
    bool ok = false;
    auto* batch = batch_;
    const auto result = security::SafeExecute(plugin_id_, "ReadEnvironmentQuantities", [&ok, batch, values, final_values]() {
        ok = batch->ReadQuantities(values, final_values);
    });
    if (!result.success) {
        error = "The plugin " + plugin_id_ + " failed to read the quantities of " + info_.name + ": " + result.error_message;
        return false;
    }
    if (!ok) {
        const std::string why(batch_->LastError().c_str());
        error = why.empty() ? "The plugin " + plugin_id_ + " did not give the quantities of " + info_.name + "." : why;
    }
    return ok;
}

PluginEnvironmentRegistry::PluginEnvironmentRegistry() {
    auto& builtin = ClassicControlEnvironments();
    for (const auto& info : builtin.GetEnvironments())
        Register(kBuiltinEnvironmentProviderId, info, &builtin, nullptr, &ClassicControlRules(), &ClassicControlEvaluation());
}

PluginEnvironmentRegistry& PluginEnvironmentRegistry::Instance() {
    static PluginEnvironmentRegistry instance;
    return instance;
}

void PluginEnvironmentRegistry::Register(const std::string& plugin_id, const PluginEnvironmentInfo& info,
                                         IEnvironmentProvider* provider, std::shared_ptr<void> library_lease,
                                         IEnvironmentRulesProvider* rules, IEnvironmentEvaluationProvider* evaluation) {
    if (!provider) return;
    Registered entry;
    entry.environment.info = CopyInfo(info);
    if (const std::string problem = InfoProblem(entry.environment.info, true); !problem.empty()) {
        spdlog::warn("PluginEnvironmentRegistry: {} environment '{}' not added: {}", plugin_id,
                     entry.environment.info.id, problem);
        return;
    }
    // The listing is copied often (the Environment node's picker, every frame) and needs none of the
    // quantities, which can be hundreds: Describe gives them
    entry.environment.info.quantities.clear();
    entry.environment.plugin_id = plugin_id;
    entry.environment.key = MakeExtensionTypeId(plugin_id, entry.environment.info.id);
    entry.provider = provider;
    entry.rules = rules;
    entry.evaluation = evaluation;
    entry.library_lease = std::move(library_lease);
    std::lock_guard lock(mutex_);
    if (environments_.count(entry.environment.key)) {
        spdlog::warn("PluginEnvironmentRegistry: Duplicate environment {}, skipping", entry.environment.key);
        return;
    }
    const std::string key = entry.environment.key;
    environments_[key] = std::move(entry);
    ++changes_;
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
    IEnvironmentProvider* provider = nullptr;
    std::shared_ptr<void> lease;
    {
        std::lock_guard lock(mutex_);
        const auto it = environments_.find(key);
        if (it == environments_.end()) {
            error = "The environment " + key + " is not available: its plugin is not loaded, or it no longer offers it.";
            return false;
        }
        out = it->second.environment;
        provider = it->second.provider;
        lease = it->second.library_lease;  // the library stays loaded while the plugin is called
    }
    PluginEnvironmentInfo described;
    std::string reason;
    bool ok = false;
    const std::string id = out.info.id;
    const auto result = security::SafeExecute(out.plugin_id, "DescribeEnvironment", [&]() {
        ok = provider->DescribeEnvironment(id, settings, described, reason);
    });
    if (!result.success) {
        error = "The plugin " + out.plugin_id + " failed to describe " + out.info.name + ": " + result.error_message;
        return false;
    }
    if (!ok) {
        error = std::string(reason.c_str());
        return false;
    }
    described = CopyInfo(described);
    if (const std::string problem = InfoProblem(described, false); !problem.empty() || described.id != id) {
        error = "The plugin " + out.plugin_id + " described " + out.info.name + " wrongly: " +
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
    if (!Entry(key, entry) || !entry.rules) return true;
    const std::string who = "The plugin " + environment.plugin_id;
    PluginEnvironmentRules rules;
    std::string reason;
    bool ok = false;
    const auto result = security::SafeExecute(environment.plugin_id, "DescribeEnvironmentRules", [&]() {
        ok = entry.rules->DescribeRules(out.info.id, settings, rules, reason);
    });
    if (!result.success) {
        out.problem = who + " failed to describe the rules of " + out.info.name + ": " + result.error_message;
        return true;
    }
    if (!ok) {
        const std::string why(reason.c_str());
        out.problem = who + " did not describe the rules of " + out.info.name + (why.empty() ? "." : ": " + why);
        return true;
    }
    rules = CopyRules(rules);
    if (const std::string problem = RulesProblem(rules, out.info); !problem.empty()) {
        out.problem = who + " described the rules of " + out.info.name + " wrongly: " + problem + ".";
        return true;
    }
    out.rules = std::move(rules);
    out.described = true;
    return true;
}

bool PluginEnvironmentRegistry::Entry(const std::string& key, Registered& out) const {
    std::lock_guard lock(mutex_);
    const auto it = environments_.find(key);
    if (it == environments_.end()) return false;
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
    if (!Entry(key, entry) || !entry.evaluation) return true;
    const auto& info = environment.info;
    const std::string who = "The plugin " + environment.plugin_id;
    PluginEnvironmentEvaluation evaluation;
    std::string reason;
    bool ok = false;
    const auto result = security::SafeExecute(environment.plugin_id, "DescribeEvaluation", [&]() {
        ok = entry.evaluation->DescribeEvaluation(info.id, settings, evaluation, reason);
    });
    if (!result.success) {
        out.problem = who + " failed to say how to test " + info.name + ": " + result.error_message;
        return true;
    }
    if (!ok) {
        const std::string why(reason.c_str());
        out.problem = who + " did not say how to test " + info.name + (why.empty() ? "." : ": " + why);
        return true;
    }
    evaluation = CopyEvaluation(evaluation);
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
    if (!Entry(key, entry) || !entry.evaluation) return out;
    // The Python terms are the Engine's: the plugin is not told of them
    std::string engine_terms;
    const auto before = PluginSettings(trained, engine_terms);
    const auto now = PluginSettings(played, engine_terms);
    const auto& info = entry.environment.info;
    PluginTrainingCoverage coverage;
    std::string reason;
    bool ok = false;
    const auto result = security::SafeExecute(entry.environment.plugin_id, "CompareWithTraining", [&]() {
        ok = entry.evaluation->CompareWithTraining(info.id, before, now, coverage, reason);
    });
    const std::string who = "The plugin " + entry.environment.plugin_id;
    if (!result.success) {
        out.problem = who + " failed to say what a training of " + info.name + " covered: " + result.error_message;
    } else if (!ok) {
        const std::string why(reason.c_str());
        out.problem = who + " cannot tell what a training of " + info.name + " covered" + (why.empty() ? "." : ": " + why);
    } else {
        out.known = true;
        out.coverage.covered = coverage.covered;
        out.coverage.trained_on = std::string(coverage.trained_on.c_str());
    }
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
    IEnvironmentProvider* provider = nullptr;
    {
        std::lock_guard lock(mutex_);
        const auto it = environments_.find(key);
        if (it == environments_.end()) {
            error = "The environment " + key + " is not available: its plugin is not loaded, or it no longer offers it.";
            return nullptr;
        }
        batch->key_ = key;
        batch->plugin_id_ = it->second.environment.plugin_id;
        batch->info_ = described.info;
        batch->library_lease_ = it->second.library_lease;
        provider = it->second.provider;
    }
    batch->count_ = count;

    PluginEnvironmentCreateResult created;
    const std::string id = batch->info_.id;
    const auto result = security::SafeExecute(batch->plugin_id_, "CreateEnvironments",
                                              [&created, provider, &id, &settings, count]() {
                                                  created = provider->CreateEnvironments(id, settings, count);
                                              });
    if (!result.success) {
        error = "The plugin " + batch->plugin_id_ + " failed to create " + batch->info_.name + ": " + result.error_message;
        return nullptr;
    }
    if (!created.batch) {
        error = created.error.empty() ? "The plugin " + batch->plugin_id_ + " could not create " + batch->info_.name + "."
                                      : std::string(created.error.c_str());
        return nullptr;
    }
    batch->batch_ = created.batch;  // released by the handle from here on
    int made[5] = {0, 0, 0, 0, 0};
    auto* made_batch = created.batch;
    const auto sizes = security::SafeExecute(batch->plugin_id_, "DescribeEnvironments", [&made, made_batch]() {
        made[0] = made_batch->Count();
        made[1] = made_batch->ObservationSize();
        made[2] = made_batch->ActionSize();
        made[3] = made_batch->RewardTermCount();
        made[4] = made_batch->EndingCount();
    });
    if (!sizes.success || made[0] != count || made[1] != batch->info_.ObservationSize() ||
        made[2] != batch->info_.ActionSize()) {
        error = "The plugin " + batch->plugin_id_ + " made " + batch->info_.name +
                " copies that do not match the environment it describes (count, observation or action size).";
        return nullptr;
    }
    // A Step writes this many reward terms per copy into a buffer sized from the description
    if (made[3] != static_cast<int>(batch->info_.reward_terms.size()) ||
        made[4] != static_cast<int>(batch->info_.endings.size())) {
        error = "The plugin " + batch->plugin_id_ + " made " + batch->info_.name + " copies that write " +
                std::to_string(made[3]) + " reward terms and " + std::to_string(made[4]) +
                " endings, but it describes " + std::to_string(batch->info_.reward_terms.size()) + " and " +
                std::to_string(batch->info_.endings.size()) + ". Try again; if it stays, the plugin is at fault.";
        return nullptr;
    }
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
