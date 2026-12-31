#include "engine_terms.h"

#include "../../plugin/interfaces/i_task_provider.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>

namespace cyxwiz::rl {

namespace {

using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

constexpr int kObservations = static_cast<int>(plugin::PluginTaskGroup::Observations);
constexpr int kRewards = static_cast<int>(plugin::PluginTaskGroup::Rewards);
constexpr int kEnds = static_cast<int>(plugin::PluginTaskGroup::Ends);
constexpr int kGroups[] = {kObservations, kRewards, kEnds};  // the ones that can have terms in Python
constexpr int kMostObserved = 1 << 20;  // numbers per copy
constexpr const char* kOwn = "Environment";  // the name of a reward its environment does not split, or of endings it does not name

std::string Who(int group, const std::string& name) {
    return (group == kObservations ? "Observation '" : group == kEnds ? "Ending '" : "Reward '") + name + "'";
}
std::string Who(const EngineTerm& term) { return Who(term.kind.group, term.name); }

double Seconds(Clock::duration time) { return std::chrono::duration<double>(time).count(); }

// "project.hopper.terms" and "Upright" of "py:project.hopper.terms/Upright"
void SplitKind(const std::string& kind, std::string& bundle, std::string& name) {
    const std::string rest = kind.substr(std::string(kPythonTermPrefix).size());
    const size_t slash = rest.rfind('/');
    bundle = rest.substr(0, slash);
    name = slash == std::string::npos ? std::string() : rest.substr(slash + 1);
}

// A term of the task as its kind takes it. False with what is wrong and the setting it is about.
bool Resolve(int group, const TaskTerm& term, const std::vector<TaskSetting>& settings, EngineTerm& out,
             std::string& error, std::string& key) {
    const std::string who = Who(group, term.name);
    key = "kind";
    if (!EngineTermRegistry::Instance().Find(term.kind, out.kind)) {
        std::string bundle;
        std::string name;
        SplitKind(term.kind, bundle, name);
        const auto kinds = EngineTermRegistry::Instance().Kinds();
        const bool here = std::any_of(kinds.begin(), kinds.end(), [&](const auto& k) { return k.provider == bundle; });
        error = who + ": the Python bundle " + bundle + (here ? " has no term '" + name + "'." : " is not on this PC.");
        return false;
    }
    if (!out.kind.approved) {
        error = who + ": the code of Python bundle " + out.kind.provider +
                (out.kind.changed ? " changed since it was approved." : " is not approved yet.");
        return false;
    }
    out.name = term.name;
    for (const auto& [name, value] : term.params) {
        key = name;
        if (name == kTermWeight && group == kRewards) {
            if (!ResolveTaskNumber(value, settings, out.weight)) {
                error = who + ": the weight is not a number.";
                return false;
            }
            continue;
        }
        double number = 0.0;
        switch (value.kind) {
            case TaskValue::Kind::None: break;
            case TaskValue::Kind::Text:
                if (!value.text.empty()) out.settings[name] = value.text;
                break;
            case TaskValue::Kind::Flag: out.settings[name] = value.flag ? "true" : "false"; break;
            case TaskValue::Kind::Number:
            case TaskValue::Kind::Setting:
                if (!ResolveTaskNumber(value, settings, number)) {
                    error = who + ": '" + name + "' takes the task setting '" + value.text + "', which is not there.";
                    return false;
                }
                out.settings[name] = NumberText(number);
                break;
            case TaskValue::Kind::Numbers:
            case TaskValue::Kind::Texts:
                error = who + ": '" + name + "' takes one value, not a list.";
                return false;
        }
    }
    for (const auto& p : out.kind.parameters) {
        if (p.kind != EngineTermParameter::Kind::Quantity || out.settings.count(p.name)) continue;
        if (p.default_value.empty()) {
            key = p.name;
            error = who + ": pick the quantity for '" + p.name + "'.";
            return false;
        }
        out.settings[p.name] = p.default_value;
    }
    key.clear();
    const std::string refused = out.kind.check ? out.kind.check(out.settings) : std::string();
    if (refused.empty()) return true;
    for (const auto& [name, value] : out.settings)
        if (refused.rfind(name + " ", 0) == 0) key = name;
    error = who + ": " + refused + ".";
    return false;
}

// What an environment cannot give a term; `key`: the setting it is about. Empty: nothing.
std::string EnvironmentProblem(const EngineTerm& term, const plugin::PluginEnvironmentInfo& environment, std::string& key) {
    if (term.kind.group == kEnds && !environment.restarts_copies) {
        key = "kind";
        return Who(term) + ": " + environment.name +
               " takes no ending in Python: its plugin cannot start one copy again by itself.";
    }
    for (const auto& p : term.kind.parameters) {
        if (p.kind != EngineTermParameter::Kind::Quantity) continue;
        key = p.name;
        const std::string& name = term.settings.at(p.name);  // Resolve saw to it
        const auto found = std::find_if(environment.quantities.begin(), environment.quantities.end(),
                                        [&name](const auto& q) { return q.name == name; });
        if (found == environment.quantities.end())
            return Who(term) + ": " + environment.name + " does not measure '" + name + "' (picked for '" + p.name + "').";
        if (p.size > 0 && found->size != p.size)
            return Who(term) + ": '" + p.name + "' needs " + std::to_string(p.size) +
                   (p.size == 1 ? " number" : " numbers") + " per copy; '" + name + "' has " + std::to_string(found->size) + ".";
    }
    key.clear();
    return {};
}

const char* GroupKey(int group) { return group == kObservations ? "observations" : group == kEnds ? "ends" : "rewards"; }
// The method a term answers with
const char* Method(int group) { return group == kObservations ? "observe" : group == kEnds ? "ended" : "value"; }

using GroupTerms = std::array<std::vector<TaskTerm>, kTaskGroupCount>;

// What the setting's text holds: the terms by group, and the code they were stamped with
bool ReadText(const std::string& text, GroupTerms& groups, Json& code, std::string& error) {
    groups = {};
    code = Json::object();
    if (text.empty()) return true;
    const Json json = Json::parse(text, nullptr, false);
    if (!json.is_object()) {
        error = "The task's Python terms cannot be read.";
        return false;
    }
    if (json.contains("code") && json["code"].is_object()) code = json["code"];
    for (const int g : kGroups)
        if (const auto terms = json.find(GroupKey(g)); terms != json.end())
            if (!ReadTaskTerms(terms->dump(), groups[static_cast<size_t>(g)], error)) return false;
    return true;
}

std::string WriteText(const GroupTerms& groups, const Json& code) {
    Json json = Json::object();
    for (const int g : kGroups)
        if (const auto& terms = groups[static_cast<size_t>(g)]; !terms.empty())
            json[GroupKey(g)] = Json::parse(WriteTaskTerms(terms));
    if (!code.empty()) json["code"] = code;
    return json.dump();
}

}  // namespace

bool IsEngineTermKind(const std::string& kind) { return kind.rfind(kPythonTermPrefix, 0) == 0; }

EngineTermRegistry& EngineTermRegistry::Instance() {
    static EngineTermRegistry registry;
    return registry;
}

void EngineTermRegistry::Set(std::vector<EngineTermKind> kinds, EngineTermsMaker maker) {
    std::stable_sort(kinds.begin(), kinds.end(),
                     [](const EngineTermKind& a, const EngineTermKind& b) { return a.label < b.label; });
    std::lock_guard<std::mutex> lock(mutex_);
    kinds_ = std::move(kinds);
    maker_ = std::move(maker);
    ++changes_;
}

std::vector<EngineTermKind> EngineTermRegistry::Kinds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return kinds_;
}

bool EngineTermRegistry::Find(const std::string& id, EngineTermKind& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kind : kinds_) {
        if (kind.id != id) continue;
        out = kind;
        return true;
    }
    return false;
}

uint64_t EngineTermRegistry::Changes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return changes_;
}

std::unique_ptr<IEngineTerms> EngineTermRegistry::Make(const std::vector<EngineTerm>& terms, std::string& error) const {
    EngineTermsMaker maker;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        maker = maker_;  // called outside the lock: it loads the terms' code
    }
    if (!maker) {
        error = "The task's Python terms cannot run here.";
        return nullptr;
    }
    return maker(terms, error);
}

SplitTask SplitTaskDocument(const TaskDocument& document) {
    SplitTask split;
    split.plugin = document;
    GroupTerms engine;
    for (int g = 0; g < kTaskGroupCount; ++g) {
        const auto at = static_cast<size_t>(g);
        auto& kept = split.plugin.groups[at];
        kept.clear();
        for (size_t t = 0; t < document.groups[at].size(); ++t) {
            const TaskTerm& term = document.groups[at][t];
            if (!IsEngineTermKind(term.kind)) {
                kept.push_back(term);
                split.places[at].push_back(static_cast<int>(t));
                continue;
            }
            TaskTerm resolved = term;
            for (auto& [key, value] : resolved.params) {
                double number = 0.0;
                if (value.kind == TaskValue::Kind::Setting && ResolveTaskNumber(value, document.settings, number))
                    value = TaskValue::Number(number);
            }
            engine[at].push_back(std::move(resolved));
            ++split.plugin.engine_terms[at];
            ++split.engine_term_count;
        }
    }
    if (split.engine_term_count > 0) split.engine_terms = WriteText(engine, Json::object());
    return split;
}

TaskProblem FindEngineTermProblem(const TaskDocument& document, const plugin::PluginEnvironmentInfo* environment) {
    for (int g = 0; g < kTaskGroupCount; ++g) {
        const auto& terms = document.groups[static_cast<size_t>(g)];
        for (size_t t = 0; t < terms.size(); ++t) {
            if (!IsEngineTermKind(terms[t].kind)) continue;
            TaskProblem problem;
            problem.group = g;
            problem.term = static_cast<int>(t);
            EngineTerm made;
            if (!Resolve(g, terms[t], document.settings, made, problem.message, problem.key)) return problem;
            if (made.kind.group != g) {
                problem.key = "kind";
                problem.message = "'" + terms[t].name + "': " + made.kind.label + " is a term for " +
                                  TaskGroupLabel(made.kind.group) + ", not for " + TaskGroupLabel(g) + ".";
                return problem;
            }
            if (g == kObservations &&
                std::all_of(terms.begin(), terms.end(), [](const TaskTerm& one) { return IsEngineTermKind(one.kind); })) {
                problem.key.clear();
                problem.message = "The task observes only Python terms: add one of the plugin's own to Observations.";
                return problem;
            }
            if (environment) problem.message = EnvironmentProblem(made, *environment, problem.key);
            if (!problem.message.empty()) return problem;
        }
    }
    return {};
}

bool ReadEngineTerms(const std::string& text, std::vector<EngineTerm>& terms, std::string& error) {
    terms.clear();
    GroupTerms read;
    Json code;
    if (!ReadText(text, read, code, error)) return false;
    for (const int g : kGroups) {
        for (const auto& term : read[static_cast<size_t>(g)]) {
            EngineTerm made;
            std::string key;
            if (!Resolve(g, term, {}, made, error, key)) return false;
            if (made.kind.group != g) {
                error = Who(g, term.name) + ": " + made.kind.label + " is a term for " + TaskGroupLabel(made.kind.group) + ".";
                return false;
            }
            terms.push_back(std::move(made));
        }
    }
    return true;
}

std::string StampEngineTerms(const std::string& text) {
    GroupTerms groups;
    Json code;
    std::string error;
    if (text.empty() || !ReadText(text, groups, code, error)) return text;
    code = Json::object();
    for (const auto& terms : groups) {
        for (const auto& term : terms) {
            EngineTermKind kind;
            if (EngineTermRegistry::Instance().Find(term.kind, kind))
                code[term.kind] = Json{{"version", kind.version}, {"hash", kind.content_hash}};
        }
    }
    return WriteText(groups, code);
}

std::string MixEngineTerms(const std::string& task_of, const std::string& observations_of) {
    GroupTerms mixed, observing;
    Json code, observing_code;
    std::string error;
    if (!ReadText(task_of, mixed, code, error) || !ReadText(observations_of, observing, observing_code, error))
        return task_of;
    mixed[kObservations] = std::move(observing[kObservations]);
    Json stamps = Json::object();
    for (const int g : kGroups) {
        const Json& from = g == kObservations ? observing_code : code;
        for (const auto& term : mixed[static_cast<size_t>(g)])
            if (const auto stamp = from.find(term.kind); stamp != from.end()) stamps[term.kind] = *stamp;
    }
    const bool none = std::all_of(mixed.begin(), mixed.end(), [](const auto& terms) { return terms.empty(); });
    return none ? std::string() : WriteText(mixed, stamps);
}

std::string EngineTermsCodeChange(const std::string& text) {
    GroupTerms groups;
    Json code;
    std::string error;
    if (text.empty() || !ReadText(text, groups, code, error)) return {};
    std::string changed;
    for (const auto& terms : groups) {
        for (const auto& term : terms) {
            EngineTermKind kind;
            const auto stamp = code.find(term.kind);
            if (stamp == code.end() || !stamp->is_object() || !EngineTermRegistry::Instance().Find(term.kind, kind)) continue;
            const auto hash = stamp->find("hash");
            if (hash != stamp->end() && hash->is_string() && hash->get<std::string>() != kind.content_hash)
                changed += (changed.empty() ? "'" : ", '") + term.name + "'";
        }
    }
    if (changed.empty()) return {};
    return "The Python code of " + changed + " has changed since this policy was trained.";
}

std::string TermFailedWords(const EngineTerm& term) { return Who(term) + " failed: "; }

FailedTerm FindFailedTerm(const std::string& message) {
    const std::string line = message.substr(0, message.find('\n'));  // "PPO training failed: Reward 'upright' failed: ..."
    FailedTerm found;
    size_t first = std::string::npos;
    for (const int g : kGroups) {
        // A term's name can hold a quote: to the words after it, on the first line
        const std::string words = Who(g, "") + " failed: ";  // "Reward '' failed: "
        const size_t split = words.find('\'') + 1;
        const size_t start = line.find(words.substr(0, split));
        if (start == std::string::npos || start >= first) continue;
        const size_t end = line.find(words.substr(split), start + split);
        if (end == std::string::npos) continue;
        first = start;
        found = {g, line.substr(start + split, end - start - split)};
    }
    return found;
}

bool EngineTermRun::Describe(const std::vector<EngineTerm>& terms, plugin::PluginEnvironmentInfo& info,
                             std::string& error) {
    if (terms.empty()) return true;
    std::string key;
    for (const auto& term : terms) {
        const std::string problem = EnvironmentProblem(term, info, key);
        if (problem.empty()) continue;
        error = problem;
        return false;
    }
    int64_t observed = info.ObservationSize();
    std::vector<plugin::PluginObservationGroup> observing;
    bool rewards = false;
    bool ends = false;
    for (const auto& term : terms) {
        if (term.kind.group == kObservations) {
            observed += term.kind.size;
            observing.push_back({term.name, term.kind.size});
        }
        rewards = rewards || term.kind.group == kRewards;
        ends = ends || term.kind.group == kEnds;
    }
    if (observed > kMostObserved) {
        error = "The task observes more than " + std::to_string(kMostObserved) + " numbers per copy.";
        return false;
    }
    // After what the policy sees of the plugin's, before what only a value network may see
    const auto rest = std::find_if(info.observation.begin(), info.observation.end(),
                                   [](const auto& group) { return !group.policy_sees; });
    info.observation.insert(rest, observing.begin(), observing.end());
    // An environment that takes its task from the graph has no reward and no ending beside the task's terms
    if (rewards && info.reward_terms.empty() && info.task_setting.empty())
        info.reward_terms.push_back({kOwn, "The environment's own reward"});
    if (ends && info.endings.empty() && info.task_setting.empty()) info.endings.push_back(kOwn);
    for (const auto& term : terms) {
        if (term.kind.group == kRewards)
            info.reward_terms.push_back({term.name, term.kind.label + " (Python) \xC3\x97 " + NumberText(term.weight)});
        else if (term.kind.group == kEnds)
            info.endings.push_back(term.name);
    }
    return true;
}

std::unique_ptr<EngineTermRun> EngineTermRun::Create(std::vector<EngineTerm> terms,
                                                     const plugin::PluginEnvironmentInfo& described,
                                                     const plugin::PluginEnvironmentInfo& plugin, int copies,
                                                     std::string& error) {
    std::unique_ptr<EngineTermRun> run(new EngineTermRun());
    run->copies_ = copies;
    run->plugin_terms_ = static_cast<int>(plugin.reward_terms.size());
    run->plugin_endings_ = static_cast<int>(plugin.endings.size());
    run->columns_ = static_cast<int>(described.reward_terms.size());
    run->observation_size_ = plugin.ObservationSize();
    run->policy_size_ = plugin.PolicyObservationSize();
    run->action_size_ = described.ActionSize();
    run->seconds_ = described.step_seconds;
    for (const auto& term : terms) {
        for (const auto& p : term.kind.parameters) {
            if (p.kind != EngineTermParameter::Kind::Quantity) continue;
            const std::string& name = term.settings.at(p.name);
            auto& names = run->quantity_names_;
            if (std::find(names.begin(), names.end(), name) != names.end()) continue;
            for (const auto& q : described.quantities) {  // Describe saw to it that one is
                if (q.name != name) continue;
                names.push_back(name);
                run->quantity_sizes_.push_back(q.size);
                run->quantity_width_ += q.size;
            }
        }
    }
    run->code_ = EngineTermRegistry::Instance().Make(terms, error);
    if (!run->code_) return nullptr;
    const auto n = static_cast<size_t>(copies);
    run->plugin_columns_.resize(n * static_cast<size_t>(run->plugin_terms_));
    run->plugin_observations_.resize(n * static_cast<size_t>(run->observation_size_));
    run->final_observations_.resize(run->plugin_observations_.size());
    run->observations_.resize(run->plugin_observations_.size());
    run->actions_.resize(n * static_cast<size_t>(run->action_size_));
    run->quantities_.resize(n * static_cast<size_t>(run->quantity_width_));
    run->final_quantities_.resize(run->quantities_.size());
    run->shown_quantities_.resize(run->quantities_.size());
    run->terminated_.resize(n);
    run->truncated_.resize(n);
    run->restarted_.resize(n);
    for (auto& term : terms) {
        Group& group = run->Of(term.kind.group);
        group.width += term.kind.size;
        group.terms.push_back(std::move(term));
    }
    for (const int g : kGroups) {
        Group& group = run->Of(g);
        group.answers.resize(n * static_cast<size_t>(group.width));
    }
    run->endings_before_ = static_cast<int>(described.endings.size() - run->ending_.terms.size());
    EngineTermStep& shown = run->shown_;
    shown.copies = copies;
    shown.seconds = run->seconds_;
    shown.action_size = run->action_size_;
    shown.observations = run->observations_.data();
    shown.observation_size = run->observation_size_;
    shown.terminated = run->terminated_.data();
    shown.truncated = run->truncated_.data();
    size_t before = 0;
    for (size_t q = 0; q < run->quantity_names_.size(); ++q) {
        shown.quantities.push_back(
            {run->quantity_names_[q], run->quantity_sizes_[q], run->shown_quantities_.data() + before * n});
        before += static_cast<size_t>(run->quantity_sizes_[q]);
    }
    return run;
}

EngineTermRun::Group& EngineTermRun::Of(int group) {
    return group == kObservations ? observing_ : group == kEnds ? ending_ : rewarding_;
}

bool EngineTermRun::AskOnce(int group, std::vector<float>& answers, std::string& error) {
    if (!code_->Answer(shown_, group, answers.data(), error)) return false;
    const auto n = static_cast<size_t>(copies_);
    const float* answer = answers.data();
    for (const auto& term : Of(group).terms) {
        const auto size = static_cast<size_t>(term.kind.size);
        for (size_t i = 0; i < n * size; ++i) {
            const bool number = std::abs(term.weight * static_cast<double>(answer[i])) <= std::numeric_limits<float>::max();
            // A number that is neither would end episodes the code did not mean to end
            if (number && (group != kEnds || answer[i] == 0.0f || answer[i] == 1.0f)) continue;
            error = TermFailedWords(term) + "it gave " +
                    (std::isnan(answer[i]) ? "nan"
                     : std::isinf(answer[i]) ? "inf"
                     : number ? NumberText(answer[i])
                              : "too large a number") +
                    " for copy " + std::to_string(i / size) + " (" + term.kind.entry + "." + Method(group) + " in " +
                    term.kind.code_path + ")." +
                    (group == kEnds ? " An ending gives 1 for a copy it ends and 0 for one that goes on, as a comparison does." : "");
            return false;
        }
        answer += n * size;
    }
    return true;
}

bool EngineTermRun::Ask(int group, std::string& error, double* seconds, bool reset) {
    Group& asked = Of(group);
    if (asked.terms.empty()) return true;
    const auto started = Clock::now();
    if (!AskOnce(group, asked.answers, error)) return false;
    if (seconds) *seconds += Seconds(Clock::now() - started);
    bool& check = reset ? check_first_reset_ : asked.check_first_step;
    if (!check) return true;
    // Only the startup comparison needs a second copy of the answers.
    std::vector<float> again(asked.answers.size());
    if (!AskOnce(group, again, error)) return false;
    const float* first = asked.answers.data();
    const float* second = again.data();
    for (const auto& term : asked.terms) {
        const size_t numbers = static_cast<size_t>(copies_) * static_cast<size_t>(term.kind.size);
        if (!std::equal(first, first + numbers, second)) {
            error = TermFailedWords(term) +
                    "it gave two answers for the same step: a term must not use random numbers or remember earlier steps.";
            return false;
        }
        first += numbers;
        second += numbers;
    }
    check = false;
    return true;
}

void EngineTermRun::ShowQuantities(const uint8_t* terminated, const uint8_t* truncated) {
    const auto n = static_cast<size_t>(copies_);
    const auto width = static_cast<size_t>(quantity_width_);
    for (size_t c = 0; c < n; ++c) {
        const bool ended = terminated && (terminated[c] != 0 || truncated[c] != 0);
        const float* measured = (ended ? final_quantities_ : quantities_).data() + c * width;
        size_t before = 0;  // numbers per copy of the quantities before this one
        for (const int size : quantity_sizes_) {
            const auto wide = static_cast<size_t>(size);
            std::copy_n(measured + before, wide, shown_quantities_.data() + before * n + c * wide);
            before += wide;
        }
    }
}

void EngineTermRun::TakeRows(const float* rows, size_t wide, size_t copies, size_t narrow, std::vector<float>& plugin_rows) {
    for (size_t c = 0; c < copies; ++c) std::copy_n(rows + c * wide, narrow, plugin_rows.data() + c * narrow);
}

void EngineTermRun::TakeObservations(const float* rows, std::vector<float>& plugin_rows) const {
    const auto obs = static_cast<size_t>(observation_size_), seen = static_cast<size_t>(policy_size_);
    const auto terms = static_cast<size_t>(observing_.width);
    for (size_t c = 0; c < static_cast<size_t>(copies_); ++c) {
        const float* row = rows + c * (obs + terms);
        float* plugin_row = std::copy_n(row, seen, plugin_rows.data() + c * obs);
        std::copy_n(row + seen + terms, obs - seen, plugin_row);
    }
}

void EngineTermRun::WriteObservation(const float* plugin_row, size_t copy, float* row) const {
    const auto obs = static_cast<size_t>(observation_size_), seen = static_cast<size_t>(policy_size_);
    row = std::copy_n(plugin_row, seen, row);
    const float* answer = observing_.answers.data();
    for (const auto& term : observing_.terms) {
        const auto size = static_cast<size_t>(term.kind.size);
        row = std::copy_n(answer + copy * size, size, row);
        answer += static_cast<size_t>(copies_) * size;
    }
    std::copy_n(plugin_row + seen, obs - seen, row);
}

bool EngineTermRun::EndCopies(const plugin::PluginEnvironmentStepBuffers& out,
                              const plugin::PluginEnvironmentStepBuffers& plugin_out, const Restart& restart,
                              double& seconds, std::string& error) {
    if (ending_.terms.empty()) return true;
    if (!Ask(kEnds, error, &seconds)) return false;
    const auto n = static_cast<size_t>(copies_);
    const auto obs = static_cast<size_t>(observation_size_);
    const auto width = static_cast<size_t>(quantity_width_);
    const size_t count = ending_.terms.size();
    bool any = false;
    for (size_t c = 0; c < n; ++c) {
        restarted_[c] = 0;
        const bool terminated = out.terminated[c] != 0;
        // An environment that names no ending: its own are "Environment", or (a task's) there are none
        if (out.ended_by && plugin_endings_ == 0) out.ended_by[c] = terminated ? endings_before_ - 1 : -1;
        if (terminated) continue;
        size_t by = 0;
        while (by < count && ending_.answers[by * n + c] == 0.0f) ++by;
        if (by == count) continue;
        if (out.truncated[c] == 0) {  // its episode went on: the state it is in is the one it ends on
            std::copy_n(plugin_out.observations + c * obs, obs, plugin_out.final_observations + c * obs);
            std::copy_n(quantities_.data() + c * width, width, final_quantities_.data() + c * width);
            restarted_[c] = 1;
            any = true;
        }
        out.terminated[c] = 1;
        out.truncated[c] = 0;
        terminated_[c] = 1.0f;
        truncated_[c] = 0.0f;
        if (out.ended_by) out.ended_by[c] = endings_before_ + static_cast<int32_t>(by);
    }
    return !any || restart(restarted_.data(), plugin_out.observations, error);
}

bool EngineTermRun::RunReset(float* observations, const Reset& reset, const ReadQuantities& read, std::string& error) {
    if (observing_.terms.empty()) return reset(observations, error);
    const auto n = static_cast<size_t>(copies_);
    const auto obs = static_cast<size_t>(observation_size_);
    const size_t wide = obs + static_cast<size_t>(observing_.width);
    TakeObservations(observations, plugin_observations_);
    if (!reset(plugin_observations_.data(), error)) return false;
    if (quantity_width_ > 0 && !read(quantities_.data(), nullptr, error)) return false;
    ShowQuantities(nullptr, nullptr);
    std::copy(plugin_observations_.begin(), plugin_observations_.end(), observations_.begin());
    std::fill(terminated_.begin(), terminated_.end(), 0.0f);
    std::fill(truncated_.begin(), truncated_.end(), 0.0f);
    std::fill(actions_.begin(), actions_.end(), 0.0f);
    shown_.actions = actions_.data();
    if (!Ask(kObservations, error, nullptr, /*reset=*/true)) return false;
    for (size_t c = 0; c < n; ++c) WriteObservation(plugin_observations_.data() + c * obs, c, observations + c * wide);
    return true;
}

bool EngineTermRun::RunStep(const float* actions, const plugin::PluginEnvironmentStepBuffers& out, const Step& step,
                            const ReadQuantities& read, const Restart& restart, std::string& error) {
    const auto started = Clock::now();
    const auto n = static_cast<size_t>(copies_);
    const auto obs = static_cast<size_t>(observation_size_);
    const auto own = static_cast<size_t>(plugin_terms_);
    const bool observing = !observing_.terms.empty();
    const bool rewarding = !rewarding_.terms.empty();

    // The plugin's step: its observation and its reward terms in their own narrower rows
    plugin::PluginEnvironmentStepBuffers plugin_out = out;
    if (observing) {
        TakeObservations(out.observations, plugin_observations_);
        if (out.final_observations) TakeObservations(out.final_observations, final_observations_);
        plugin_out.observations = plugin_observations_.data();
    }
    if (observing || !out.final_observations) plugin_out.final_observations = final_observations_.data();
    if (rewarding && out.reward_terms && own > 0)
        TakeRows(out.reward_terms, static_cast<size_t>(columns_), n, own, plugin_columns_);
    if (rewarding) plugin_out.reward_terms = out.reward_terms && own > 0 ? plugin_columns_.data() : nullptr;
    if (plugin_endings_ == 0) plugin_out.ended_by = nullptr;
    if (!step(plugin_out, error)) return false;
    if (quantity_width_ > 0 && !read(quantities_.data(), final_quantities_.data(), error)) return false;
    const auto ended = [&out](size_t c) { return out.terminated[c] != 0 || out.truncated[c] != 0; };

    // What the terms are shown: a copy that ended is in the state it ended on
    for (size_t c = 0; c < n; ++c) {
        std::copy_n((ended(c) ? plugin_out.final_observations : plugin_out.observations) + c * obs, obs,
                    observations_.data() + c * obs);
        terminated_[c] = out.terminated[c] != 0 ? 1.0f : 0.0f;
        truncated_[c] = out.truncated[c] != 0 ? 1.0f : 0.0f;
    }
    ShowQuantities(out.terminated, out.truncated);
    shown_.actions = actions;

    double asked = 0.0;  // seconds in the terms' code
    if (!EndCopies(out, plugin_out, restart, asked, error)) return false;
    if (!Ask(kRewards, error, &asked) || !Ask(kObservations, error, &asked)) return false;
    if (observing) {
        bool any_ended = false;
        const size_t wide = obs + static_cast<size_t>(observing_.width);
        for (size_t c = 0; c < n; ++c) {
            any_ended = any_ended || ended(c);
            if (!ended(c)) WriteObservation(plugin_observations_.data() + c * obs, c, out.observations + c * wide);
            else if (out.final_observations)
                WriteObservation(final_observations_.data() + c * obs, c, out.final_observations + c * wide);
        }
        if (any_ended) {  // the first observation of those copies' next episodes
            // A copy a term ended started again after its quantities were read
            const bool again = !ending_.terms.empty() && std::count(restarted_.begin(), restarted_.end(), uint8_t{1}) > 0;
            if (again && quantity_width_ > 0 && !read(quantities_.data(), nullptr, error)) return false;
            ShowQuantities(nullptr, nullptr);
            const auto act = static_cast<size_t>(action_size_);
            for (size_t c = 0; c < n; ++c) {
                std::copy_n(plugin_observations_.data() + c * obs, obs, observations_.data() + c * obs);
                if (ended(c)) std::fill_n(actions_.data() + c * act, act, 0.0f);
                else std::copy_n(actions + c * act, act, actions_.data() + c * act);
                terminated_[c] = truncated_[c] = 0.0f;
            }
            shown_.actions = actions_.data();
            if (!Ask(kObservations, error, &asked)) return false;
            for (size_t c = 0; c < n; ++c)
                if (ended(c)) WriteObservation(plugin_observations_.data() + c * obs, c, out.observations + c * wide);
        }
    }

    // Each copy's reward, and each term's part of it
    if (rewarding) {
        const auto columns = static_cast<size_t>(columns_);
        const bool own_reward = columns > own + rewarding_.terms.size();  // Describe listed the environment's own reward
        for (size_t c = 0; c < n; ++c) {
            float* column = out.reward_terms ? out.reward_terms + c * columns : nullptr;
            if (column && own > 0) column = std::copy_n(plugin_columns_.data() + c * own, own, column);
            else if (column && own_reward) *column++ = out.rewards[c];
            double reward = out.rewards[c];
            for (size_t t = 0; t < rewarding_.terms.size(); ++t) {
                const double part = rewarding_.terms[t].weight * static_cast<double>(rewarding_.answers[t * n + c]);
                reward += part;
                if (column) *column++ = static_cast<float>(part);
            }
            if (!std::isfinite(reward) || std::abs(reward) > std::numeric_limits<float>::max()) {
                error = "Total reward for copy " + std::to_string(c) + " is outside the finite Float32 range.";
                return false;
            }
            out.rewards[c] = static_cast<float>(reward);
        }
    }
    // The first step loads and asks twice: it is not what a step costs
    if (steps_++ > 0) {
        terms_seconds_ += asked;
        step_seconds_ += Seconds(Clock::now() - started);
    }
    return true;
}

plugin::PluginEnvironmentStat EngineTermRun::Cost() const {
    if (steps_ < 2) return {};
    const size_t count = observing_.terms.size() + rewarding_.terms.size() + ending_.terms.size();
    const double milliseconds = 1000.0 * terms_seconds_ / static_cast<double>(steps_ - 1);
    char value[64];
    char note[64];
    std::snprintf(value, sizeof(value), milliseconds < 0.1 ? "%.3f ms a step" : "%.2f ms a step", milliseconds);
    std::snprintf(note, sizeof(note), "%.0f %% of a step \xC2\xB7 %zu %s",
                  step_seconds_ > 0.0 ? 100.0 * terms_seconds_ / step_seconds_ : 0.0, count,
                  count == 1 ? "term" : "terms");
    return {"Python terms", value, note};
}

}  // namespace cyxwiz::rl
