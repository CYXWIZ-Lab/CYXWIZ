#include "engine_terms.h"

#include "../../plugin/interfaces/i_task_provider.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace cyxwiz::rl {

namespace {

using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

constexpr int kRewards = static_cast<int>(plugin::PluginTaskGroup::Rewards);
constexpr const char* kOwnReward = "Environment";  // the column of a reward its environment does not split

std::string Who(const std::string& name) { return "Reward '" + name + "'"; }

double Seconds(Clock::duration time) { return std::chrono::duration<double>(time).count(); }

// "project.hopper.terms" and "Upright" of "py:project.hopper.terms/Upright"
void SplitKind(const std::string& kind, std::string& bundle, std::string& name) {
    const std::string rest = kind.substr(std::string(kPythonTermPrefix).size());
    const size_t slash = rest.rfind('/');
    bundle = rest.substr(0, slash);
    name = slash == std::string::npos ? std::string() : rest.substr(slash + 1);
}

// A term of the task as its kind takes it. False with what is wrong and the setting it is about.
bool Resolve(const TaskTerm& term, const std::vector<TaskSetting>& settings, EngineTerm& out, std::string& error,
             std::string& key) {
    const std::string who = Who(term.name);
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
        if (name == kTermWeight) {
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
std::string QuantityProblem(const EngineTerm& term, const plugin::PluginEnvironmentInfo& environment, std::string& key) {
    for (const auto& p : term.kind.parameters) {
        if (p.kind != EngineTermParameter::Kind::Quantity) continue;
        key = p.name;
        const std::string& name = term.settings.at(p.name);  // Resolve saw to it
        const auto found = std::find_if(environment.quantities.begin(), environment.quantities.end(),
                                        [&name](const auto& q) { return q.name == name; });
        if (found == environment.quantities.end())
            return Who(term.name) + ": " + environment.name + " does not measure '" + name + "' (picked for '" + p.name + "').";
        if (p.size > 0 && found->size != p.size)
            return Who(term.name) + ": '" + p.name + "' needs " + std::to_string(p.size) +
                   (p.size == 1 ? " number" : " numbers") + " per copy; '" + name + "' has " + std::to_string(found->size) + ".";
    }
    key.clear();
    return {};
}

// What the setting's text holds: the terms, and the code they were stamped with
bool ReadText(const std::string& text, std::vector<TaskTerm>& terms, Json& code, std::string& error) {
    terms.clear();
    code = Json::object();
    if (text.empty()) return true;
    const Json json = Json::parse(text, nullptr, false);
    if (!json.is_object() || !json.contains("terms")) {
        error = "The task's Python terms cannot be read.";
        return false;
    }
    if (json.contains("code") && json["code"].is_object()) code = json["code"];
    return ReadTaskTerms(json["terms"].dump(), terms, error);
}

std::string WriteText(const std::vector<TaskTerm>& terms, const Json& code) {
    Json json{{"terms", Json::parse(WriteTaskTerms(terms))}};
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
    std::vector<TaskTerm> engine;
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
            engine.push_back(std::move(resolved));
            ++split.plugin.engine_terms[at];
        }
    }
    split.engine_term_count = static_cast<int>(engine.size());
    if (!engine.empty()) split.engine_terms = WriteText(engine, Json::object());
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
            if (!Resolve(terms[t], document.settings, made, problem.message, problem.key)) return problem;
            if (made.kind.group != g) {
                problem.key = "kind";
                problem.message = "'" + terms[t].name + "': " + made.kind.label + " is a term for " +
                                  TaskGroupLabel(made.kind.group) + ", not for " + TaskGroupLabel(g) + ".";
                return problem;
            }
            if (environment) problem.message = QuantityProblem(made, *environment, problem.key);
            if (!problem.message.empty()) return problem;
        }
    }
    return {};
}

bool ReadEngineTerms(const std::string& text, std::vector<EngineTerm>& terms, std::string& error) {
    terms.clear();
    std::vector<TaskTerm> read;
    Json code;
    if (!ReadText(text, read, code, error)) return false;
    for (const auto& term : read) {
        EngineTerm made;
        std::string key;
        if (!Resolve(term, {}, made, error, key)) return false;
        if (made.kind.group != kRewards) {
            error = "'" + term.name + "' is not a reward term.";
            return false;
        }
        terms.push_back(std::move(made));
    }
    return true;
}

std::string StampEngineTerms(const std::string& text) {
    std::vector<TaskTerm> terms;
    Json code;
    std::string error;
    if (text.empty() || !ReadText(text, terms, code, error)) return text;
    code = Json::object();
    for (const auto& term : terms) {
        EngineTermKind kind;
        if (EngineTermRegistry::Instance().Find(term.kind, kind))
            code[term.kind] = Json{{"version", kind.version}, {"hash", kind.content_hash}};
    }
    return WriteText(terms, code);
}

std::string EngineTermsCodeChange(const std::string& text) {
    std::vector<TaskTerm> terms;
    Json code;
    std::string error;
    if (text.empty() || !ReadText(text, terms, code, error)) return {};
    std::string changed;
    for (const auto& term : terms) {
        EngineTermKind kind;
        const auto stamp = code.find(term.kind);
        if (stamp == code.end() || !stamp->is_object() || !EngineTermRegistry::Instance().Find(term.kind, kind)) continue;
        const auto hash = stamp->find("hash");
        if (hash != stamp->end() && hash->is_string() && hash->get<std::string>() != kind.content_hash)
            changed += (changed.empty() ? "'" : ", '") + term.name + "'";
    }
    if (changed.empty()) return {};
    return "The Python code of " + changed + " has changed since this policy was trained.";
}

std::string TermFailedWords(const std::string& term_name) { return Who(term_name) + " failed: "; }

std::string FailedTermName(const std::string& message) {
    // A term's name can hold a quote: to the words after it, on the first line
    const std::string line = message.substr(0, message.find('\n'));
    const std::string before = TermFailedWords("");  // "Reward '' failed: "
    const size_t split = before.find('\'') + 1;
    const size_t start = line.find(before.substr(0, split));
    if (start == std::string::npos) return {};
    const size_t end = line.find(before.substr(split), start + split);
    return end == std::string::npos ? std::string() : line.substr(start + split, end - start - split);
}

bool EngineTermRun::Describe(const std::vector<EngineTerm>& terms, plugin::PluginEnvironmentInfo& info,
                             std::string& error) {
    if (terms.empty()) return true;
    std::string key;
    for (const auto& term : terms) {
        const std::string problem = QuantityProblem(term, info, key);
        if (problem.empty()) continue;
        error = problem;
        return false;
    }
    // An environment that takes its task from the graph has no reward beside the task's terms
    if (info.reward_terms.empty() && info.task_setting.empty())
        info.reward_terms.push_back({kOwnReward, "The environment's own reward"});
    for (const auto& term : terms)
        info.reward_terms.push_back({term.name, term.kind.label + " (Python) \xC3\x97 " + NumberText(term.weight)});
    return true;
}

std::unique_ptr<EngineTermRun> EngineTermRun::Create(std::vector<EngineTerm> terms,
                                                     const plugin::PluginEnvironmentInfo& described, int plugin_terms,
                                                     int copies, std::string& error) {
    std::unique_ptr<EngineTermRun> run(new EngineTermRun());
    run->copies_ = copies;
    run->plugin_terms_ = plugin_terms;
    run->columns_ = static_cast<int>(described.reward_terms.size());
    run->observation_size_ = described.observation_size;
    run->action_size_ = described.action_size;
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
    run->plugin_columns_.resize(n * static_cast<size_t>(plugin_terms));
    run->final_observations_.resize(n * static_cast<size_t>(run->observation_size_));
    run->observations_.resize(run->final_observations_.size());
    run->quantities_.resize(n * static_cast<size_t>(run->quantity_width_));
    run->final_quantities_.resize(run->quantities_.size());
    run->shown_quantities_.resize(run->quantities_.size());
    run->terminated_.resize(n);
    run->truncated_.resize(n);
    run->answers_.resize(n * terms.size());
    run->again_.resize(run->answers_.size());
    run->terms_ = std::move(terms);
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

bool EngineTermRun::Ask(const EngineTermStep& step, std::vector<float>& answers, std::string& error) {
    if (!code_->Rewards(step, answers.data(), error)) return false;
    const auto n = static_cast<size_t>(copies_);
    for (size_t t = 0; t < terms_.size(); ++t) {
        for (size_t c = 0; c < n; ++c) {
            const float answer = answers[t * n + c];
            if (std::isfinite(static_cast<float>(terms_[t].weight * static_cast<double>(answer)))) continue;
            error = TermFailedWords(terms_[t].name) + "it gave " + (std::isnan(answer) ? "nan" : std::isinf(answer) ? "inf" : "too large a number") +
                    " for copy " + std::to_string(c) + " (" + terms_[t].kind.entry + ".value in " +
                    terms_[t].kind.code_path + ").";
            return false;
        }
    }
    return true;
}

bool EngineTermRun::RunStep(const float* actions, const plugin::PluginEnvironmentStepBuffers& out, const Step& step,
                            const ReadQuantities& read, std::string& error) {
    const auto started = Clock::now();
    const auto n = static_cast<size_t>(copies_);
    const auto obs = static_cast<size_t>(observation_size_);
    const auto own = static_cast<size_t>(plugin_terms_);
    const auto width = static_cast<size_t>(quantity_width_);

    // The plugin's step, its reward terms in their own narrower rows
    plugin::PluginEnvironmentStepBuffers plugin_out = out;
    if (!plugin_out.final_observations) plugin_out.final_observations = final_observations_.data();
    plugin_out.reward_terms = out.reward_terms && own > 0 ? plugin_columns_.data() : nullptr;
    if (!step(plugin_out, error)) return false;
    if (width > 0 && !read(quantities_.data(), final_quantities_.data(), error)) return false;

    // What the terms are shown: a copy that ended is in the state it ended on
    for (size_t c = 0; c < n; ++c) {
        const bool ended = out.terminated[c] != 0 || out.truncated[c] != 0;
        std::copy_n((ended ? plugin_out.final_observations : out.observations) + c * obs, obs, observations_.data() + c * obs);
        terminated_[c] = out.terminated[c] != 0 ? 1.0f : 0.0f;
        truncated_[c] = out.truncated[c] != 0 ? 1.0f : 0.0f;
        const float* measured = (ended ? final_quantities_ : quantities_).data() + c * width;
        size_t before = 0;  // numbers per copy of the quantities before this one
        for (const int size : quantity_sizes_) {
            const auto wide = static_cast<size_t>(size);
            std::copy_n(measured + before, wide, shown_quantities_.data() + before * n + c * wide);
            before += wide;
        }
    }
    shown_.actions = actions;

    const auto asked_at = Clock::now();
    if (!Ask(shown_, answers_, error)) return false;
    const auto answered_at = Clock::now();
    if (!asked_) {
        if (!Ask(shown_, again_, error)) return false;
        const auto differs = std::mismatch(answers_.begin(), answers_.end(), again_.begin()).first;
        if (differs != answers_.end()) {
            const size_t t = static_cast<size_t>(differs - answers_.begin()) / n;
            error = TermFailedWords(terms_[t].name) +
                    "it gave two answers for the same step: a term must not use random numbers or remember earlier steps.";
            return false;
        }
        asked_ = true;
    }

    // Each copy's reward, and each term's part of it
    const auto columns = static_cast<size_t>(columns_);
    const bool own_reward = columns > own + terms_.size();  // Describe listed the environment's own reward
    for (size_t c = 0; c < n; ++c) {
        float* column = out.reward_terms ? out.reward_terms + c * columns : nullptr;
        if (column && own > 0) column = std::copy_n(plugin_columns_.data() + c * own, own, column);
        else if (column && own_reward) *column++ = out.rewards[c];
        double reward = out.rewards[c];
        for (size_t t = 0; t < terms_.size(); ++t) {
            const double part = terms_[t].weight * static_cast<double>(answers_[t * n + c]);
            reward += part;
            if (column) *column++ = static_cast<float>(part);
        }
        out.rewards[c] = static_cast<float>(reward);
    }
    // The first step loads and asks twice: it is not what a step costs
    if (steps_++ > 0) {
        terms_seconds_ += Seconds(answered_at - asked_at);
        step_seconds_ += Seconds(Clock::now() - started);
    }
    return true;
}

plugin::PluginEnvironmentStat EngineTermRun::Cost() const {
    if (steps_ < 2) return {};
    const double milliseconds = 1000.0 * terms_seconds_ / static_cast<double>(steps_ - 1);
    char value[64];
    char note[64];
    std::snprintf(value, sizeof(value), milliseconds < 0.1 ? "%.3f ms a step" : "%.2f ms a step", milliseconds);
    std::snprintf(note, sizeof(note), "%.0f %% of a step \xC2\xB7 %zu %s",
                  step_seconds_ > 0.0 ? 100.0 * terms_seconds_ / step_seconds_ : 0.0, terms_.size(),
                  terms_.size() == 1 ? "term" : "terms");
    return {"Python terms", value, note};
}

}  // namespace cyxwiz::rl
