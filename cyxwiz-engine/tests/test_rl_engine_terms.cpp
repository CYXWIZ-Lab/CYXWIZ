// A task's Python terms without Python (TOFIX258): the terms are taken out of
// the plugin's task document, checked against the kinds there are, and run by
// the registry's environment batch on the built-in Cart Pole, with a scripted
// evaluator in place of the bundle's code. The same copies stepped without the
// terms give what every number must be.

#include "../src/core/rl/engine_terms.h"
#include "../src/plugin/registries/plugin_environment_registry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;
using rl::EngineTerm;
using rl::EngineTermKind;
using rl::EngineTermParameter;
using rl::EngineTermStep;
using rl::TaskTerm;
using rl::TaskValue;

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

constexpr const char* kCartPole = "cyxwiz.builtin:CartPole-v1";
constexpr const char* kUpright = "py:com.example.terms/Upright";
constexpr const char* kTravel = "py:com.example.terms/Travel";
constexpr const char* kWatch = "py:com.example.terms/Watch";
constexpr const char* kLean = "py:com.example.terms/Lean";
constexpr const char* kFell = "py:com.example.terms/Fell";

// What the scripted code answers, by the term's entry class
using Answer = std::function<bool(const EngineTerm& term, const EngineTermStep& step, float* out, std::string& error)>;
Answer g_answer;
int g_made = 0;

class ScriptedTerms final : public rl::IEngineTerms {
public:
    explicit ScriptedTerms(std::vector<EngineTerm> terms) : terms_(std::move(terms)) {}
    bool Answer(const EngineTermStep& step, int group, float* answers, std::string& error) override {
        for (const auto& term : terms_) {
            if (term.kind.group != group) continue;
            if (!g_answer(term, step, answers, error)) return false;
            answers += static_cast<size_t>(step.copies) * static_cast<size_t>(term.kind.size);
        }
        return true;
    }

private:
    std::vector<EngineTerm> terms_;
};

const float* Quantity(const EngineTermStep& step, const std::string& name, int* size = nullptr) {
    for (const auto& q : step.quantities) {
        if (q.name != name) continue;
        if (size) *size = q.size;
        return q.values;
    }
    return nullptr;
}

EngineTermKind Kind(const std::string& id, const std::string& entry, const std::string& hash = "sha256:one") {
    EngineTermKind kind;
    kind.id = id;
    kind.label = entry;
    kind.provider = "com.example.terms";
    kind.version = "1.0.0";
    kind.content_hash = hash;
    kind.code_path = "terms.cyxnode/node.py";
    kind.entry = entry;
    kind.approved = true;
    EngineTermParameter angle;
    angle.name = "angle";
    angle.kind = EngineTermParameter::Kind::Quantity;
    angle.size = 1;
    EngineTermParameter target;
    target.name = "target";
    target.default_value = "0";
    kind.parameters = {angle, target};
    kind.check = [](const std::map<std::string, std::string>& settings) {
        const auto it = settings.find("target");
        return it != settings.end() && std::strtod(it->second.c_str(), nullptr) < 0.0 ? std::string("target must be at least 0")
                                                                                     : std::string();
    };
    return kind;
}

// An observation of `size` numbers per copy
EngineTermKind Seen(const std::string& id, const std::string& entry, int size) {
    EngineTermKind kind = Kind(id, entry);
    kind.group = 0;
    kind.size = size;
    return kind;
}

EngineTermKind Ends(const std::string& id, const std::string& entry) {
    EngineTermKind kind = Kind(id, entry);
    kind.group = 2;
    return kind;
}

void Install(std::vector<EngineTermKind> kinds) {
    rl::EngineTermRegistry::Instance().Set(std::move(kinds),
                                           [](const std::vector<EngineTerm>& terms, std::string&) {
                                               ++g_made;
                                               return std::make_unique<ScriptedTerms>(terms);
                                           });
}

TaskTerm Term(const std::string& kind, const std::string& name, rl::TaskValues params = {}) {
    TaskTerm term;
    term.kind = kind;
    term.name = name;
    term.params = std::move(params);
    return term;
}

std::string Terms(const std::vector<TaskTerm>& rewards, const std::vector<TaskTerm>& observations = {},
                  const std::vector<TaskTerm>& ends = {}) {
    rl::TaskDocument document;
    document.groups[0] = observations;
    document.groups[1] = rewards;
    document.groups[2] = ends;
    return rl::SplitTaskDocument(document).engine_terms;
}

void CheckSplit() {
    rl::TaskDocument document;
    document.model = "robot";
    document.settings = {{"top_speed", "Top speed", 1.5}};
    document.groups[0] = {Term("joints", "joints")};
    document.groups[1] = {Term("travel", "forward"),
                          Term(kUpright, "upright", {{"weight", TaskValue::Setting("top_speed", 2.0)},
                                                     {"angle", TaskValue::Text("pole.angle")},
                                                     {"target", TaskValue::Setting("top_speed", 1.0)}}),
                          Term("energy", "energy")};
    const auto split = rl::SplitTaskDocument(document);
    Check(split.plugin.groups[1].size() == 2 && split.plugin.groups[1][1].name == "energy" &&
              split.plugin.groups[0].size() == 1 && split.plugin.model == "robot" && split.plugin.settings.size() == 1,
          "the plugin's task has the Engine's terms taken out and nothing else");
    Check(split.engine_term_count == 1 && split.places[1] == std::vector<int>({0, 2}),
          "each term left knows its place in the whole task");
    Install({Kind(kUpright, "Upright")});
    Check(rl::FindEngineTermProblem(document).message.empty(), "a task whose terms are here and approved has no problem");
    std::vector<EngineTerm> terms;
    std::string error;
    Check(rl::ReadEngineTerms(split.engine_terms, terms, error) && terms.size() == 1 && terms[0].weight == 3.0 &&
              terms[0].settings.at("target") == "1.5" && terms[0].settings.at("angle") == "pole.angle",
          "a value that takes a task setting is the number it comes to: " + error);

    // A task whose rewards are all the Engine's: the plugin is told how many it does not see
    document.groups[1] = {Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}}),
                          Term(kUpright, "again", {{"angle", TaskValue::Text("pole.angle")}})};
    const auto all = rl::SplitTaskDocument(document);
    Check(all.plugin.groups[1].empty() && all.plugin.engine_terms[1] == 2, "both rewards are the Engine's own");
    Check(Has(rl::WriteTaskDocument(all.plugin), "\"engine_terms\":{\"rewards\":2}"),
          "the plugin's document says how many rewards the Engine adds: " + rl::WriteTaskDocument(all.plugin));
    Check(rl::ReadEngineTerms(all.engine_terms, terms, error) && terms.size() == 2, "both are read back: " + error);
    plugin::PluginEnvironmentInfo info;
    info.task_setting = "task";
    info.quantities = {{"pole.angle", "", "", "", 1, ""}};
    Check(rl::EngineTermRun::Describe(terms, info, error) && info.reward_terms.size() == 2 &&
              info.reward_terms[0].name == "upright" && info.reward_terms[1].name == "again",
          "a task of terms has no reward of its own to list beside them: " + error);

    document.groups[1] = {Term("travel", "forward")};
    Check(rl::SplitTaskDocument(document).engine_terms.empty(), "a task without them adds no setting");
    Check(rl::ReadEngineTerms("", terms, error) && terms.empty(), "no text is no terms");
    Check(!rl::ReadEngineTerms("[1", terms, error) && !error.empty(), "damaged text is refused");
}

void CheckProblems() {
    const auto problem = [](std::vector<TaskTerm> rewards) {
        rl::TaskDocument document;
        document.groups[1] = std::move(rewards);
        return rl::FindEngineTermProblem(document);
    };
    const TaskTerm good = Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}});
    Install({});
    auto found = problem({Term("travel", "forward"), good});
    Check(Has(found.message, "Reward 'upright'") && Has(found.message, "com.example.terms") && found.group == 1 &&
              found.term == 1 && found.key == "kind",
          "a bundle that is not here: " + found.message);
    auto unapproved = Kind(kUpright, "Upright");
    unapproved.approved = false;
    Install({unapproved});
    found = problem({good});
    Check(found.message == "Reward 'upright': the code of Python bundle com.example.terms is not approved yet.",
          "code that is not approved: " + found.message);
    unapproved.changed = true;
    Install({unapproved});
    found = problem({good});
    Check(found.message == "Reward 'upright': the code of Python bundle com.example.terms changed since it was approved.",
          "code that changed since: " + found.message);
    Install({Kind(kUpright, "Upright")});
    found = problem({Term(kUpright, "upright")});
    Check(Has(found.message, "pick the quantity") && found.key == "angle", "a quantity not picked: " + found.message);
    found = problem({Term(kUpright, "upright",
                          {{"angle", TaskValue::Text("pole.angle")}, {"target", TaskValue::Number(-1.0)}})});
    Check(Has(found.message, "target must be at least 0") && found.key == "target", "a setting out of range: " + found.message);
    rl::TaskDocument document;
    document.groups[0] = {good};
    found = rl::FindEngineTermProblem(document);
    Check(Has(found.message, "Rewards") && found.group == 0, "a reward among the observations: " + found.message);
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2)});
    const TaskTerm lean = Term(kLean, "lean", {{"angle", TaskValue::Text("pole.angle")}});
    document.groups[0] = {lean};
    found = rl::FindEngineTermProblem(document);
    Check(Has(found.message, "observes only Python terms") && found.group == 0,
          "a task must observe something of the plugin's own: " + found.message);
    document.groups[0] = {Term("joints", "joints"), lean};
    found = rl::FindEngineTermProblem(document);
    Check(found.message.empty(), "beside one of the plugin's it is fine: " + found.message);
    found = problem({Term("travel", "forward"), lean});
    Check(Has(found.message, "Observations") && found.group == 1, "an observation among the rewards: " + found.message);
    document.groups[0].clear();
    document.groups[1] = {Term("travel", "forward"), good};
    plugin::PluginEnvironmentInfo environment;
    environment.name = "Cart Pole";
    environment.quantities = {{"pole.angle", "", "", "", 2, ""}};
    found = rl::FindEngineTermProblem(document, &environment);
    Check(found.term == 1 && found.key == "angle" && Has(found.message, "needs 1 number per copy; 'pole.angle' has 2"),
          "with the environment known, a quantity of another size: " + found.message);
}

// What one run of Cart Pole gave
struct Rows {
    std::vector<float> observations, rewards, finals, terms;
    std::vector<uint8_t> terminated, truncated;
    std::vector<int32_t> ended_by;
};

constexpr int kCopies = 6;
constexpr int kSteps = 60;

bool MakeSteps(plugin::EnvironmentBatch& batch, int steps, bool want_terms, std::vector<Rows>& out, std::string& error,
               const std::function<bool(const Rows&)>& after = {}) {
    const auto obs = static_cast<size_t>(batch.ObservationSize());
    const size_t width = batch.Info().reward_terms.size();
    std::vector<float> first(kCopies * obs);
    if (!batch.Reset(7, first.data(), error)) return false;
    std::vector<float> actions(kCopies);
    for (int s = 0; s < steps; ++s) {
        for (int c = 0; c < kCopies; ++c) actions[static_cast<size_t>(c)] = static_cast<float>((s * (c + 1) / 3) % 2);
        Rows rows;
        rows.observations.resize(kCopies * obs);
        rows.finals.resize(kCopies * obs);
        rows.rewards.resize(kCopies);
        rows.terminated.resize(kCopies);
        rows.truncated.resize(kCopies);
        rows.terms.resize(kCopies * width);
        rows.ended_by.assign(kCopies, -2);
        plugin::PluginEnvironmentStepBuffers buffers{rows.observations.data(), rows.rewards.data(), rows.terminated.data(),
                                                     rows.truncated.data(), rows.finals.data()};
        buffers.reward_terms = want_terms && width > 0 ? rows.terms.data() : nullptr;
        buffers.ended_by = batch.Info().endings.empty() ? nullptr : rows.ended_by.data();
        if (!batch.Step(actions.data(), buffers, error)) return false;
        if (after && !after(rows)) return false;
        out.push_back(std::move(rows));
    }
    return true;
}

// 1 - |angle|, from the quantity; and from what the terms were shown beside it
bool Upright(const EngineTerm& term, const EngineTermStep& step, float* out, std::string&) {
    const float* angle = Quantity(step, term.settings.at("angle"));
    for (int c = 0; c < step.copies; ++c) out[c] = 1.0f - std::fabs(angle[c]);
    return true;
}

void CheckSteps() {
    Install({Kind(kUpright, "Upright"), Kind(kTravel, "Travel")});
    g_answer = Upright;
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    std::string error;

    // Without the terms, reading the same quantities: what the run must be
    std::vector<Rows> plain;
    std::vector<std::vector<float>> angles, speeds;  // per step, as a term must see them
    {
        auto batch = registry.Create(kCartPole, {}, kCopies, error);
        if (!batch || !batch->SelectQuantities({"pole.angle", "cart.speed"}, error)) return Check(false, "Cart Pole: " + error);
        std::vector<float> now(kCopies * 2), ended(kCopies * 2);
        const bool ok = MakeSteps(*batch, kSteps, false, plain, error, [&](const Rows& rows) {
            if (!batch->ReadQuantities(now.data(), ended.data(), error)) return false;
            std::vector<float> angle, speed;
            for (size_t c = 0; c < kCopies; ++c) {
                const bool over = rows.terminated[c] || rows.truncated[c];
                angle.push_back((over ? ended : now)[c * 2]);
                speed.push_back((over ? ended : now)[c * 2 + 1]);
            }
            angles.push_back(angle);
            speeds.push_back(speed);
            return true;
        });
        if (!ok) return Check(false, "Cart Pole without terms: " + error);
    }
    int ends = 0;
    for (const auto& rows : plain)
        for (const uint8_t t : rows.terminated) ends += t;
    Check(ends >= 3, "several episodes end in these steps (" + std::to_string(ends) + ")");

    const std::map<std::string, std::string> settings = {
        {rl::kEngineTermsSetting,
         Terms({Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}, {"weight", TaskValue::Number(2.0)}}),
                Term(kTravel, "slow", {{"angle", TaskValue::Text("cart.speed")}, {"weight", TaskValue::Number(-0.5)}})})}};
    plugin::PluginEnvironmentRegistry::Environment described;
    Check(registry.Describe(kCartPole, settings, described, error) && described.info.reward_terms.size() == 3 &&
              described.info.reward_terms[0].name == "Environment" && described.info.reward_terms[1].name == "upright" &&
              described.info.reward_terms[2].name == "slow" &&
              described.info.reward_terms[2].note == "Travel (Python) \xC3\x97 -0.5",
          "the description names the terms after the environment's own reward: " + error);
    auto batch = registry.Create(kCartPole, settings, kCopies, error);
    if (!batch) return Check(false, "Cart Pole with two terms: " + error);
    Check(batch->Stats().empty(), "no cost is said before a step");
    std::vector<Rows> with;
    if (!MakeSteps(*batch, kSteps, true, with, error)) return Check(false, "Cart Pole with two terms: " + error);
    bool same = true, rewards = true, columns = true, sums = true;
    for (size_t s = 0; s < with.size(); ++s) {
        same = same && with[s].observations == plain[s].observations && with[s].terminated == plain[s].terminated &&
               with[s].truncated == plain[s].truncated;
        for (size_t c = 0; c < kCopies; ++c) {
            const float upright = 2.0f * (1.0f - std::fabs(angles[s][c]));
            const float slow = -0.5f * (1.0f - std::fabs(speeds[s][c]));
            const float* row = with[s].terms.data() + c * 3;
            rewards = rewards && std::fabs(with[s].rewards[c] - (plain[s].rewards[c] + upright + slow)) < 1e-5f;
            columns = columns && row[0] == plain[s].rewards[c] && std::fabs(row[1] - upright) < 1e-6f &&
                      std::fabs(row[2] - slow) < 1e-6f;
        }
        sums = sums && plugin::EnvironmentStepProblem(kCopies, 3, 0, with[s].rewards.data(), with[s].terminated.data(),
                                                      with[s].terms.data(), nullptr)
                           .empty();
    }
    Check(same, "the terms change nothing of the environment's own steps");
    Check(rewards, "weight x answer is added to each copy's reward; a copy that ended is judged on the state it ended on");
    Check(columns, "each term has its own column, after the environment's");
    Check(sums, "a row adds up to the reward");
    const auto stats = batch->Stats();
    Check(stats.size() == 1 && stats[0].label == "Python terms" && Has(stats[0].value, "ms a step") &&
              Has(stats[0].note, "% of a step \xC2\xB7 2 terms"),
          "what the terms cost is among the batch's numbers");
    Check(!batch->SelectQuantities({"cart.position"}, error), "the terms have selected the quantities");

    // The caller may want neither the terms' columns nor the final observations
    auto quiet = registry.Create(kCartPole, settings, kCopies, error);
    std::vector<float> obs(kCopies * 4), reward(kCopies), actions(kCopies, 1.0f);
    std::vector<uint8_t> terminated(kCopies), truncated(kCopies);
    bool ok = quiet && quiet->Reset(7, obs.data(), error);
    const plugin::PluginEnvironmentStepBuffers few{obs.data(), reward.data(), terminated.data(), truncated.data()};
    for (int s = 0; ok && s < 30; ++s) ok = quiet->Step(actions.data(), few, error);
    Check(ok, "a caller that asks for neither columns nor final observations gets its steps: " + error);
}

// A task whose rewards are all the Engine's: its rows hold the terms and nothing before them
void CheckOnlyEngineRewards() {
    Install({Kind(kUpright, "Upright"), Kind(kTravel, "Travel")});
    g_answer = [](const EngineTerm& term, const EngineTermStep& step, float* out, std::string&) {
        for (int c = 0; c < step.copies; ++c) out[c] = (term.name == "upright" ? 1.0f : 10.0f) + static_cast<float>(c);
        return true;
    };
    plugin::PluginEnvironmentInfo info;
    info.observation = {{"State", 1}};
    info.actions.resize(1);
    info.task_setting = "task";
    info.quantities = {{"pole.angle", "", "", "", 1, ""}};
    const plugin::PluginEnvironmentInfo plugins = info;
    std::vector<EngineTerm> terms;
    std::string error;
    const std::string text = Terms({Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}}),
                                    Term(kTravel, "far", {{"angle", TaskValue::Text("pole.angle")}})});
    if (!rl::ReadEngineTerms(text, terms, error) || !rl::EngineTermRun::Describe(terms, info, error))
        return Check(false, "a task of terms only: " + error);
    constexpr int copies = 3;
    auto run = rl::EngineTermRun::Create(terms, info, plugins, copies, error);
    if (!run) return Check(false, "a task of terms only: " + error);
    const std::vector<float> actions(copies);
    std::vector<float> observations(copies), rewards(copies), columns(copies * 2 + copies, -7.0f);  // and some spare
    std::vector<uint8_t> terminated(copies), truncated(copies);
    plugin::PluginEnvironmentStepBuffers out{observations.data(), rewards.data(), terminated.data(), truncated.data()};
    out.reward_terms = columns.data();
    const bool ok = run->RunStep(
        actions.data(), out,
        [](const plugin::PluginEnvironmentStepBuffers& plugin_out, std::string&) {
            std::fill_n(plugin_out.rewards, copies, 0.0f);
            return plugin_out.reward_terms == nullptr;
        },
        [](float* values, float*, std::string&) {
            std::fill_n(values, copies, 0.0f);
            return true;
        },
        [](const uint8_t*, float*, std::string&) { return false; },  // no ending of the Engine's
        error);
    Check(ok && info.reward_terms.size() == 2 &&
              columns == std::vector<float>({1, 10, 2, 11, 3, 12, -7, -7, -7}) && rewards == std::vector<float>({11, 13, 15}),
          "a copy's row holds the task's terms only, and nothing is written after the rows: " + error);
}

// Two observations of the Engine's after Cart Pole's four numbers: the pole's angle with the
// action the copy took, and the two flags with the angle observed. The same copies without
// them say what every number must be, at the start of each episode and at its end.
void CheckObservations() {
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2), Seen(kWatch, "Watch", 3)});
    g_answer = [](const EngineTerm& term, const EngineTermStep& step, float* out, std::string& error) {
        if (term.kind.group == 1) return Upright(term, step, out, error);
        const float* angle = Quantity(step, "pole.angle");
        for (int c = 0; c < step.copies; ++c) {
            if (term.name == "lean") {
                *out++ = angle[c];
                *out++ = step.actions[c];
            } else {
                *out++ = step.terminated[c];
                *out++ = step.truncated[c];
                *out++ = step.observations[c * step.observation_size + 2];
            }
        }
        return true;
    };
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    std::string error;
    std::vector<Rows> plain;
    {
        auto batch = registry.Create(kCartPole, {}, kCopies, error);
        if (!batch || !MakeSteps(*batch, kSteps, false, plain, error)) return Check(false, "Cart Pole: " + error);
    }
    const TaskTerm lean = Term(kLean, "lean", {{"angle", TaskValue::Text("pole.angle")}});
    const TaskTerm watch = Term(kWatch, "watch", {{"angle", TaskValue::Text("pole.angle")}});
    const TaskTerm upright = Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}});
    const std::map<std::string, std::string> settings = {{rl::kEngineTermsSetting, Terms({upright}, {lean, watch})}};
    plugin::PluginEnvironmentRegistry::Environment described;
    Check(registry.Describe(kCartPole, settings, described, error) && described.info.ObservationSize() == 9 &&
              described.info.reward_terms.size() == 2,
          "the environment observes the terms' numbers too: " + error);
    plugin::PluginEnvironmentRegistry::Environment seen_only;
    Check(registry.Describe(kCartPole, {{rl::kEngineTermsSetting, Terms({}, {lean})}}, seen_only, error) &&
              seen_only.info.ObservationSize() == 6 && seen_only.info.reward_terms.empty(),
          "an observation adds no reward to list: " + error);

    auto batch = registry.Create(kCartPole, settings, kCopies, error);
    if (!batch) return Check(false, "Cart Pole with two observations: " + error);
    Check(batch->ObservationSize() == 9, "a batch's copies observe nine numbers");
    const auto row_is = [](const float* row, const float* plain_row, float action, float terminated, float truncated) {
        return std::equal(plain_row, plain_row + 4, row) && row[4] == plain_row[2] && row[5] == action &&
               row[6] == terminated && row[7] == truncated && row[8] == plain_row[2];
    };
    std::vector<float> first(kCopies * 9), plain_first(kCopies * 4);
    auto bare = registry.Create(kCartPole, {}, kCopies, error);
    bool starts = bare && bare->Reset(7, plain_first.data(), error) && batch->Reset(7, first.data(), error);
    for (size_t c = 0; starts && c < kCopies; ++c)
        starts = row_is(first.data() + c * 9, plain_first.data() + c * 4, 0.0f, 0.0f, 0.0f);
    Check(starts, "the first observation is of a copy that took no action yet: " + error);

    std::vector<Rows> with;
    if (!MakeSteps(*batch, kSteps, true, with, error)) return Check(false, "Cart Pole with two observations: " + error);
    bool going = true, ended = true, next = true;
    int ends = 0;
    for (size_t s = 0; s < with.size(); ++s) {
        for (size_t c = 0; c < kCopies; ++c) {
            const float action = static_cast<float>((static_cast<int>(s) * (static_cast<int>(c) + 1) / 3) % 2);
            const bool terminated = plain[s].terminated[c] != 0, truncated = plain[s].truncated[c] != 0;
            const float* row = with[s].observations.data() + c * 9;
            const float* plain_row = plain[s].observations.data() + c * 4;
            if (!terminated && !truncated) {
                going = going && row_is(row, plain_row, action, 0.0f, 0.0f);
                continue;
            }
            ++ends;
            ended = ended && row_is(with[s].finals.data() + c * 9, plain[s].finals.data() + c * 4, action,
                                    terminated ? 1.0f : 0.0f, truncated ? 1.0f : 0.0f);
            next = next && row_is(row, plain_row, 0.0f, 0.0f, 0.0f);
        }
    }
    Check(going, "a step's observation is the plugin's, then each term's numbers, of the same state");
    Check(ended && ends >= 3, "a copy that ended keeps the observation it ended on (" + std::to_string(ends) + " ends)");
    Check(next, "and starts its next episode with a first observation");

    // A caller that wants no final observations
    auto quiet = registry.Create(kCartPole, settings, kCopies, error);
    std::vector<float> reward(kCopies), actions(kCopies, 1.0f);
    std::vector<uint8_t> terminated(kCopies), truncated(kCopies);
    bool ok = quiet && quiet->Reset(7, first.data(), error);
    const plugin::PluginEnvironmentStepBuffers few{first.data(), reward.data(), terminated.data(), truncated.data()};
    for (int s = 0; ok && s < 30; ++s) ok = quiet->Step(actions.data(), few, error);
    Check(ok, "a caller that asks for no final observations gets its steps: " + error);
}

// Three copies in one step: one goes on, one is cut by the step limit, one ends. The rows have
// spare numbers after them, and what the Engine must not touch holds -7.
void CheckEndsAndBounds() {
    Install({Seen(kLean, "Lean", 2)});
    g_answer = [](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
        for (int c = 0; c < step.copies; ++c) {
            *out++ = step.observations[c] * 10.0f + step.actions[c];
            *out++ = step.terminated[c] + 2.0f * step.truncated[c];
        }
        return true;
    };
    plugin::PluginEnvironmentInfo info;
    info.observation = {{"State", 1}};
    info.actions.resize(1);
    info.quantities = {{"pole.angle", "", "", "", 1, ""}};
    const plugin::PluginEnvironmentInfo plugins = info;
    std::vector<EngineTerm> terms;
    std::string error;
    const std::string text = Terms({}, {Term(kLean, "lean", {{"angle", TaskValue::Text("pole.angle")}})});
    constexpr int copies = 3;
    std::unique_ptr<rl::EngineTermRun> run;
    if (rl::ReadEngineTerms(text, terms, error) && rl::EngineTermRun::Describe(terms, info, error))
        run = rl::EngineTermRun::Create(terms, info, plugins, copies, error);
    if (!run) return Check(false, "one observation of two numbers: " + error);
    const auto read = [](float* values, float* final_values, std::string&) {
        std::fill_n(values, copies, 0.0f);
        if (final_values) std::fill_n(final_values, copies, 0.0f);
        return true;
    };
    std::vector<float> observations(copies * 3 + 2, -7.0f), finals(copies * 3 + 2, -7.0f), rewards(copies);
    bool ok = run->RunReset(
        observations.data(),
        [](float* rows, std::string&) {
            for (int c = 0; c < copies; ++c) rows[c] = static_cast<float>(c + 1);
            return true;
        },
        read, error);
    Check(ok && observations == std::vector<float>({1, 10, 0, 2, 20, 0, 3, 30, 0, -7, -7}),
          "a reset writes the copies' rows and nothing after them: " + error);
    const std::vector<float> actions = {0.5f, 0.5f, 0.5f};
    std::vector<uint8_t> terminated(copies), truncated(copies);
    const plugin::PluginEnvironmentStepBuffers out{observations.data(), rewards.data(), terminated.data(),
                                                   truncated.data(), finals.data()};
    ok = run->RunStep(
        actions.data(), out,
        [](const plugin::PluginEnvironmentStepBuffers& plugin_out, std::string&) {
            for (int c = 0; c < copies; ++c) plugin_out.observations[c] = static_cast<float>(c + 4);
            plugin_out.final_observations[1] = 8.0f;
            plugin_out.final_observations[2] = 9.0f;
            plugin_out.truncated[1] = 1;
            plugin_out.terminated[2] = 1;
            std::fill_n(plugin_out.rewards, copies, 1.0f);
            return true;
        },
        read,
        [](const uint8_t*, float*, std::string&) { return false; },  // no ending of the Engine's
        error);
    Check(ok && observations == std::vector<float>({4, 40.5f, 0, 5, 50, 0, 6, 60, 0, -7, -7}),
          "a copy that was cut or ended starts again, with no action and no flag: " + error);
    Check(finals == std::vector<float>({-7, -7, -7, 8, 80.5f, 2, 9, 90.5f, 1, -7, -7}),
          "both keep the state they ended on; the row of a copy that goes on is left alone");
    Check(rewards == std::vector<float>({1, 1, 1}), "an observation changes no reward");
}

// A term's numbers go after what the policy sees of the plugin's, before what only a value network
// may see; the term itself is shown the plugin's row as the plugin wrote it
void CheckValueOnlyStaysLast() {
    Install({Seen(kLean, "Lean", 1)});
    bool whole = true;
    g_answer = [&](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
        whole = whole && step.observation_size == 3;
        for (int c = 0; c < step.copies; ++c) *out++ = step.observations[c * 3] + step.observations[c * 3 + 2];
        return true;
    };
    plugin::PluginEnvironmentInfo info;
    info.observation = {{"State", 2}, {"Push", 1, "N", false}};
    info.actions.resize(1);
    info.quantities = {{"pole.angle", "", "", "", 1, ""}};
    const plugin::PluginEnvironmentInfo plugins = info;
    std::vector<EngineTerm> terms;
    std::string error;
    constexpr int copies = 2;
    std::unique_ptr<rl::EngineTermRun> run;
    if (rl::ReadEngineTerms(Terms({}, {Term(kLean, "lean", {{"angle", TaskValue::Text("pole.angle")}})}), terms, error) &&
        rl::EngineTermRun::Describe(terms, info, error))
        run = rl::EngineTermRun::Create(terms, info, plugins, copies, error);
    if (!run) return Check(false, "a term beside a value-only group: " + error);
    Check(info.observation.size() == 3 && info.observation[0].name == "State" && info.observation[1].name == "lean" &&
              info.observation[1].policy_sees && info.observation[2].name == "Push" && info.PolicyObservationSize() == 3,
          "the term is described between the two");
    const auto read = [](float* values, float* final_values, std::string&) {
        std::fill_n(values, copies, 0.0f);
        if (final_values) std::fill_n(final_values, copies, 0.0f);
        return true;
    };
    std::vector<float> rows(copies * 4), finals(copies * 4, -7.0f), rewards(copies);
    std::vector<uint8_t> terminated(copies), truncated(copies);
    bool ok = run->RunReset(
        rows.data(),
        [](float* out, std::string&) { return std::copy_n(std::array<float, 6>{1, 2, 30, 4, 5, 60}.data(), 6, out), true; },
        read, error);
    Check(ok && rows == std::vector<float>({1, 2, 31, 30, 4, 5, 64, 60}), "so are its numbers at a reset: " + error);
    const std::vector<float> actions(copies);
    ok = run->RunStep(
        actions.data(), {rows.data(), rewards.data(), terminated.data(), truncated.data(), finals.data()},
        [](const plugin::PluginEnvironmentStepBuffers& out, std::string&) {
            std::copy_n(std::array<float, 6>{7, 8, 90, 1, 2, 30}.data(), 6, out.observations);
            std::copy_n(std::array<float, 3>{4, 5, 60}.data(), 3, out.final_observations + 3);
            out.terminated[1] = 1;
            return true;
        },
        read, [](const uint8_t*, float*, std::string&) { return false; }, error);
    Check(ok && rows == std::vector<float>({7, 8, 97, 90, 1, 2, 31, 30}) &&
              finals == std::vector<float>({-7, -7, -7, -7, 4, 5, 64, 60}),
          "and after a step, in the observation a copy ended on too: " + error);
    Check(whole, "a term sees every number of the plugin's");
}

// What a term is shown of one step
void CheckShown() {
    Install({Kind(kWatch, "Watch")});
    int asked = 0, over = 0;
    bool rows_agree = true, flags_agree = true, sizes = true;
    g_answer = [&](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
        ++asked;
        int size = 0;
        const float* angle = Quantity(step, "pole.angle", &size);
        sizes = sizes && size == 1 && step.copies == kCopies && step.action_size == 1 && step.observation_size == 4 &&
                step.seconds > 0.0 && step.quantities.size() == 1;
        for (int c = 0; c < step.copies; ++c) {
            // Cart Pole observes its pole's angle third: both are of the same state, ended copies too
            rows_agree = rows_agree && step.observations[c * 4 + 2] == angle[c];
            if (step.terminated[c] == 1.0f) {
                ++over;
                flags_agree = flags_agree && (std::fabs(angle[c]) > 0.2f || std::fabs(step.observations[c * 4]) > 2.4f);
            }
            out[c] = 0.0f;
        }
        return true;
    };
    std::string error;
    auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(
        kCartPole,
        {{rl::kEngineTermsSetting,
          Terms({Term(kWatch, "one", {{"angle", TaskValue::Text("pole.angle")}}),
                 Term(kWatch, "two", {{"angle", TaskValue::Text("pole.angle")}})})}},
        kCopies, error);
    std::vector<Rows> rows;
    Check(batch && MakeSteps(*batch, kSteps, false, rows, error), "two terms read one quantity: " + error);
    Check(asked == 2 * (kSteps + 1), "each term is asked once a step, and twice in the first");
    Check(sizes, "the sizes and the step's length are the environment's");
    Check(rows_agree && flags_agree && over >= 3, "a copy that ended shows the state it ended on");
}

// Endings: the pole past 0.1 rad, sooner than Cart Pole's own 0.21. `settings` beside the terms.
void CheckEndings() {
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2), Ends(kFell, "Fell")});
    int flagged = 0, sees_flag = 0;
    g_answer = [&](const EngineTerm& term, const EngineTermStep& step, float* out, std::string&) {
        const float* angle = Quantity(step, term.settings.at("angle"));
        for (int c = 0; c < step.copies; ++c) {
            if (term.kind.entry == "Lean") {
                *out++ = angle[c];
                *out++ = step.terminated[c];
            } else if (term.kind.entry == "Fell") {
                *out++ = std::fabs(angle[c]) > std::strtof(term.settings.at("target").c_str(), nullptr) ? 1.0f : 0.0f;
            } else {
                *out++ = step.terminated[c];
                if (std::fabs(angle[c]) > 0.1f) ++flagged, sees_flag += step.terminated[c] == 1.0f;
            }
        }
        return true;
    };
    const rl::TaskValues angle = {{"angle", TaskValue::Text("pole.angle")}};
    const auto fell = [&angle](const std::string& name, double limit) {
        rl::TaskValues params = angle;
        params.emplace_back("target", TaskValue::Number(limit));
        return Term(kFell, name, params);
    };
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    std::string error;
    std::vector<Rows> plain;
    auto batch = registry.Create(kCartPole, {}, kCopies, error);
    if (!batch || !MakeSteps(*batch, kSteps, false, plain, error)) return Check(false, "Cart Pole: " + error);
    const auto own_fall = [](const float* row) { return std::fabs(row[0]) > 2.4f || std::fabs(row[2]) > 0.2094f; };

    // Alone, with two endings of which the second is never the first to be true, and with the other groups
    for (const bool others : {false, true}) {
        const std::string what = others ? "with a reward and an observation: " : "alone: ";
        const std::map<std::string, std::string> settings = {
            {rl::kEngineTermsSetting,
             Terms(others ? std::vector<TaskTerm>{Term(kUpright, "upright", angle)} : std::vector<TaskTerm>{},
                   others ? std::vector<TaskTerm>{Term(kLean, "lean", angle)} : std::vector<TaskTerm>{},
                   {fell("leaning", 0.1), fell("far", 0.15)})}};
        batch = registry.Create(kCartPole, settings, kCopies, error);
        if (!batch) return Check(false, what + error);
        Check(batch->Info().endings == std::vector<std::string>({"Environment", "leaning", "far"}),
              what + "the endings are named after the environment's own");
        std::vector<Rows> rows;
        if (!MakeSteps(*batch, kSteps, true, rows, error)) return Check(false, what + error);
        const size_t wide = others ? 6 : 4;
        int by_term = 0;
        bool right = true, starts = true, seen = true, same_until_first = true;
        std::vector<bool> ended(kCopies, false);
        for (size_t s = 0; s < rows.size(); ++s) {
            for (size_t c = 0; c < kCopies; ++c) {
                const float* now = rows[s].observations.data() + c * wide;
                const float* last = rows[s].finals.data() + c * wide;
                const bool over = rows[s].terminated[c] != 0;
                const float* state = over ? last : now;  // the state the step led to
                const bool term = std::fabs(state[2]) > 0.1f;
                right = right && over == (term || own_fall(state)) && rows[s].truncated[c] == 0 &&
                        rows[s].ended_by[c] == (own_fall(state) ? 0 : term ? 1 : -1);
                by_term += rows[s].ended_by[c] == 1;
                for (size_t k = 0; k < 4 && over; ++k) starts = starts && std::fabs(now[k]) <= 0.05f;
                if (others) {
                    seen = seen && now[4] == now[2] && now[5] == 0.0f;
                    if (over) seen = seen && last[4] == last[2] && last[5] == 1.0f;
                }
                if (!ended[c])
                    for (size_t k = 0; k < 4; ++k)
                        same_until_first = same_until_first && state[k] == (plain[s].terminated[c] ? plain[s].finals : plain[s].observations)[c * 4 + k];
                ended[c] = ended[c] || over;
            }
        }
        Check(by_term >= 3, what + "episodes end by the term (" + std::to_string(by_term) + ")");
        Check(right, what + "a copy ends when its own ending or a term says so, and the step says which");
        Check(starts, what + "it starts its next episode in the same step");
        Check(same_until_first, what + "until then it is the run without the endings");
        if (others) Check(seen, what + "the ended-on and the next first observation are asked of the right states");
    }
    Check(flagged > 0 && sees_flag == flagged, "a reward sees the copies a term ended as terminated");

    // Cut at the step limit in the step a term ends it: it terminated, and it restarted once
    const std::map<std::string, std::string> limited = {{"max_episode_steps", "4"}};
    plain.clear();
    batch = registry.Create(kCartPole, limited, kCopies, error);
    if (!batch || !MakeSteps(*batch, 12, false, plain, error)) return Check(false, "four steps: " + error);
    auto both = limited;
    rl::TaskValues steps = {{"angle", TaskValue::Text("episode.steps")}, {"target", TaskValue::Number(3.5)}};
    both[rl::kEngineTermsSetting] = Terms({}, {}, {Term(kFell, "late", steps)});
    batch = registry.Create(kCartPole, both, kCopies, error);
    std::vector<Rows> rows;
    if (!batch || !MakeSteps(*batch, 12, false, rows, error)) return Check(false, "four steps and a term: " + error);
    bool once = true;
    for (size_t s = 0; s < rows.size(); ++s) {
        once = once && rows[s].observations == plain[s].observations;
        for (size_t c = 0; c < kCopies; ++c)
            once = once && rows[s].terminated[c] == plain[s].truncated[c] && rows[s].truncated[c] == 0 &&
                   rows[s].ended_by[c] == (plain[s].truncated[c] ? 1 : -1);
    }
    Check(once, "a copy cut at the limit in the step a term ends it terminated, and started once");

    // The task document, and a policy's record
    rl::TaskDocument document;
    document.groups[0] = {Term("joints", "joints")};
    document.groups[2] = {Term("tipped", "tipped"), fell("leaning", 0.1)};
    const auto split = rl::SplitTaskDocument(document);
    Check(split.plugin.groups[2].size() == 1 && Has(rl::WriteTaskDocument(split.plugin), "\"engine_terms\":{\"ends\":1}"),
          "the plugin is told of an ending it does not see: " + rl::WriteTaskDocument(split.plugin));
    plugin::PluginEnvironmentInfo environment;
    environment.name = "Robot";
    environment.quantities = {{"pole.angle", "", "", "", 1, ""}};
    auto found = rl::FindEngineTermProblem(document, &environment);
    Check(found.group == 2 && found.term == 1 && found.key == "kind" &&
              found.message == "Ending 'leaning': Robot takes no ending in Python: its plugin cannot start one copy again by itself.",
          "an environment that restarts no copy: " + found.message);
    environment.restarts_copies = true;
    environment.task_setting = "task";
    found = rl::FindEngineTermProblem(document, &environment);
    Check(found.message.empty(), "one that does: " + found.message);
    std::vector<EngineTerm> terms;
    Check(rl::ReadEngineTerms(split.engine_terms, terms, error) && rl::EngineTermRun::Describe(terms, environment, error) &&
              environment.endings == std::vector<std::string>({"leaning"}),
          "a task of terms has no ending of its own to list: " + error);
    const std::string mixed = rl::MixEngineTerms(Terms({}, {}, {fell("leaning", 0.1)}), Terms({}, {}, {fell("other", 0.1)}));
    Check(Has(mixed, "leaning") && !Has(mixed, "other"), "a ghost ends where the played policy does: " + mixed);
}

std::string StepError(const Answer& answer, const std::string& terms) {
    g_answer = answer;
    std::string error;
    auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(kCartPole, {{rl::kEngineTermsSetting, terms}},
                                                                      kCopies, error);
    std::vector<Rows> rows;
    if (batch) MakeSteps(*batch, 3, true, rows, error);
    return error;
}

void CheckRewardRange() {
    Install({Kind(kUpright, "Upright")});
    const rl::TaskValues angle = {{"angle", TaskValue::Text("pole.angle")}};
    const auto terms = Terms({Term(kUpright, "one", angle), Term(kUpright, "two", angle),
                              Term(kUpright, "three", angle)});
    for (bool columns : {false, true}) {
        for (float sign : {-1.0f, 1.0f}) {
            for (bool cancel : {false, true}) {
                g_answer = [=](const EngineTerm& term, const EngineTermStep& step, float* out, std::string&) {
                    std::fill_n(out, step.copies, 0.0f);
                    out[2] = sign * 2e38f;
                    if (term.name == "three") out[2] = cancel ? -out[2] : 0.0f;
                    return true;
                };
                std::string error;
                auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(
                    kCartPole, {{rl::kEngineTermsSetting, terms}}, kCopies, error);
                std::vector<Rows> rows;
                const bool ok = batch && MakeSteps(*batch, 1, columns, rows, error);
                if (cancel)
                    Check(ok && rows.front().rewards[2] == sign * 2e38f,
                          "a representable final reward survives a large partial sum: " + error);
                else
                    Check(!ok && Has(error, "Total reward for copy 2") && Has(error, "Float32"),
                          "overflow of a sum of finite terms stops training: " + error);
            }
        }
    }
}

void CheckRefusals() {
    Install({Kind(kUpright, "Upright")});
    const std::string good = Terms({Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}})});
    int calls = 0;
    std::string error = StepError(
        [&calls](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
            for (int c = 0; c < step.copies; ++c) out[c] = static_cast<float>(calls);
            ++calls;
            return true;
        },
        good);
    Check(error == "Reward 'upright' failed: it gave two answers for the same step: a term must not use random numbers or remember "
                   "earlier steps.",
          "two answers stop the run: " + error);
    error = StepError(
        [](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
            for (int c = 0; c < step.copies; ++c) out[c] = c == 4 ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
            return true;
        },
        good);
    Check(error == "Reward 'upright' failed: it gave nan for copy 4 (Upright.value in terms.cyxnode/node.py).",
          "a number that is not finite names the term, its code and the copy: " + error);
    error = StepError(
        [](const EngineTerm&, const EngineTermStep&, float*, std::string& why) {
            why = "Reward 'upright' failed: ZeroDivisionError";
            return false;
        },
        good);
    Check(Has(error, "ZeroDivisionError"), "an error in the code stops the run: " + error);
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2)});
    const std::string seen = Terms({}, {Term(kLean, "lean", {{"angle", TaskValue::Text("pole.angle")}})});
    error = StepError(
        [](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
            for (int i = 0; i < 2 * step.copies; ++i) out[i] = i == 7 ? std::numeric_limits<float>::infinity() : 1.0f;
            return true;
        },
        seen);
    Check(error == "Observation 'lean' failed: it gave inf for copy 3 (Lean.observe in terms.cyxnode/node.py).",
          "an observation that is not finite, by its copy: " + error);
    Install({Ends(kFell, "Fell")});
    error = StepError(
        [](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
            for (int c = 0; c < step.copies; ++c) out[c] = c == 2 ? 0.5f : 0.0f;
            return true;
        },
        Terms({}, {}, {Term(kFell, "fell", {{"angle", TaskValue::Text("pole.angle")}})}));
    Check(error == "Ending 'fell' failed: it gave 0.5 for copy 2 (Fell.ended in terms.cyxnode/node.py). An ending gives 1 for a "
                   "copy it ends and 0 for one that goes on, as a comparison does.",
          "an ending that is neither 0 nor 1: " + error);
    const auto ended = rl::FindFailedTerm("PPO training failed: " + error);
    Check(ended.group == 2 && ended.name == "fell", "the dashboard finds it in the message");
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2)});
    int asks = 0;
    error = StepError(
        [&asks](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
            ++asks;  // the same at the reset, as noise times an action that is still zero
            for (int c = 0; c < step.copies; ++c) {
                *out++ = asks <= 2 ? 0.0f : static_cast<float>(asks);
                *out++ = 1.0f;
            }
            return true;
        },
        seen);
    Check(Has(error, "Observation 'lean' failed: it gave two answers for the same step") && asks == 4,
          "two answers to a step stop the run, also when a reset's were the same: " + error);
    // The first reset takes two answers, a second reset one. Vary only the
    // second answer to the first step, which still needs its own check.
    asks = 0;
    g_answer = [&asks](const EngineTerm&, const EngineTermStep& step, float* out, std::string&) {
        ++asks;
        std::fill_n(out, step.copies * 2, asks <= 4 ? 0.0f : 1.0f);
        return true;
    };
    error.clear();
    auto repeated = plugin::PluginEnvironmentRegistry::Instance().Create(
        kCartPole, {{rl::kEngineTermsSetting, seen}}, kCopies, error);
    std::vector<Rows> rows;
    const bool reset = repeated && MakeSteps(*repeated, 0, false, rows, error);
    Check(reset && !MakeSteps(*repeated, 1, false, rows, error) && asks == 5 &&
              Has(error, "Observation 'lean' failed: it gave two answers for the same step"),
          "a second reset preserves the first step comparison: " + error);
    error = "Observation 'lean' failed: it gave inf for copy 3 (Lean.observe in terms.cyxnode/node.py).";
    const auto failed = rl::FindFailedTerm("SAC training failed: " + error);
    Check(failed.group == 0 && failed.name == "lean", "the dashboard finds the term in the message");
    Check(rl::FindFailedTerm("PPO training failed: out of memory").name.empty(), "and none in another message");
    error = StepError(Upright, Terms({Term(kUpright, "upright", {{"angle", TaskValue::Text("torso.position")}})}));
    Check(Has(error, "does not measure 'torso.position'"), "a quantity the environment does not have: " + error);
    auto wide = Kind(kUpright, "Upright");
    wide.parameters[0].size = 3;
    Install({wide});
    error = StepError(Upright, good);
    Check(Has(error, "'angle' needs 3 numbers per copy; 'pole.angle' has 1"), "a quantity of another size: " + error);
    Install({});
    error = StepError(Upright, good);
    Check(error == "Reward 'upright': the Python bundle com.example.terms is not on this PC.", "a term that is not here: " + error);
    Install({Kind(kTravel, "Travel")});
    error = StepError(Upright, good);
    Check(error == "Reward 'upright': the Python bundle com.example.terms has no term 'Upright'.",
          "a bundle that no longer has the term: " + error);
    const int made = g_made;
    auto unapproved = Kind(kUpright, "Upright");
    unapproved.approved = false;
    Install({unapproved});
    error = StepError(Upright, good);
    Check(Has(error, "is not approved yet") && g_made == made, "unapproved code is never made ready: " + error);
}

void CheckStamp() {
    Install({Kind(kUpright, "Upright")});
    const std::string text = Terms({Term(kUpright, "upright", {{"angle", TaskValue::Text("pole.angle")}})});
    const std::string stamped = rl::StampEngineTerms(text);
    Check(Has(stamped, "sha256:one") && Has(stamped, "1.0.0"), "a run keeps each term's version and hash: " + stamped);
    std::vector<EngineTerm> terms;
    std::string error;
    Check(rl::ReadEngineTerms(stamped, terms, error) && terms.size() == 1, "the stamped text is the same terms");
    Check(rl::EngineTermsCodeChange(stamped).empty() && rl::EngineTermsCodeChange(text).empty(), "the same code says nothing");
    Install({Kind(kUpright, "Upright", "sha256:two")});
    const std::string changed = rl::EngineTermsCodeChange(stamped);
    Check(changed == "The Python code of 'upright' has changed since this policy was trained.", "other code is said: " + changed);
    Check(rl::StampEngineTerms("").empty(), "no terms, no stamp");

    // A ghost beside the played policy: the played's rewards, the ghost's observations
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2)});
    const rl::TaskValues angle = {{"angle", TaskValue::Text("pole.angle")}};
    const std::string played = rl::StampEngineTerms(Terms({Term(kUpright, "upright", angle)}, {Term(kLean, "lean", angle)}));
    const std::string ghost = Terms({Term(kUpright, "other", angle)});
    std::string mixed = rl::MixEngineTerms(played, ghost);
    Check(Has(mixed, "upright") && !Has(mixed, "lean") && !Has(mixed, "other") && Has(mixed, "sha256:one"),
          "a ghost that sees no Python term gets none of the played's: " + mixed);
    mixed = rl::MixEngineTerms("", played);
    Check(Has(mixed, "lean") && !Has(mixed, "upright"), "and one that sees its own keeps it: " + mixed);
    Check(rl::MixEngineTerms("", "").empty() && rl::MixEngineTerms("", ghost).empty(), "nothing of either is nothing");
}

// The registry gives a page of rules the plugin's part and the Python terms apart
void CheckRulesApart() {
    Install({Kind(kUpright, "Upright"), Seen(kLean, "Lean", 2)});
    const rl::TaskValues angle = {{"angle", TaskValue::Text("pole.angle")}};
    auto& registry = plugin::PluginEnvironmentRegistry::Instance();
    plugin::PluginEnvironmentRegistry::Rules rules;
    std::string error;
    const std::map<std::string, std::string> settings = {
        {rl::kEngineTermsSetting, Terms({Term(kUpright, "upright", angle)}, {Term(kLean, "lean", angle)})}};
    Check(registry.DescribeRules(kCartPole, settings, rules, error) && rules.described && rules.info.ObservationSize() == 4 &&
              rules.info.reward_terms.empty() && rules.engine_terms.size() == 2,
          "the plugin's sizes and rules without the Python terms, which are listed beside: " + error + rules.problem);
    Install({});
    Check(!registry.DescribeRules(kCartPole, settings, rules, error) && Has(error, "com.example.terms"),
          "a term whose bundle is not here is said, as when the run is made: " + error);
}

}  // namespace

int main() {
    CheckSplit();
    CheckProblems();
    CheckSteps();
    CheckOnlyEngineRewards();
    CheckObservations();
    CheckEndsAndBounds();
    CheckValueOnlyStaysLast();
    CheckEndings();
    CheckShown();
    CheckRewardRange();
    CheckRefusals();
    CheckStamp();
    CheckRulesApart();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_rl_engine_terms: all checks passed\n");
    return 0;
}
