// A task's Python terms in a run (TOFIX258): the fixture bundle
// example-terms.cyxnode is listed by the Python node provider and its code
// runs only once approved. On the built-in Cart Pole its rewards are, step by
// step, the same rewards written in C++ here; PPO trains on one and the
// trained policy keeps which code it ran; a term that gives the wrong shape,
// a number that is not finite, two answers for one step or a Python error
// stops the run with the term's name.
//
// Starts its own interpreter, as the Engine's scripting engine does, and
// releases the lock: the run's thread takes it once per step.

#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/rl/engine_terms.h"
#include "../src/core/rl/policy_playback.h"
#include "../src/core/rl/rl_training_run.h"
#include "../src/core/rl/trained_policy.h"
#include "../src/core/rl_graph_presentation.h"
#include "../src/extension/python/python_node_factory.h"
#include "../src/extension/python/python_node_provider.h"
#include "../src/extension/python/python_task_terms.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "rl_graph_test_support.h"
#include "route_qualification_test_fixture.h"
#include "python_test_import_util.h"

#include <pybind11/embed.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace py = pybind11;

namespace {

using namespace cyxwiz;
using rl::TaskTerm;
using rl::TaskValue;

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

constexpr const char* kCartPole = "cyxwiz.builtin:CartPole-v1";
constexpr const char* kBundle = "com.example.terms";
constexpr int kCopies = 8;

TaskTerm Term(const std::string& entry, const std::string& name, rl::TaskValues params = {}) {
    TaskTerm term;
    term.kind = std::string(rl::kPythonTermPrefix) + kBundle + "/" + entry;
    term.name = name;
    term.params = std::move(params);
    return term;
}

std::map<std::string, std::string> Settings(const std::vector<TaskTerm>& rewards, const std::vector<TaskTerm>& observations = {},
                                            const std::vector<TaskTerm>& ends = {}) {
    rl::TaskDocument document;
    document.groups[0] = observations;
    document.groups[1] = rewards;
    document.groups[2] = ends;
    return {{rl::kEngineTermsSetting, rl::SplitTaskDocument(document).engine_terms}};
}

// The same terms in C++
class CppTerms final : public rl::IEngineTerms {
public:
    explicit CppTerms(std::vector<rl::EngineTerm> terms) : terms_(std::move(terms)) {}
    bool Answer(const rl::EngineTermStep& step, int group, float* rewards, std::string&) override {
        for (const auto& term : terms_) {
            if (term.kind.group != group) continue;
            for (int c = 0; c < step.copies; ++c) {
                if (term.kind.entry == "Lean") {
                    *rewards++ = step.quantities.at(0).values[c] * 57.29578f;
                    *rewards++ = step.actions[c];
                } else if (term.kind.entry == "Leaning") {
                    *rewards++ = std::fabs(step.quantities.at(0).values[c]) >
                                         std::strtof(term.settings.at("limit").c_str(), nullptr) ? 1.0f : 0.0f;
                } else if (term.kind.entry == "Upright") {
                    const float scale = std::strtof(term.settings.at("scale").c_str(), nullptr);
                    *rewards++ = 1.0f - std::fabs(step.quantities.at(0).values[c]) * scale;
                } else {
                    const float speed = step.observations[c * step.observation_size + 1];
                    *rewards++ = step.actions[c] * 0.25f - speed * speed * static_cast<float>(step.seconds) -
                                 step.terminated[c] * 5.0f;
                }
            }
        }
        return true;
    }

private:
    std::vector<rl::EngineTerm> terms_;
};

// `steps` steps of Cart Pole with these terms: every reward, every column, then both observations.
// Empty with the error.
std::vector<float> Run(const std::map<std::string, std::string>& settings, int steps, std::string& error,
                       std::string* cost = nullptr) {
    std::vector<float> all;
    auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(kCartPole, settings, kCopies, error);
    if (!batch) return all;
    const size_t columns = batch->Info().reward_terms.size();
    const size_t seen = static_cast<size_t>(kCopies) * static_cast<size_t>(batch->ObservationSize());
    std::vector<float> obs(seen), finals(seen), rewards(kCopies), terms(kCopies * columns), actions(kCopies);
    std::vector<uint8_t> terminated(kCopies), truncated(kCopies);
    plugin::PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(), finals.data()};
    out.reward_terms = terms.data();
    if (!batch->Reset(3, obs.data(), error)) return all;
    const std::vector<float> first = obs;
    int ends = 0;
    for (int s = 0; s < steps; ++s) {
        for (int c = 0; c < kCopies; ++c) actions[static_cast<size_t>(c)] = static_cast<float>((s * (c + 1) / 3) % 2);
        if (!batch->Step(actions.data(), out, error)) return {};
        for (const uint8_t t : terminated) ends += t;
        all.insert(all.end(), rewards.begin(), rewards.end());
        all.insert(all.end(), terms.begin(), terms.end());
        all.insert(all.end(), obs.begin(), obs.end());
        all.insert(all.end(), finals.begin(), finals.end());
    }
    all.insert(all.end(), first.begin(), first.end());
    Check(steps < 50 || ends >= 3, "several episodes end in these steps (" + std::to_string(ends) + ")");
    if (cost)
        for (const auto& stat : batch->Stats()) *cost += stat.label + ": " + stat.value + ", " + stat.note;
    return all;
}

// A task with terms written in Python does not save its copies: what the terms' code remembers between two
// steps is not the environment's to save. Cart Pole by itself does
void CheckCopiesNotSaved(const std::map<std::string, std::string>& settings) {
    auto& environments = plugin::PluginEnvironmentRegistry::Instance();
    std::string error;
    const auto plain = environments.Create(kCartPole, {}, kCopies, error);
    Check(plain && plain->CanSaveState(), "Cart Pole by itself saves its copies: " + error);
    const auto with_terms = environments.Create(kCartPole, settings, kCopies, error);
    if (!with_terms) {
        Check(false, "Cart Pole with Python terms is made: " + error);
        return;
    }
    const size_t columns = with_terms->Info().reward_terms.size();
    const size_t seen = static_cast<size_t>(kCopies) * static_cast<size_t>(with_terms->ObservationSize());
    std::vector<float> obs(seen), finals(seen), rewards(kCopies), terms(kCopies * columns), actions(kCopies);
    std::vector<uint8_t> terminated(kCopies), truncated(kCopies);
    plugin::PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(), finals.data()};
    out.reward_terms = terms.data();
    std::vector<uint8_t> state{1, 2, 3};
    std::string saved;
    std::string taken;
    Check(!with_terms->CanSaveState() && with_terms->Reset(3, obs.data(), error) && !with_terms->SaveState(state, saved) &&
              state.empty() && Has(saved, "does not save its copies"),
          "with Python terms it does not: " + error + saved);
    // And bytes it is given are refused without a word to the environment: its copies step on
    Check(!with_terms->RestoreState({1, 2, 3}, taken) && Has(taken, "does not take saved copies back") &&
              with_terms->Step(actions.data(), out, error),
          "nor does it take copies back, and it steps on: " + taken + error);
}

void CheckSameAsCpp(PythonNodeProvider& provider) {
    std::printf("the Python terms give what the same terms written in C++ give\n");
    const auto settings = Settings({Term("Upright", "upright", {{"angle", TaskValue::Text("pole.angle")},
                                                                {"scale", TaskValue::Number(2.0)},
                                                                {"weight", TaskValue::Number(0.5)}}),
                                    Term("Calm", "calm")},
                                   {Term("Lean", "lean", {{"angle", TaskValue::Text("pole.angle")}})},
                                   {Term("Leaning", "leaning", {{"angle", TaskValue::Text("pole.angle")},
                                                                {"limit", TaskValue::Number(0.12)}})});
    std::string error;
    std::string cost;
    const auto python = Run(settings, 120, error, &cost);
    Check(!python.empty(), "Cart Pole steps with four Python terms: " + error);
    Check(Has(cost, "Python terms: ") && Has(cost, "ms a step"), "their cost is measured: " + cost);
    CheckCopiesNotSaved(settings);

    auto kinds = rl::EngineTermRegistry::Instance().Kinds();
    rl::EngineTermRegistry::Instance().Set(std::move(kinds), [](const std::vector<rl::EngineTerm>& terms, std::string&) {
        return std::make_unique<CppTerms>(terms);
    });
    const auto cpp = Run(settings, 120, error);
    provider.Rescan();  // the Python terms again
    float worst = python.size() == cpp.size() ? 0.0f : 1.0f;
    for (size_t i = 0; i < std::min(python.size(), cpp.size()); ++i) worst = std::max(worst, std::fabs(python[i] - cpp[i]));
    Check(!cpp.empty() && worst < 1e-5f,
          "every reward, every column and every observation, step by step (largest difference " + std::to_string(worst) + ")");
    Check(Run(settings, 120, error) == python, "the same seed gives the same numbers again");
}

void CheckStepCompletion() {
    const py::gil_scoped_acquire gil;
    auto nodes = py::module_::import("pycyxwiz.nodes");
    const py::object make = nodes.attr("_engine_step");
    py::list seen;
    nodes.attr("_engine_step") = py::cpp_function([make, seen](py::args args) mutable {
        py::object step = make(*args);
        seen.append(step);
        return step;
    });
    std::string error;
    const auto good = Term("Calm", "calm");
    const bool ok = !Run(Settings({good}), 1, error).empty();
    const size_t completed = seen.size();
    const bool failed = Run(Settings({good, Term("Fails", "broken")}), 1, error).empty();
    nodes.attr("_engine_step") = make;
    Check(ok && completed > 0 && failed && seen.size() > completed &&
              Has(error, "Reward 'broken' failed") && Has(error, "division by zero") && Has(error, "Traceback"),
          "a later term's failure preserves its original traceback: " + error);
    for (auto step : seen) {
        bool expired = false;
        try {
            (void)py::getattr(step, "action");
        } catch (const py::error_already_set& e) {
            expired = e.matches(PyExc_RuntimeError) && Has(e.what(), "the step is over");
        }
        Check(expired, "the step expires on success and on a later term's error");
    }
}

void CheckMistakes() {
    std::printf("a term that is wrong stops the run and is named\n");
    const auto said = [](const std::string& entry, const std::string& name, rl::TaskValues params = {}) {
        std::string error;
        const auto rows = Run(Settings({Term("Calm", "calm"), Term(entry, name, std::move(params))}), 3, error);
        return rows.empty() ? error : std::string();
    };
    std::string error = said("Wide", "wide");
    Check(Has(error, "Reward 'wide' failed") && Has(error, "shape [8, 4]") && Has(error, "[8] or [8, 1]"),
          "the wrong shape: " + error.substr(0, 160));
    error = said("Remembers", "counts");
    Check(Has(error, "Reward 'counts' failed: it gave two answers for the same step"), "two answers: " + error);
    error = said("Infinite", "endless");
    Check(Has(error, "Reward 'endless' failed: it gave ") && Has(error, "for copy 0 (Infinite.value in ") && Has(error, "node.py)"),
          "not finite: " + error);
    error = said("Fails", "broken");
    Check(Has(error, "Reward 'broken' failed: Fails (Python bundle com.example.terms), node.py line ") &&
              Has(error, ": division by zero\n") && Has(error, "Traceback") && Has(error, "in value"),
          "a Python error, with where it was raised: " + error);
    error.clear();
    Check(Run(Settings({}, {}, {Term("Half", "half")}), 3, error).empty() && Has(error, "Ending 'half' failed: it gave 0.5 for copy 0"),
          "an ending that is neither 0 nor 1: " + error);
    error = said("Upright", "upright", {{"angle", TaskValue::Text("cart.height")}});
    Check(Has(error, "does not measure 'cart.height'"), "a quantity that is not there: " + error);
}

// A saved policy remembers which code its terms ran, and playback refuses an
// environment that no longer gives what the policy was trained on
void CheckTrainedPolicy(const std::shared_ptr<rl::TrainedPolicy>& trained, const fs::path& work, PythonNodeProvider& provider) {
    std::string error;
    const fs::path file = work / "terms.cyxmodel";
    Check(rl::SaveTrainedPolicy(*trained, file, error), "the policy is saved: " + error);
    const auto change = [](const rl::TrainedPolicy& policy) {
        return rl::EngineTermsCodeChange(policy.config.environment_settings.at(rl::kEngineTermsSetting));
    };
    auto loaded = rl::LoadTrainedPolicy(file, error);
    Check(loaded && loaded->config.observation_size == 6 && change(*loaded).empty(), "and loaded, with the same code: " + error);
    auto kinds = rl::EngineTermRegistry::Instance().Kinds();
    for (auto& kind : kinds) kind.content_hash = "sha256:other";
    rl::EngineTermRegistry::Instance().Set(std::move(kinds), MakePythonTerms);
    loaded = rl::LoadTrainedPolicy(file, error);
    Check(loaded && Has(change(*loaded), "has changed since this policy was trained"),
          "loaded beside other code, it says so: " + error);
    provider.Rescan();

    rl::PolicyPlayback playback;
    playback.SetConditions(Settings({}), 1);  // the observation's numbers are gone
    const bool started = playback.Start(trained, rl::PlaybackSpeed::Fastest, true, error);
    const auto since = std::chrono::steady_clock::now();
    while (started && playback.Get().state == rl::PolicyPlayback::State::Playing &&
           std::chrono::steady_clock::now() - since < std::chrono::seconds(20))
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto seen = playback.Get();
    Check(seen.state == rl::PolicyPlayback::State::Failed &&
              Has(seen.message, "trained on 6 observed values; the environment now gives 4"),
          "playback refuses an environment of another size: " + error + seen.message);
    playback.Stop();
}

void CheckTraining(const fs::path& work, PythonNodeProvider& provider) {
    std::printf("PPO trains on a Python reward, a Python observation and a Python ending\n");
    rl_graph_test::Ids ids;
    auto graph = rl_graph_test::Pattern(ids);
    graph.At(ids.env).parameters[std::string(rl_graph::kSettingPrefix) + rl::kEngineTermsSetting] =
        Settings({Term("Upright", "upright", {{"angle", TaskValue::Text("pole.angle")}, {"weight", TaskValue::Number(2.0)}})},
                 {Term("Lean", "lean", {{"angle", TaskValue::Text("pole.angle")}})},
                 {Term("Leaning", "leaning", {{"angle", TaskValue::Text("pole.angle")}})})
            .at(rl::kEngineTermsSetting);
    SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>& settings,
                              plugin::PluginEnvironmentInfo& info, std::string& why) {
        plugin::PluginEnvironmentRegistry::Environment found;
        if (!plugin::PluginEnvironmentRegistry::Instance().Describe(key, settings, found, why)) return false;
        info = found.info;
        return true;
    });
    GraphCompiler compiler;
    const auto compiled = compiler.Compile(graph.nodes, graph.links, true);
    Check(compiled.is_valid && compiled.rl, "the PPO pattern compiles: " + compiled.error_message);
    if (!compiled.rl) return;
    auto config = std::make_shared<RLTrainingConfiguration>(*compiled.rl);
    std::string error;
    Check(config->environment.reward_terms.size() == 2 && config->observation_size == 6,
          "its environment has a reward and an observation of the bundle's");
    config->ppo.total_timesteps = 3 * static_cast<int64_t>(config->copies) * config->ppo.n_steps;
    config->ppo.target_return = std::numeric_limits<float>::quiet_NaN();

    ClearPendingExecutionDeviceSelection();
    SetPendingExecutionDeviceSelection(DeviceType::CPU, 0);
    ClearSessionExecutionPolicy();
    SetSessionExecutionPolicy(ExecutionPolicy::Strict);
    rl::RLTrainingRun run;
    Check(run.Start(config, rl_graph_test::Json(graph), error), "the run starts: " + error);
    std::vector<rl::PpoUpdateMetrics> updates;
    const auto started = std::chrono::steady_clock::now();
    while (run.Active() && std::chrono::steady_clock::now() - started < std::chrono::minutes(5)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        for (const auto& m : run.TakeUpdates()) updates.push_back(m);
    }
    for (const auto& m : run.TakeUpdates()) updates.push_back(m);
    const auto trained = run.Trained();
    Check(run.GetState() == rl::RLTrainingRun::State::Finished && updates.size() >= 3 && trained,
          "it finishes " + std::to_string(updates.size()) + " updates: " + run.Message());
    if (updates.empty() || !trained) return;
    const auto& last = updates.back();
    Check(last.reward_terms.size() == 2 && last.reward_terms[1].name == "upright" &&
              last.reward_terms[1].per_episode > last.reward_terms[0].per_episode,
          "an episode's return is split into the environment's own and the term's (twice the weight)");
    Check(last.endings.size() >= 2 && std::any_of(last.endings.begin(), last.endings.end(), [](const auto& e) {
              return e.name == "leaning" && e.share > 0.5;
          }), "most episodes end by the term, and the dashboard is told");
    const bool cost = std::any_of(last.environment_stats.begin(), last.environment_stats.end(),
                                  [](const auto& stat) { return stat.label == "Python terms"; });
    Check(cost, "the dashboard is given what the term costs");
    const auto& kept = trained->config.environment_settings.at(rl::kEngineTermsSetting);
    Check(Has(kept, "sha256:") && rl::EngineTermsCodeChange(kept).empty(), "the trained policy keeps the code's hash");
    CheckTrainedPolicy(trained, work, provider);
}

}  // namespace

int main() {
    const fs::path fixture = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "fixtures" / "python_bundles" /
                             "example-terms.cyxnode";
    const fs::path work = fs::temp_directory_path() / "cyxwiz_python_task_terms_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    const fs::path bundle = work / "nodes" / "example-terms.cyxnode";
    fs::create_directories(bundle);
    for (const char* file : {"node.json", "node.py"}) fs::copy_file(fixture / file, bundle / file);
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    std::printf("a bundle's terms are listed without Python, and run only once approved\n");
    PythonNodeApprovals approvals(work / "node_approvals.json");
    PythonNodeProvider provider(approvals);
    provider.Refresh({work / "nodes"});
    const auto kinds = rl::EngineTermRegistry::Instance().Kinds();
    Check(provider.Issues().empty() && kinds.size() == 9, "the bundle's nine terms are kinds of task terms");
    const auto settings = Settings({Term("Upright", "upright", {{"angle", TaskValue::Text("pole.angle")}})});
    std::string error;
    Check(Run(settings, 1, error).empty() && Has(error, "com.example.terms is not approved yet"), "not approved: " + error);
    approvals.Approve({kBundle, provider.Bundles().at(0).bundle.content_hash, "", "", "approved"});
    Check(provider.Refresh({work / "nodes"}), "the approval is seen");
    PythonNodeRuntime::Instance().ClearWanted();
    Check(Run(settings, 1, error).empty() && PythonNodeRuntime::Instance().Wanted(),
          "approved, it needs Python running, and asks for it: " + error);

#ifdef _WIN32
    _putenv_s("PYTHONHOME", CYXWIZ_TEST_PYTHONHOME);
#else
    setenv("PYTHONHOME", CYXWIZ_TEST_PYTHONHOME, 1);
#endif
    py::scoped_interpreter interpreter;
    {
        cyxwiz::test::AddBuiltPycyxwiz(CYXWIZ_TEST_EXE_DIR, CYXWIZ_TEST_PYCYXWIZ_DIR);
    }
    {
        py::gil_scoped_release released;  // as in the Engine: a run's thread takes the lock
        CheckSameAsCpp(provider);
        CheckStepCompletion();
        CheckMistakes();
        CheckTraining(work, provider);
        provider.Clear();
    }
    fs::remove_all(work, ec);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_python_task_terms: all checks passed\n");
    return EXIT_SUCCESS;
}
