// Training from Python (TOFIX273 4n step 3): the Engine's graph compiler,
// training run and saved policy, handed to Python. Nothing here trains: a
// graph trains as on the dashboard, on the device Preferences > Devices chose.

#include "environment_host_training.h"

#include "../core/arrayfire_backend_discovery_isolation.h"
#include "../core/compute_path_evidence.h"
#include "../core/compute_runtime_paths.h"
#include "../core/graph_compiler.h"
#include "../core/machine_compute_preference.h"
#include "../core/rl/evaluation_report.h"
#include "../core/rl/registry_environment_lookup.h"
#include "../core/rl/rl_checkpoint.h"
#include "../core/rl/rl_training_run.h"
#include "../core/rl/trained_policy.h"
#include "../core/rl_evaluate_presentation.h"
#include "../core/rl_graph_presentation.h"
#include "../core/rl_python_presentation.h"
#include "../core/route_qualification_snapshot.h"
#include "../core/sha256_digest.h"
#include "../gui/graph_file.h"
#include "registries/plugin_environment_registry.h"

#include <cyxwiz/cyxwiz.h>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace cyxwiz::plugin {
namespace {

std::vector<std::weak_ptr<rl::RLTrainingRun>> started_runs;  // with the GIL held

// Ends a run and joins its worker. One caller at a time, whatever threads
// Python has; never with the GIL held.
void EndRun(rl::RLTrainingRun& run) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    run.StopAndWait();
}

// What the Engine does at its start, before a graph compiles or a network is
// built: ArrayFire, this machine's verified devices and the one chosen in
// Preferences > Devices. Once per process.
void PrepareDevices() {
    static bool prepared = false;
    if (prepared) return;
    // The Engine marks its own Python (python_engine.cpp). This module's plugins, device choice and
    // guard of one run at a time are not the Engine's, so the two would train over each other.
    if (py::hasattr(py::module_::import("sys"), "cyxwiz_engine"))
        throw std::runtime_error("A script inside the Engine cannot train or load a policy with pycyxwiz.rl: run it "
                                 "with a Python of its own, outside the Engine. In the Engine, use Train and Policy "
                                 "Playback.");
    if (!IsInitialized()) {
        ScopedArrayFireBackendDiscoveryIsolation isolation;
        std::string error;
        if (!isolation.Apply(error)) throw std::runtime_error("ArrayFire's devices could not be looked up: " + error);
        if (!Initialize()) throw std::runtime_error("The compute backend did not start.");
    }
    LoadAndInstallRouteQualificationSnapshot(GetRouteQualificationCachePath());
    ApplyMachineComputePreference();
    const auto devices = Device::GetAvailableDevices();
    ResolveSavedDeviceAtStartup(devices);
    if (const auto snapshot = GetRouteQualificationSnapshot()) ApplyComputePathEvidence(*snapshot, devices);
    rl::UseRegistryEnvironments();
    prepared = true;
}

std::string Joined(const std::vector<std::string>& names) {
    std::string out;
    for (const auto& name : names) out += (out.empty() ? "" : ", ") + name;
    return out;
}

// A Python value as the node keeps it. True and False, numpy's and the words
// too, follow what the parameter holds now or by default: 1 and 0, or true and
// false. A parameter that is true or false takes nothing else.
std::string ParameterText(const std::string& key, const py::handle& value, const std::string& now) {
    if (value.is_none()) throw std::invalid_argument("'" + key + "' needs a value, not None.");
    const auto text = py::str(value).cast<std::string>();
    std::string word = text;
    std::transform(word.begin(), word.end(), word.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (word == "true" || word == "false") {
        const bool on = word == "true";
        if (now == "0" || now == "1") return on ? "1" : "0";
        return word;
    }
    if (now == "true" || now == "false") throw std::invalid_argument("'" + key + "' is True or False, not " + text + ".");
    return text;
}

// One parameter of `node`: refused when nothing reads it, so that a misspelt
// name never trains something else.
void ChangeParameter(gui::MLNode& node, const std::string& key, const py::handle& value) {
    const auto it = node.parameters.find(key);
    const std::string prefix = rl_graph::kSettingPrefix;
    if (node.type == gui::NodeType::RLEnvironment && key.rfind(prefix, 0) == 0) {
        PluginEnvironmentRegistry::Environment environment;
        const std::string chosen = node.parameters.count("environment") ? node.parameters.at("environment") : "";
        if (!PluginEnvironmentRegistry::Instance().Find(chosen, environment))
            throw std::invalid_argument("'" + key + "' is a setting of the environment '" + chosen +
                                        "', which no loaded plugin offers. Load its plugin first (load_plugin).");
        std::vector<std::string> known;
        for (const auto& setting : environment.info.settings) {
            known.push_back(prefix + setting.key);
            if (known.back() != key) continue;
            node.parameters[key] = ParameterText(key, value, it != node.parameters.end() ? it->second : setting.default_value);
            return;
        }
        throw std::invalid_argument(environment.info.id + " has no setting '" + key + "'. It has: " + Joined(known));
    }
    if (it == node.parameters.end()) {
        std::vector<std::string> known;
        for (const auto& [name, unused] : node.parameters) known.push_back(name);
        throw std::invalid_argument("The node '" + node.name + "' has no parameter '" + key + "'. It has: " + Joined(known));
    }
    it->second = ParameterText(key, value, it->second);
}

// {node name: {parameter: value}}
void ApplyChanges(std::vector<gui::MLNode>& nodes, const py::dict& changes) {
    for (const auto& [name_object, parameters] : changes) {
        const auto name = py::str(name_object).cast<std::string>();
        std::vector<gui::MLNode*> named;
        std::vector<std::string> names;
        for (auto& node : nodes) {
            names.push_back(node.name);
            if (node.name == name) named.push_back(&node);
        }
        if (named.empty())
            throw std::invalid_argument("The graph has no node named '" + name + "'. It has: " + Joined(names));
        if (named.size() > 1)
            throw std::invalid_argument(std::to_string(named.size()) + " nodes are named '" + name +
                                        "': give the one to change a name of its own in the Engine.");
        const auto values = parameters.cast<std::map<std::string, py::object>>();
        // The environment before its settings, which are the new one's
        if (const auto it = values.find("environment"); it != values.end()) {
            auto& held = named[0]->parameters;
            const std::string before = held.count("environment") ? held.at("environment") : "";
            ChangeParameter(*named[0], it->first, it->second);
            // Another environment starts from its own defaults, as when it is picked in Properties
            if (named[0]->type == gui::NodeType::RLEnvironment && held.at("environment") != before)
                std::erase_if(held, [](const auto& p) { return p.first.rfind(rl_graph::kSettingPrefix, 0) == 0; });
        }
        for (const auto& [key, value] : values)
            if (key != "environment") ChangeParameter(*named[0], key, value);
    }
}

// A mean over no episodes yet is None
py::object Mean(float value) { return std::isnan(value) ? py::object(py::none()) : py::object(py::float_(value)); }

// A folder Python gave, or none for None
std::filesystem::path FolderOrNone(const py::object& value, const char* name) {
    if (value.is_none()) return {};
    try {
        return value.cast<std::filesystem::path>();
    } catch (const py::cast_error&) {
        throw std::invalid_argument(std::string(name) + " takes a folder's path or None.");
    }
}

py::object TextOrNone(const std::filesystem::path& path) {
    return path.empty() ? py::object(py::none()) : py::object(py::str(rl_python::PathText(path)));
}

// What PPO's updates and the other learners' reports both have
template <typename Metrics>
void CommonNumbers(py::dict& d, const Metrics& m) {
    d["steps"] = m.timesteps;
    d["episodes"] = m.episodes;
    d["mean_return"] = Mean(m.mean_episode_return);
    d["mean_length"] = Mean(m.mean_episode_length);
    d["learning_rate"] = m.learning_rate;
    d["steps_per_second"] = m.steps_per_second;
    d["reached_target"] = m.reached_target;
    d["compute_path"] = m.compute_path;
    py::dict terms, endings, environment;
    for (const auto& term : m.reward_terms) terms[py::str(term.name)] = term.per_episode;
    for (const auto& ending : m.endings) endings[py::str(ending.name)] = ending.share;
    for (const auto& stat : m.environment_stats) environment[py::str(stat.label)] = stat.value;
    d["reward_terms"] = terms;
    d["endings"] = endings;
    d["environment"] = environment;
}

py::dict Numbers(const rl::PpoUpdateMetrics& m) {
    py::dict d;
    d["update"] = m.update;
    CommonNumbers(d, m);
    d["loss"] = m.loss;
    d["policy_loss"] = m.policy_loss;
    d["value_loss"] = m.value_loss;
    d["entropy_loss"] = m.entropy_loss;
    d["approx_kl"] = m.approx_kl;
    d["clip_fraction"] = m.clip_fraction;
    d["explained_variance"] = m.explained_variance;
    d["std"] = m.std;
    return d;
}

py::dict Numbers(const rl::OffPolicyUpdateMetrics& m, RLAlgorithm algorithm) {
    py::dict d;
    d["update"] = m.report;
    CommonNumbers(d, m);
    d["gradient_steps"] = m.updates;
    d["learning"] = m.learning;
    d["critic_loss"] = m.critic_loss;
    d["mean_q"] = m.mean_q;
    if (m.policy_health) {
        const auto& h = *m.policy_health;
        py::dict sample;
        sample["rows"] = h.rows;
        sample["dimensions"] = h.dimensions;
        sample["near_limit"] = h.near_limit;
        sample["max_lower_fraction"] = h.lower;
        sample["max_upper_fraction"] = h.upper;
        sample["concentrated"] = h.Concentrated();
        sample["q1"] = h.q1;
        sample["q2"] = h.q2;
        sample["critic_gap"] = h.critic_gap;
        d["policy_health"] = sample;
    }
    d["buffer_size"] = m.buffer_size;
    if (algorithm == RLAlgorithm::DQN) {
        d["exploration_rate"] = m.exploration_rate;
    } else {
        d["actor_loss"] = m.actor_loss;
    }
    if (algorithm == RLAlgorithm::SAC) {
        d["ent_coef"] = m.ent_coef;
        d["ent_coef_loss"] = m.ent_coef_loss;
    }
    return d;
}

class Policy {
public:
    explicit Policy(std::shared_ptr<rl::TrainedPolicy> policy) : policy_(std::move(policy)) {}

    static Policy Load(const std::filesystem::path& file) {
        PrepareDevices();
        std::string error;
        std::shared_ptr<rl::TrainedPolicy> loaded;
        {
            py::gil_scoped_release release;
            loaded = rl::LoadTrainedPolicy(file, error);
        }
        if (!loaded) throw std::runtime_error(error);
        return Policy(std::move(loaded));
    }

    void Save(const std::filesystem::path& file) const {
        std::string error;
        bool saved = false;
        {
            py::gil_scoped_release release;
            saved = rl::SaveTrainedPolicy(*policy_, file, error);
        }
        if (!saved) throw std::runtime_error(error);
    }

    // One observation, or a row for each copy; the actions in the same form
    py::object Act(const py::array_t<float, py::array::c_style | py::array::forcecast>& observations, bool best,
                   uint64_t seed) const {
        const auto size = static_cast<py::ssize_t>(policy_->config.observation_size);
        const bool one = observations.ndim() == 1;
        if ((!one && observations.ndim() != 2) || observations.shape(observations.ndim() - 1) != size)
            throw std::invalid_argument("The policy takes observations of " + std::to_string(size) +
                                        " numbers: one, or a row for each copy.");
        const py::ssize_t rows = one ? 1 : observations.shape(0);
        std::vector<float> values(observations.data(), observations.data() + observations.size());
        std::vector<float> actions;
        if (rows > 0) {
            py::gil_scoped_release release;
            actions = rl::PolicyActions(*policy_, values, static_cast<size_t>(rows), best, seed);
        }
        const auto& environment = policy_->config.environment;
        if (environment.OneChoice()) {
            if (one) return py::int_(static_cast<int64_t>(std::lround(actions.at(0))));
            py::array_t<int64_t> chosen(rows);
            for (py::ssize_t i = 0; i < rows; ++i)
                chosen.mutable_data()[i] = static_cast<int64_t>(std::lround(actions.at(static_cast<size_t>(i))));
            return chosen;
        }
        const py::ssize_t width = environment.ActionSize();
        py::array_t<float> out(one ? std::vector<py::ssize_t>{width} : std::vector<py::ssize_t>{rows, width});
        if (static_cast<py::ssize_t>(actions.size()) != out.size())
            throw std::runtime_error("The policy gave " + std::to_string(actions.size()) + " numbers for " +
                                     std::to_string(out.size()) + ".");
        std::copy(actions.begin(), actions.end(), out.mutable_data());
        return out;
    }

    const RLTrainingConfiguration& Config() const { return policy_->config; }
    int64_t Steps() const { return policy_->steps; }
    py::object MeanReturn() const { return Mean(policy_->mean_return); }
    const std::shared_ptr<rl::TrainedPolicy>& Trained() const { return policy_; }

private:
    std::shared_ptr<rl::TrainedPolicy> policy_;
};

class Run {
public:
    // storage: where the run keeps its checkpoints, and what it goes on from
    Run(std::shared_ptr<const RLTrainingConfiguration> config, const std::string& graph_json,
        const rl::RLTrainingRun::Storage& storage)
        : algorithm_(config->algorithm), run_(std::make_shared<rl::RLTrainingRun>()) {
        std::string error;
        bool started = false;
        {
            py::gil_scoped_release release;
            started = run_->Start(std::move(config), graph_json, storage, error);
        }
        if (!started) throw std::runtime_error(error);
        started_runs.erase(std::remove_if(started_runs.begin(), started_runs.end(),
                                          [](const auto& run) { return run.expired(); }),
                           started_runs.end());
        started_runs.push_back(run_);
    }
    ~Run() {
        if (!run_) return;
        py::gil_scoped_release release;
        EndRun(*run_);
    }
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    std::string State() const {
        Active();
        switch (run_->GetState()) {
            case rl::RLTrainingRun::State::Running: return run_->Paused() ? "paused" : "running";
            case rl::RLTrainingRun::State::Finished: return "finished";
            case rl::RLTrainingRun::State::Stopped: return "stopped";
            case rl::RLTrainingRun::State::Failed: return "failed";
            case rl::RLTrainingRun::State::Idle: break;
        }
        return "idle";
    }
    // Why it failed or how it ended; while it waits for its GPU, for what
    std::string Message() const {
        const std::string waiting = run_->Waiting();
        return waiting.empty() ? run_->Message() : waiting;
    }
    py::object Device() const {
        const auto device = run_->Device();
        if (!device.valid) return py::none();
        py::dict d;
        d["name"] = device.device_name;
        d["backend"] = device.effective_backend;
        d["id"] = device.effective_device_id;
        d["requested_backend"] = device.requested_backend;
        d["fallback_reason"] = device.selection_fallback_applied ? device.selection_fallback_reason : std::string();
        return d;
    }
    void Pause() { run_->Pause(); }
    void Resume() { run_->Resume(); }
    void Stop() {
        py::gil_scoped_release release;
        run_->Stop();
    }

    // The next update's numbers, waiting for them; the end of the run ends
    // the iteration, or raises why it failed
    py::dict Next() {
        while (true) {
            // The state first: what the run reported before it ended is still taken
            const bool active = Active();
            Take();
            if (!waiting_.empty()) {
                py::dict numbers = std::move(waiting_.front());
                waiting_.pop_front();
                return numbers;
            }
            if (!active) {
                RaiseFailure();
                throw py::stop_iteration();
            }
            Rest();
        }
    }
    // Returns once the run has ended; a paused run is refused, as it would never end
    std::string Wait() {
        while (Active()) {
            if (run_->Paused()) throw std::runtime_error("The run is paused: resume or stop it before waiting for its end.");
            Rest();
        }
        RaiseFailure();
        return State();
    }
    Policy Trained() const {
        if (run_->Active()) throw std::runtime_error("The run is still training: wait for its end, or stop it, first.");
        auto policy = run_->Trained();
        if (!policy) {
            const std::string why = run_->Message();
            throw std::runtime_error("The run left no policy" + (why.empty() ? std::string(".") : ": " + why));
        }
        return Policy(std::move(policy));
    }

    // ---- What the run keeps of itself

    // Its own folder in the checkpoints folder; None when it writes none
    py::object Folder() const { return TextOrNone(run_->SavedSoFar().run_folder); }
    // Its last checkpoint; None when the run writes none
    py::object Saved() const {
        const auto saved = run_->SavedSoFar();
        if (!saved.on) return py::none();
        py::dict d;
        d["checkpoint"] = TextOrNone(saved.folder);
        d["update"] = saved.update;
        d["steps"] = saved.steps;
        d["saved_utc"] = saved.saved_utc;
        d["error"] = saved.error;
        return d;
    }
    void SaveNow() {
        if (!run_->SavedSoFar().on)
            throw std::runtime_error("The run writes no checkpoints: start it with train(checkpoints=folder).");
        // Its last checkpoint is written where the training ends, before its two policies are compared
        if (!run_->Active() || run_->Comparing())
            throw std::runtime_error("The run trains no more: it writes no further checkpoint.");
        run_->SaveNow();
    }
    // The policy of the highest mean return over 100 episodes so far; None before there is one
    py::object Best() const {
        const auto best = run_->BestSoFar();
        if (best.update == 0) return py::none();
        py::dict d;
        d["update"] = best.update;
        d["steps"] = best.steps;
        d["mean_return"] = Mean(best.mean_return);
        return d;
    }
    // Where a run that goes on started from; None for a new run
    py::object ResumedFrom() const {
        const auto from = run_->Resumed();
        if (!from.resumed) return py::none();
        py::dict d;
        d["update"] = from.update;
        d["steps"] = from.steps;
        d["same_copies"] = from.same_copies;
        d["copies_note"] = from.copies_note;
        d["note"] = from.note;
        return d;
    }
    // The run's end, when its best policy is not its last one: both played on the same starts
    py::object Compared() const {
        using State = rl::RLTrainingRun::BestOrLast::State;
        const auto compared = run_->Compared();
        if (compared.state == State::None) return py::none();
        const auto played = [](const rl::RLTrainingRun::Played& p) {
            py::dict d;
            d["update"] = p.update;
            d["steps"] = p.steps;
            d["mean_return"] = p.mean;
            d["lowest"] = p.lowest;
            d["quarter"] = p.quarter;
            d["median"] = p.median;
            d["three_quarters"] = p.three_quarters;
            d["highest"] = p.highest;
            return d;
        };
        py::dict d;
        d["state"] = compared.state == State::Playing   ? "playing"
                     : compared.state == State::Done    ? "done"
                     : compared.state == State::Skipped ? "skipped"
                                                        : "failed";
        d["episodes_played"] = compared.played;
        d["episodes"] = compared.total;
        d["keeps"] = compared.keeps_best ? "best" : "last";
        if (compared.state == State::Done) {
            d["best"] = played(compared.best);
            d["last"] = played(compared.last);
            d["starts"] = compared.difference.starts;
            d["difference"] = compared.difference.mean;  // the last one's return less the best one's
            d["within_chance"] = compared.within_chance;
        }
        if (compared.state == State::Failed) d["message"] = compared.message;
        return d;
    }
    void SkipComparison() { run_->SkipComparison(); }
    // Which policy policy() gives: "best" or "last"
    void Keep(const std::string& which) {
        if (which != "best" && which != "last") throw std::invalid_argument("keep takes \"best\" or \"last\".");
        if (run_->Active()) throw std::runtime_error("The run is still training: wait for its end, or stop it, first.");
        if (!run_->KeepBest(which == "best") && which == "best")
            throw std::runtime_error("The run kept no best policy apart from its last one.");
    }

private:
    // Whether it still trains. Once it does not, its worker has ended too: the
    // copies, the device and the one run at a time are free for the next.
    bool Active() const {
        if (run_->Active()) return true;
        py::gil_scoped_release release;
        EndRun(*run_);
        return false;
    }
    void Take() {
        if (IsOffPolicy(algorithm_)) {
            for (const auto& m : run_->TakeOffPolicyReports()) waiting_.push_back(Numbers(m, algorithm_));
        } else {
            for (const auto& m : run_->TakeUpdates()) waiting_.push_back(Numbers(m));
        }
    }
    void RaiseFailure() const {
        if (run_->GetState() == rl::RLTrainingRun::State::Failed) throw std::runtime_error(run_->Message());
    }
    // A short wait that lets other Python threads run and Ctrl+C through
    static void Rest() {
        {
            py::gil_scoped_release release;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (PyErr_CheckSignals() != 0) throw py::error_already_set();
    }

    RLAlgorithm algorithm_;
    std::shared_ptr<rl::RLTrainingRun> run_;
    std::deque<py::dict> waiting_;
};

class Graph {
public:
    Graph(const std::filesystem::path& file, const py::dict& changes) {
        PrepareDevices();
        GraphDocument graph;
        std::string error;
        if (!Read(file, graph, error)) throw std::runtime_error(error);
        Take(graph, changes);
    }
    // A graph that Read gave
    Graph(GraphDocument graph, const py::dict& changes) {
        PrepareDevices();
        Take(graph, changes);
    }
    // The file's graph; false, with the reason, when it does not read
    static bool Read(const std::filesystem::path& file, GraphDocument& graph, std::string& error) {
        if (gui::ReadGraphFile(file, graph, error)) return true;
        error = rl_python::PathText(file) + ": " + error;
        return false;
    }

    bool Valid() const { return valid_; }
    py::list Problems() const {
        py::list out;
        for (const auto& [level, node, message] : problems_) {
            py::dict d;
            d["level"] = level == IssueLevel::Error ? "error" : level == IssueLevel::Warning ? "warning" : "info";
            d["node"] = node;
            d["message"] = message;
            out.append(d);
        }
        return out;
    }
    const RLTrainingConfiguration& Config() const {
        if (!config_) throw std::runtime_error("The graph does not train a policy: " + first_error_);
        return *config_;
    }
    std::unique_ptr<Run> Start(const rl::RLTrainingRun::Storage& storage) const {
        if (!valid_) throw std::runtime_error("The graph cannot train: " + first_error_);
        return std::make_unique<Run>(config_, text_, storage);
    }
    // checkpoints: the folder the run makes its own folder in. resume: a run's
    // folder, or one checkpoint, that the run goes on from.
    std::unique_ptr<Run> Train(const py::object& checkpoints, const py::object& resume) const {
        return Start({FolderOrNone(checkpoints, "checkpoints"), FolderOrNone(resume, "resume")});
    }

private:
    // The graph with the changes, compiled: what it trains, or why it cannot
    void Take(GraphDocument& graph, const py::dict& changes) {
        ApplyChanges(graph.nodes, changes);
        text_ = gui::GraphFileText(graph);
        const auto compiled = GraphCompiler().Compile(graph.nodes, graph.links, true);
        for (const auto& issue : compiled.issues) {
            if (issue.level == IssueLevel::Error) first_error_ = first_error_.empty() ? issue.message : first_error_;
            problems_.emplace_back(issue.level, issue.node_name, issue.message);
        }
        if (first_error_.empty()) first_error_ = compiled.error_message;
        config_ = compiled.rl;
        valid_ = compiled.is_valid && config_;
        if (!config_ && first_error_.empty())
            first_error_ = "it has no reinforcement learning node (PPO, SAC, TD3 or DQN)";
    }

    std::string text_;
    std::string first_error_;
    std::vector<std::tuple<IssueLevel, std::string, std::string>> problems_;
    std::shared_ptr<const RLTrainingConfiguration> config_;
    bool valid_ = false;
};

// A run goes on from its folder, or from one checkpoint, with the graph the checkpoint holds
std::unique_ptr<Run> ResumeRun(const std::filesystem::path& folder, const py::dict& changes) {
    std::vector<rl::RunCheckpointInfo> candidates;
    {
        py::gil_scoped_release release;
        candidates = rl::ResumeCandidates(folder);
    }
    if (candidates.empty())
        throw std::runtime_error(rl_python::PathText(folder) + " holds no checkpoint of a training run.");
    PrepareDevices();
    // The newest checkpoint whose graph reads. The run goes on from the newest whose files are whole,
    // and a graph that does not read is a file that is not: its checkpoint is passed over there too.
    GraphDocument held;
    std::string unread;
    bool read = false;
    for (const auto& candidate : candidates) {
        std::string error;
        held = {};
        if ((read = Graph::Read(rl::RunCheckpointGraphFile(candidate.folder), held, error))) break;
        if (unread.empty()) unread = error;
    }
    if (!read) throw std::runtime_error(unread);
    const Graph graph(std::move(held), changes);
    return graph.Start({{}, folder});
}

// The runs a checkpoints folder holds, each by its newest checkpoint; the run saved last comes first
py::list CheckpointedRuns(const std::filesystem::path& folder) {
    std::vector<rl::RunCheckpointInfo> runs;
    {
        py::gil_scoped_release release;
        runs = rl::ListCheckpointedRuns(folder);
    }
    py::list out;
    for (const auto& run : runs) {
        py::dict d;
        d["folder"] = TextOrNone(run.folder.parent_path());
        d["checkpoint"] = TextOrNone(run.folder);
        d["learner"] = run.learner;
        d["environment"] = run.environment_key.empty() ? run.environment : run.environment_key;
        d["update"] = run.update;
        d["steps"] = run.steps;
        d["total_steps"] = run.total_steps;
        d["mean_return"] = Mean(run.mean_return);
        d["best_update"] = run.best_update == 0 ? py::object(py::none()) : py::object(py::int_(run.best_update));
        d["best_mean_return"] = Mean(run.best_mean_return);
        d["saved_utc"] = run.saved_utc;
        d["seconds"] = run.seconds;
        d["same_copies"] = run.same_copies;
        d["copies"] = run.copies;
        // How it ended; None: it was cut off, or a process trains it now
        d["ended"] = run.ended.empty() ? py::object(py::none()) : py::object(py::str(run.ended));
        // An ended run with a best policy apart from its last one: the one it kept, and that one's
        // file; otherwise the last policy's
        d["kept"] = run.kept.empty() ? py::object(py::none()) : py::object(py::str(run.kept));
        d["policy"] = TextOrNone(rl::RunCheckpointPolicyFile(run.folder, run.kept == "best"));
        d["training"] = run.training;
        out.append(d);
    }
    return out;
}

// Conditions the policy's environment suggests, as rl.evaluate takes them
py::list SuggestedConditions(const Policy& policy) {
    const auto& config = policy.Config();
    PluginEnvironmentRegistry::Evaluation told;
    std::string error;
    if (!PluginEnvironmentRegistry::Instance().DescribeEvaluation(config.environment_key, config.environment_settings, told, error))
        throw std::runtime_error(error);
    if (!told.problem.empty()) throw std::runtime_error(told.problem);
    py::list out;
    for (const auto& condition : told.evaluation.conditions) {
        py::dict d;
        d["name"] = condition.name;
        d["text"] = condition.text;
        d["settings"] = condition.settings;
        d["held_out"] = rl::SuggestedUse(config.environment_key, config.environment_settings, condition.settings) ==
                        rl::EvaluationUse::HeldOut;
        out.append(d);
    }
    return out;
}

// A player: its name, its policy (none: a baseline, named by `kind`) and the file it was loaded from
using PlayerArgs = std::tuple<std::string, std::string, py::object, std::filesystem::path>;
// A condition: its name, its settings, and whether it is held out (none: not said)
using ConditionArgs = std::tuple<std::string, std::map<std::string, std::string>, std::optional<bool>>;

// Plays them and returns the record as the Evaluate tab exports it
std::string Evaluate(const std::vector<PlayerArgs>& players, const std::vector<ConditionArgs>& conditions, int episodes,
                     uint64_t seed) {
    PrepareDevices();
    rl::EvaluationRecord record;
    auto& spec = record.spec;
    spec.episodes = episodes;
    for (const auto& [name, kind, policy, file] : players) {
        rl::EvaluationPlayer player{name, rl::EvaluationPlayer::Kind::Policy, nullptr};
        if (!policy.is_none()) {
            player.policy = policy.cast<const Policy&>().Trained();
            if (spec.environment_key.empty()) {
                spec.environment_key = player.policy->config.environment_key;
                spec.environment_settings = player.policy->config.environment_settings;
            }
        } else if (kind == "no_action") {
            player.kind = rl::EvaluationPlayer::Kind::NoAction;
        } else if (kind == "random_actions") {
            player.kind = rl::EvaluationPlayer::Kind::RandomActions;
        } else {
            throw std::invalid_argument("There is no baseline '" + kind + "'. There are: no_action, random_actions");
        }
        spec.players.push_back(std::move(player));
        rl::EvaluationSource source;
        std::string error;
        if (!file.empty()) {
            source.file = rl_python::PathText(file.filename());
            if (!Sha256File(file, source.sha256, error)) throw std::runtime_error(rl_python::PathText(file) + ": " + error);
        }
        record.sources.push_back(std::move(source));
    }
    if (spec.environment_key.empty()) throw std::invalid_argument("There is no policy to evaluate.");
    for (size_t c = 0; c < conditions.size(); ++c) {
        const auto& [name, settings, held_out] = conditions[c];
        spec.conditions.push_back({name, settings, rl_evaluate::ConditionSeed(seed, c),
                                   !held_out   ? rl::EvaluationUse::Unmarked
                                   : *held_out ? rl::EvaluationUse::HeldOut
                                               : rl::EvaluationUse::SeenInTraining});
    }
    // The record tells results apart by these names
    std::set<std::string> names;
    for (const auto& player : spec.players)
        if (!names.insert(player.name).second) throw std::invalid_argument("Two players are called " + player.name + ".");
    names.clear();
    for (const auto& condition : spec.conditions)
        if (!names.insert(condition.name).second) throw std::invalid_argument("Two conditions are called " + condition.name + ".");
    if (const std::string problem = rl::EvaluationProblem(spec); !problem.empty()) throw std::invalid_argument(problem);
    PluginEnvironmentRegistry::Evaluation told;
    std::string ignored;  // without it, no ending is called the goal
    if (PluginEnvironmentRegistry::Instance().DescribeEvaluation(spec.environment_key, spec.environment_settings, told, ignored))
        record.goals = told.evaluation.goals;

    // On a thread of its own, so that Ctrl+C stops it
    rl::EvaluationOutcome outcome;
    std::atomic<bool> ended{false};
    std::jthread worker([&](std::stop_token stop) {
        try {
            outcome = rl::RunPolicyEvaluation(spec, stop);
        } catch (const std::exception& e) {
            outcome.state = rl::EvaluationOutcome::State::Failed;
            outcome.message = e.what();
        }
        ended = true;
    });
    while (!ended) {
        {
            py::gil_scoped_release release;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (PyErr_CheckSignals() == 0) continue;
        worker.request_stop();
        {
            py::gil_scoped_release release;
            worker.join();
        }
        throw py::error_already_set();
    }
    worker.join();
    if (outcome.state != rl::EvaluationOutcome::State::Finished) throw std::runtime_error(outcome.message);
    record.results = std::move(outcome.results);
    return rl::EvaluationJson(record);
}

// What a graph and a policy both say about their environment
template <typename T>
void BindConfiguration(py::class_<T>& c) {
    c.def_property_readonly("learner", [](const T& t) { return std::string(RLAlgorithmName(t.Config().algorithm)); },
                            "PPO, SAC, TD3 or DQN")
        .def_property_readonly("environment", [](const T& t) { return t.Config().environment_key; },
                               "The environment's key, for Env or VectorEnv")
        .def_property_readonly("settings", [](const T& t) { return t.Config().environment_settings; },
                               "The environment's settings, for Env or VectorEnv")
        .def_property_readonly("observation_size", [](const T& t) { return t.Config().observation_size; });
}

}  // namespace

void StopHostRuns() {
    std::vector<std::shared_ptr<rl::RLTrainingRun>> runs;
    for (const auto& weak : started_runs)
        if (auto run = weak.lock()) runs.push_back(std::move(run));
    started_runs.clear();
    py::gil_scoped_release release;
    for (const auto& run : runs) EndRun(*run);
}

void BindHostTraining(py::module_& m) {
    py::class_<Policy> policy(m, "Policy", "A trained policy: what a run learned, or a saved .cyxmodel");
    BindConfiguration(policy);
    policy.def_property_readonly("steps", &Policy::Steps, "Environment steps it was trained for")
        .def_property_readonly("mean_return", &Policy::MeanReturn, "Mean return of the run's last 100 episodes, or None")
        .def("act", &Policy::Act, py::arg("observations"), py::arg("best") = true, py::arg("seed") = 0,
             "The actions for one observation or a row for each copy. best=False samples them, from `seed`")
        .def("save", &Policy::Save, py::arg("file"), "Save it as a .cyxmodel, which the Engine's Policy Playback opens");
    m.def("load_policy", &Policy::Load, py::arg("file"));
    m.def("suggested_conditions", &SuggestedConditions, py::arg("policy"));
    m.def("evaluate", &Evaluate, py::arg("players"), py::arg("conditions"), py::arg("episodes"), py::arg("seed"));

    py::class_<Run>(m, "Run", "A training run; iterate it for each update's numbers")
        .def_property_readonly("state", &Run::State, "running, paused, finished, stopped or failed")
        .def_property_readonly("message", &Run::Message, "Why it waits or failed, or how it ended")
        .def_property_readonly("device", &Run::Device, "The device it trains on, None before it is chosen")
        .def("pause", &Run::Pause)
        .def("resume", &Run::Resume)
        .def("stop", &Run::Stop, "Ask it to end after the current update; it keeps its policy")
        .def("wait", &Run::Wait, "Return its last state once it has ended; raises when it failed")
        .def("policy", &Run::Trained, "The policy of an ended run: its last one, or its best one when that was kept")
        .def_property_readonly("folder", &Run::Folder, "The run's own folder of checkpoints, or None when it writes none")
        .def_property_readonly("saved", &Run::Saved,
                               "Its last checkpoint: checkpoint (None before the first), update, steps, saved_utc and "
                               "error (why the last one was not written); None when the run writes none")
        .def("save_now", &Run::SaveNow, "Write a checkpoint at the next update, whatever the interval")
        .def_property_readonly("best", &Run::Best,
                               "The best policy so far (the highest mean return over 100 episodes): update, steps, "
                               "mean_return; None before there is one")
        .def_property_readonly("resumed", &Run::ResumedFrom,
                               "Where a run that goes on started: update, steps, same_copies (False: the copies "
                               "started new episodes), copies_note (why they did although the checkpoint held "
                               "them; else empty) and note; None for a new run")
        .def_property_readonly("compared", &Run::Compared,
                               "The end of a run whose best policy is not its last: both played on the same starts. "
                               "state (playing, done, skipped, failed), keeps (best or last) and, when done, best, "
                               "last, starts, difference (the last one's return less the best one's) and "
                               "within_chance; None when nothing was compared")
        .def("skip_comparison", &Run::SkipComparison, "End the comparison of best and last; the last policy is kept")
        .def("keep", &Run::Keep, py::arg("which"), "Which policy policy() gives after the run: \"best\" or \"last\"")
        .def("__iter__", [](py::object self) { return self; })
        .def("__next__", &Run::Next);

    py::class_<Graph> graph(m, "Graph", "A reinforcement learning graph, compiled as the Engine compiles it");
    graph.def(py::init<const std::filesystem::path&, const py::dict&>(), py::arg("file"), py::arg("changes") = py::dict())
        .def_property_readonly("valid", &Graph::Valid, "Whether it can train")
        .def_property_readonly("problems", &Graph::Problems, "What Compile says: level, node and message of each")
        .def("train", &Graph::Train, py::arg("checkpoints") = py::none(), py::arg("resume") = py::none(),
             "Start training and return the Run. checkpoints: a folder the run writes its checkpoints into, in a "
             "folder of its own. resume: a run's folder, or one checkpoint, that this run goes on from");
    BindConfiguration(graph);
    m.def("resume", &ResumeRun, py::arg("folder"), py::arg("changes") = py::dict());
    m.def("runs", &CheckpointedRuns, py::arg("folder"));
}

}  // namespace cyxwiz::plugin
