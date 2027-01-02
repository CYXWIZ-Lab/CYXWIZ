// A training run's checkpoints (core/rl/rl_checkpoint.h) written, read back and
// pruned; a broken or half-written one is refused by name. What a run was
// compiled as is compared setting by setting and each difference is named; a
// checkpoint comes back with every number of the run's progress as it was; the
// replay buffer is written once over the kept checkpoints and comes back whole,
// also past its capacity; a folder a killed run left is no checkpoint; a file
// that is missing or has one byte changed is refused by name; the writer
// thread writes, prunes and recovers from a write that failed.
//
//   test_rl_checkpoint
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device (the replay
// buffer lives on it).

#include "../src/core/checkpoint_manifest.h"
#include "../src/core/exclusive_file.h"
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/path_text.h"
#include "../src/core/rl/rl_checkpoint.h"
#include "../src/core/sha256_digest.h"
#include "computation_truth/test_device_selection.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;
namespace fs = std::filesystem;
using json = nlohmann::json;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}
// With the reason a call gave. `why` is read here, after `ok` was worked out: a
// message put together in the argument list may be made before the call.
void Check(bool ok, const std::string& what, const std::string& why) {
    if (ok) return;
    std::printf("FAIL: %s: %s\n", what.c_str(), why.c_str());
    ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::string ReadAll(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The same file with other bytes (its links see them too)
void WriteAll(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// One byte of a file changed while this lives, its size kept
struct OneByteChanged {
    fs::path path;
    std::string before;
    explicit OneByteChanged(const fs::path& file) : path(file), before(ReadAll(file)) {
        std::string changed = before;
        changed[changed.size() / 2] = static_cast<char>(changed[changed.size() / 2] ^ 0x01);
        WriteAll(path, changed);
    }
    ~OneByteChanged() { WriteAll(path, before); }
};

// A file changed as its writer could have written it: the manifest's size and
// digest of it are the changed file's
void Reseal(const fs::path& folder, const std::string& relative) {
    json manifest = json::parse(ReadAll(folder / "manifest.json"));
    std::string digest, error;
    Sha256File(folder / relative, digest, error);
    for (auto& payload : manifest.at("payloads")) {
        if (payload.at("relative_path").get<std::string>() != relative) continue;
        payload["byte_size"] = static_cast<uint64_t>(fs::file_size(folder / relative));
        payload["sha256"] = digest;
    }
    WriteAll(folder / "manifest.json", manifest.dump(2));
}

// A file taken away while this lives
struct Away {
    fs::path path, kept;
    explicit Away(const fs::path& file) : path(file), kept(file.string() + ".away") { fs::rename(path, kept); }
    ~Away() { fs::rename(kept, path); }
};

bool LinksWork(const fs::path& folder) {
    std::error_code ec;
    fs::create_directories(folder, ec);
    WriteAll(folder / "a", "x");
    fs::create_hard_link(folder / "a", folder / "b", ec);
    const bool works = !ec;
    fs::remove(folder / "a", ec);
    fs::remove(folder / "b", ec);
    return works;
}
bool links_work = false;

// One file under two names where the file system can; the same bytes where it cannot
bool Shared(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return links_work ? fs::equivalent(a, b, ec) && !ec : ReadAll(a) == ReadAll(b);
}

template <class T>
bool SameBits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
template <class T>
bool SameBits(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// ---------------------------------------------------------------- what a run is made of

RLTrainingConfiguration Config(RLAlgorithm algorithm) {
    RLTrainingConfiguration c;
    c.algorithm = algorithm;
    c.environment_key = "test:Reach";
    c.environment_settings = {{"reach", "0.5"}};
    c.copies = 3;
    c.environment.id = c.environment.name = "Reach";
    c.environment.observation = {{"State", 2}};
    c.environment.actions.resize(1);
    if (algorithm == RLAlgorithm::DQN) {
        c.environment.actions[0].choices = 3;
    } else {
        c.environment.actions[0].low = -1.0f;
        c.environment.actions[0].high = 1.0f;
    }
    c.environment.max_episode_steps = 15;
    c.environment.reward_terms = {{"distance", ""}, {"push", ""}};
    c.environment.endings = {"on target"};
    c.observation_size = 2;
    c.policy_outputs = algorithm == RLAlgorithm::DQN ? 3 : 1;
    const auto layer = [](gui::NodeType type, const char* name, std::map<std::string, std::string> parameters) {
        CompiledLayer l;
        l.type = type;
        l.name = name;
        l.parameters = std::move(parameters);
        return l;
    };
    const std::vector<CompiledLayer> body = {layer(gui::NodeType::Dense, "Dense", {{"units", "16"}}),
                                             layer(gui::NodeType::ReLU, "ReLU", {}),
                                             layer(gui::NodeType::Dense, "Out", {{"units", "1"}})};
    if (algorithm == RLAlgorithm::PPO) {
        c.policy_layers = body;
        c.value_layers = body;
    } else if (algorithm == RLAlgorithm::DQN) {
        c.q_layers = body;
    } else {
        c.policy_layers = body;
        c.q_layers = body;
    }
    return c;
}

rl::PolicySnapshot Snapshot(float fill) {
    rl::PolicySnapshot s;
    const auto add = [&s](const std::string& name, const std::vector<int64_t>& shape, float value) {
        size_t n = 1;
        for (const int64_t d : shape) n *= static_cast<size_t>(d);
        const std::vector<float> values(n, value);
        std::vector<uint8_t> bytes(n * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        s.weights[name] = std::move(bytes);
        s.shapes[name] = shape;
        s.dtypes[name] = TensorDType::Float32;
        s.parameters += static_cast<int64_t>(n);
        if (shape.size() == 2) ++s.layers;
    };
    add("policy.layer0.weight", {16, 2}, fill);
    add("policy.layer0.bias", {16}, fill + 1.0f);
    add("value.layer0.weight", {16, 2}, fill + 2.0f);
    add("log_std", {1}, fill + 3.0f);
    s.networks = {"policy", "value"};
    s.tensors = {"log_std"};
    return s;
}

// Numbers that are awkward to write as text
rl::RunProgress Progress(int64_t steps, bool copies) {
    rl::RunProgress p;
    p.timesteps = steps;
    p.updates = static_cast<int>(steps / 10);
    p.episodes = 7;
    p.random = 0xFEDCBA9876543210ull;  // above 2^63
    p.recent = {{-3.1415927f, 15},
                {0.1f, 3},
                {std::numeric_limits<float>::infinity(), 1},
                {std::numeric_limits<float>::quiet_NaN(), 2},
                {-0.0f, 4}};
    rl::EpisodeTermLog::Episode episode;
    episode.terms = {-1.5f, 1e-30f};
    episode.ending = 0;
    p.recent_terms.push_back(episode);
    episode.terms = {0.3f, -std::numeric_limits<float>::infinity()};
    episode.ending = -1;
    p.recent_terms.push_back(episode);
    p.return_stats.mean = {0.1};
    p.return_stats.var = {1.0 / 3.0};
    p.return_stats.count = 12345.0001;
    p.gradient_steps = 123456789012ll;
    p.vector_steps = steps / 3;
    p.last_report = steps - 2;
    p.next_gradient_step = 2;
    p.learner.updates = 5;
    p.learner.target_updates = 2;
    p.learner.exploration_rate = 0.05f;
    if (copies) {
        rl::CopiesProgress c;
        c.environment = {1, 2, 3, 255, 0};
        c.observations = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f};
        c.raw_observations = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        c.episode_returns = {-1.25, 0.1, 1e300};
        c.episode_lengths = {3, 0, 14};
        c.discounted_returns = {0.7, -0.7, 0.0};
        c.term_sums = {-1.0, -0.25, 0.0, 0.1, 5.0, -5.0};
        p.copies = std::move(c);
    }
    return p;
}

bool SameProgress(const rl::RunProgress& a, const rl::RunProgress& b) {
    if (a.timesteps != b.timesteps || a.updates != b.updates || a.episodes != b.episodes || a.random != b.random ||
        a.gradient_steps != b.gradient_steps || a.vector_steps != b.vector_steps || a.last_report != b.last_report ||
        a.next_gradient_step != b.next_gradient_step || a.learner.updates != b.learner.updates ||
        a.learner.target_updates != b.learner.target_updates ||
        !SameBits(a.learner.exploration_rate, b.learner.exploration_rate))
        return false;
    if (a.recent.size() != b.recent.size() || a.recent_terms.size() != b.recent_terms.size()) return false;
    for (size_t i = 0; i < a.recent.size(); ++i)
        if (!SameBits(a.recent[i].first, b.recent[i].first) || a.recent[i].second != b.recent[i].second) return false;
    for (size_t i = 0; i < a.recent_terms.size(); ++i)
        if (!SameBits(a.recent_terms[i].terms, b.recent_terms[i].terms) ||
            a.recent_terms[i].ending != b.recent_terms[i].ending)
            return false;
    if (!SameBits(a.return_stats.mean, b.return_stats.mean) || !SameBits(a.return_stats.var, b.return_stats.var) ||
        !SameBits(a.return_stats.count, b.return_stats.count))
        return false;
    if (a.copies.has_value() != b.copies.has_value()) return false;
    if (!a.copies) return true;
    const rl::CopiesProgress& x = *a.copies;
    const rl::CopiesProgress& y = *b.copies;
    return x.environment == y.environment && SameBits(x.observations, y.observations) &&
           SameBits(x.raw_observations, y.raw_observations) && SameBits(x.episode_returns, y.episode_returns) &&
           x.episode_lengths == y.episode_lengths && SameBits(x.discounted_returns, y.discounted_returns) &&
           SameBits(x.term_sums, y.term_sums);
}

constexpr int64_t kCapacity = 10;  // of the replay buffer
constexpr size_t kWidth = 7;       // observation 2, action 1, reward, next observation 2, done

// Transitions [first, first + count) of a run, each row its own numbers
std::vector<float> Rows(int64_t first, int64_t count) {
    std::vector<float> rows;
    for (int64_t t = first; t < first + count; ++t) {
        const float n = static_cast<float>(t);
        rows.insert(rows.end(), {n + 0.1f, n + 0.2f, n + 0.3f, n + 0.4f, n + 0.5f, n + 0.6f, t % 3 == 0 ? 1.0f : 0.0f});
    }
    return rows;
}

// What the thread that trains hands over at `steps`. replay_from: the buffer's
// transitions from there on (as the trainer takes them: after the last saved
// one, and not before the oldest the buffer holds); below 0: no replay buffer.
std::unique_ptr<rl::RunCheckpointContents> Contents(int64_t steps, int64_t replay_from, bool copies = false,
                                                    std::shared_ptr<const rl::BestPolicy> best = nullptr) {
    auto contents = std::make_unique<rl::RunCheckpointContents>();
    contents->policy = Snapshot(static_cast<float>(steps));
    contents->mean_return = -12.5f;
    contents->progress = Progress(steps, copies);
    contents->best = std::move(best);
    contents->seconds = 61.5;
    contents->why = "timed";
    if (replay_from >= 0) {
        contents->reports.resize(2);
        for (int i = 0; i < 2; ++i) contents->reports[static_cast<size_t>(i)].report = i + 1;
        contents->replay_capacity = kCapacity;
        contents->replay_width = kWidth;
        contents->replay_first = replay_from;
        contents->replay_rows = Rows(replay_from, steps - replay_from);
    } else {
        contents->updates.resize(5);  // the run so far: its updates 1 to 5
        for (int i = 0; i < 5; ++i) contents->updates[static_cast<size_t>(i)].update = i + 1;
    }
    return contents;
}

std::shared_ptr<const rl::BestPolicy> Best(int update, float mean_return) {
    auto best = std::make_shared<rl::BestPolicy>();
    best->snapshot = Snapshot(100.0f + static_cast<float>(update));
    best->update = update;
    best->steps = update * 10;
    best->mean_return = mean_return;
    return best;
}

rl::CheckpointedRun Run(const fs::path& root, const std::string& id, RLAlgorithm algorithm) {
    rl::CheckpointedRun run;
    run.folder = root / id;
    run.run_id = id;
    run.config = std::make_shared<const RLTrainingConfiguration>(Config(algorithm));
    run.graph_json = R"({"nodes":[{"id":1,"type":0}],"links":[]})";
    return run;
}

// The buffer a run that goes on from `folder` starts with: the transitions it
// holds, oldest first. Empty with the reason when it cannot be filled.
std::vector<float> Refilled(const fs::path& folder, std::string& error, int64_t capacity = kCapacity) {
    rl::OpenedRunCheckpoint opened;
    if (!rl::OpenRunCheckpoint(folder, opened, error)) return {};
    rl::ReplayBuffer buffer(capacity, 2, 1, "SAC");
    if (!rl::FillReplay(opened, buffer, error)) return {};
    if (buffer.Added() != opened.progress.timesteps) {
        error = "the buffer counts " + std::to_string(buffer.Added()) + " steps";
        return {};
    }
    return buffer.Size() > 0 ? buffer.Read(buffer.Added() - buffer.Size(), buffer.Size()) : std::vector<float>{};
}

// The updates a policy file's run holds; -1 when the file cannot be read
int UpdatesIn(const fs::path& file) {
    formats::CyxModelFormat format;
    std::string text;
    if (!format.ExtractRLPolicy(file.string(), text)) return -1;
    const json policy = json::parse(text, nullptr, false);
    return policy.is_object() ? static_cast<int>(policy.value("updates", json::array()).size()) : -1;
}

// ---------------------------------------------------------------- the plan

void CheckPlans() {
    for (const RLAlgorithm algorithm : {RLAlgorithm::PPO, RLAlgorithm::SAC, RLAlgorithm::TD3, RLAlgorithm::DQN}) {
        const std::string name = RLAlgorithmName(algorithm);
        const RLTrainingConfiguration saved = Config(algorithm);
        const std::string plan = rl::RunPlanJson(saved);
        Check(rl::RunPlanDifferences(plan, plan).empty(), name + ": a plan does not differ from itself");

        // A run saved before a setting existed lacks it: it goes on with a graph that leaves the setting at its
        // default, whichever setting it is, and the one it lacks is named when the graph changed it
        const json settings = json::parse(plan).value("settings", json::object());
        Check(settings.contains("rate_schedule") && settings.contains("final_rate"), name + ": the rate's schedule is in the plan");
        for (const auto& [key, value] : settings.items()) {
            json before = json::parse(plan);
            before["settings"].erase(key);
            Check(rl::RunPlanDifferences(before.dump(), plan).empty() && rl::RunPlanDifferences(plan, before.dump()).empty(),
                  name + ": a plan without " + key + " has its default");
        }
        RLTrainingConfiguration linear = saved;
        linear.ppo.rate_schedule = linear.sac.rate_schedule = linear.td3.rate_schedule = linear.dqn.rate_schedule =
            rl::RateSchedule::Linear;
        linear.ppo.final_rate = linear.sac.final_rate = linear.td3.final_rate = linear.dqn.final_rate = 0.00001f;
        json before_schedules = json::parse(plan);
        before_schedules["settings"].erase("rate_schedule");
        before_schedules["settings"].erase("final_rate");
        auto changed = rl::RunPlanDifferences(before_schedules.dump(), rl::RunPlanJson(linear));
        Check(changed.size() == 2 && changed[0] == name + " final_rate: 0.0 in the saved run, 1e-05 now" &&
                  changed[1] == name + " rate_schedule: 'constant' in the saved run, 'linear' now",
              name + ": a run saved before the schedules does not go on with one: " +
                  (changed.empty() ? std::string("nothing") : changed.back()));
        linear.ppo.final_rate = linear.sac.final_rate = linear.td3.final_rate = linear.dqn.final_rate = 0.0f;
        changed = rl::RunPlanDifferences(rl::RunPlanJson(linear), plan);
        Check(changed.size() == 1 && changed[0] == name + " rate_schedule: 'linear' in the saved run, 'constant' now",
              name + ": a run with a linear rate does not go on with a constant one: " +
                  (changed.empty() ? std::string("nothing") : changed[0]));
        // A setting no default is known of (a later Engine's) stays a difference
        json later = json::parse(plan);
        later["settings"]["not_known_here"] = 1;
        changed = rl::RunPlanDifferences(later.dump(), plan);
        Check(changed.size() == 1 && changed[0] == name + " not_known_here: 1 in the saved run, nothing now",
              name + ": a setting not known here is a difference: " + (changed.empty() ? std::string("nothing") : changed[0]));

        if (algorithm == RLAlgorithm::TD3) {
            auto ramp = saved;
            ramp.td3.actor_warmup_updates = 64;
            const auto enabled = rl::RunPlanJson(ramp);
            Check(rl::RunPlanDifferences(enabled, enabled).empty() &&
                      !rl::RunPlanDifferences(plan, enabled).empty() &&
                      !rl::RunPlanDifferences(enabled, plan).empty(), "TD3 keeps the same schedule across resume");
        }

        // What a run that goes on may change
        RLTrainingConfiguration longer = saved;
        longer.ppo.total_timesteps *= 2;
        longer.sac.total_timesteps *= 2;
        longer.td3.total_timesteps *= 2;
        longer.dqn.total_timesteps *= 2;
        longer.ppo.target_return = longer.sac.target_return = longer.td3.target_return = longer.dqn.target_return = 123.0f;
        longer.sac.report_every = longer.td3.report_every = longer.dqn.report_every = 777;
        Check(rl::RunPlanDifferences(plan, rl::RunPlanJson(longer)).empty(),
              name + ": more steps, another return to stop at and another report interval are no difference");

        // A node that was only renamed is the same layer
        RLTrainingConfiguration renamed = saved;
        for (auto* layers : {&renamed.policy_layers, &renamed.value_layers, &renamed.q_layers})
            for (auto& layer : *layers) layer.name += " (2)";
        Check(rl::RunPlanDifferences(plan, rl::RunPlanJson(renamed)).empty(), name + ": a renamed node is the same layer");

        RLTrainingConfiguration other = saved;
        other.ppo.batch_size = saved.ppo.batch_size * 2;
        other.sac.batch_size = saved.sac.batch_size * 2;
        other.td3.batch_size = saved.td3.batch_size * 2;
        other.dqn.batch_size = saved.dqn.batch_size * 2;
        auto lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 1 && Has(lines[0], name + " batch_size: ") && Has(lines[0], " in the saved run, ") &&
                  Has(lines[0], " now"),
              name + ": another batch size is named: " + (lines.empty() ? std::string("nothing") : lines[0]));

        other = saved;
        other.copies = 5;
        other.environment_settings["reach"] = "0.75";
        lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 2 && Has(lines[0], "the environment's copies: 3 in the saved run, 5 now") &&
                  Has(lines[1], "the environment's settings reach: '0.5' in the saved run, '0.75' now"),
              name + ": other copies and another setting of the environment are named");

        other = saved;
        other.environment.actions[0].choices = saved.environment.actions[0].choices + 2;
        other.environment.reward_terms.push_back({"speed", ""});
        lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 2 && Has(lines[0], "the environment's actions") && Has(lines[1], "the environment's reward_terms"),
              name + ": an environment with other actions or reward terms is named");

        // The networks, layer by layer
        const char* network = algorithm == RLAlgorithm::DQN ? "the Q network" : "the policy network";
        const auto layers_of = [](RLTrainingConfiguration& c) -> std::vector<CompiledLayer>& {
            return c.algorithm == RLAlgorithm::DQN ? c.q_layers : c.policy_layers;
        };
        other = saved;
        layers_of(other)[0].parameters["units"] = "32";
        lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 1 &&
                  lines[0] == std::string(network) + "'s layer 1 units: '16' in the saved run, '32' now",
              name + ": a layer of another size is named: " + (lines.empty() ? std::string("nothing") : lines[0]));
        other = saved;
        layers_of(other)[1].type = gui::NodeType::Dropout;
        layers_of(other)[1].name = "Dropout";
        lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 1 && lines[0] == std::string(network) + "'s layer 2: 'ReLU' in the saved run, 'Dropout' now",
              name + ": a layer of another kind is named: " + (lines.empty() ? std::string("nothing") : lines[0]));
        other = saved;
        layers_of(other).push_back(layers_of(other)[1]);
        lines = rl::RunPlanDifferences(plan, rl::RunPlanJson(other));
        Check(lines.size() == 1 && lines[0] == std::string(network) + "'s layers: 3 in the saved run, 4 now",
              name + ": one layer more is named: " + (lines.empty() ? std::string("nothing") : lines[0]));
    }

    // A float is shown as it was typed
    RLTrainingConfiguration saved = Config(RLAlgorithm::PPO), now = saved;
    saved.ppo.learning_rate = 0.0003f;
    now.ppo.learning_rate = 0.0005f;
    auto lines = rl::RunPlanDifferences(rl::RunPlanJson(saved), rl::RunPlanJson(now));
    Check(lines.size() == 1 && lines[0] == "PPO learning_rate: 0.0003 in the saved run, 0.0005 now",
          "a setting's number is shown as it was typed: " + (lines.empty() ? std::string("nothing") : lines[0]));
    // A loss setting is one of the learner's
    now = saved;
    now.ppo.loss.clip_range = saved.ppo.loss.clip_range * 2.0f;
    lines = rl::RunPlanDifferences(rl::RunPlanJson(saved), rl::RunPlanJson(now));
    Check(lines.size() == 1 && Has(lines[0], "PPO clip_range: "), "PPO's clip range is one of its settings");

    lines = rl::RunPlanDifferences(rl::RunPlanJson(Config(RLAlgorithm::PPO)), rl::RunPlanJson(Config(RLAlgorithm::SAC)));
    Check(lines.size() == 1 && lines[0] == "the learner: 'PPO' in the saved run, 'SAC' now",
          "another learner is one difference, not every setting of it");
    lines = rl::RunPlanDifferences("not a plan", rl::RunPlanJson(saved));
    Check(lines.size() == 1 && lines[0] == "the saved run's plan cannot be read", "a plan that cannot be read is said");
}

// ---------------------------------------------------------------- one checkpoint, and what refuses it

void CheckPpo(const fs::path& root) {
    const rl::CheckpointedRun run = Run(root, "ppo-1", RLAlgorithm::PPO);
    std::string error;
    rl::RunCheckpointIndex first, second, third;
    Check(rl::WriteRunCheckpoint(run, *Contents(40, -1, true, Best(3, -20.0f)), nullptr, first, error),
          "PPO: a checkpoint is written", error);
    const fs::path folder = run.folder / "steps-0000000040";
    Check(first.folder == folder && rl::RunCheckpointName(40) == "steps-0000000040", "it is named by the run's steps");
    for (const char* file : {"manifest.json", "model/policy.cyxmodel", "best/policy.cyxmodel", "rl_runtime.json",
                             "copies.bin", "graph.cyxgraph"})
        Check(fs::is_regular_file(folder / file), std::string("it holds ") + file);
    Check(!fs::exists(folder / "replay"), "PPO has no replay buffer to save");
    // The graph it holds is the run's own, as saved: what a run that goes on from the folder alone reads
    Check(rl::RunCheckpointGraphFile(folder) == folder / "graph.cyxgraph" &&
              ReadAll(rl::RunCheckpointGraphFile(folder)) == run.graph_json,
          "its graph file holds the run's graph as saved");
    Check(UpdatesIn(folder / "model/policy.cyxmodel") == 5 && UpdatesIn(folder / "best/policy.cyxmodel") == 3,
          "the policy's file holds the run so far, the best policy's the run up to it");

    // The manifest is the supervised checkpoints' own
    const auto manifest = LoadCheckpointManifestV2(folder, error);
    Check(manifest.has_value(), "its manifest is a checkpoint manifest", error);
    if (manifest) {
        std::map<std::string, int> kinds, required;
        for (const auto& payload : manifest->payloads) {
            ++kinds[ToString(payload.kind)];
            required[payload.relative_path] = payload.required ? 1 : 0;
        }
        Check(kinds["model_parameters"] == 2 && kinds["rl_run_state"] == 1 && kinds["environment_state"] == 1 &&
                  kinds["graph_snapshot"] == 1 && manifest->payloads.size() == 5,
              "the manifest lists each file by its kind");
        Check(required["model/policy.cyxmodel"] == 1 && required["best/policy.cyxmodel"] == 0,
              "a run can go on without its best policy, not without its policy");
        Check(manifest->kind == "resume" && manifest->run_id == "ppo-1" && manifest->checkpoint_id == "ppo-1-steps-0000000040" &&
                  manifest->parent_checkpoint_id.empty() && manifest->completed_epoch == 4 && manifest->rng_state_present,
              "the manifest names the run and where it is");
    }

    auto listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1, "the run's folder lists it");
    if (listed.size() == 1) {
        const auto& info = listed[0];
        Check(info.folder == folder && info.run_id == "ppo-1" && info.learner == "PPO" && info.environment == "Reach" &&
                  info.environment_key == run.config->environment_key &&
                  info.steps == 40 && info.update == 4 && info.same_copies && info.best_update == 3 &&
                  info.best_steps == 30 && info.learning_starts == 0 &&
                  info.best_mean_return == -20.0f && info.mean_return == -12.5f && info.seconds == 61.5 &&
                  info.total_steps == run.config->ppo.total_timesteps && !info.saved_utc.empty() &&
                  !info.engine_version.empty() && !info.backend_version.empty() && info.copies == run.config->copies &&
                  info.copies > 0 &&
                  info.steps_per_update == static_cast<int64_t>(run.config->ppo.n_steps) * run.config->copies,
              "the list says what the checkpoint is, with the run's copies and the steps of one update");
        Check(rl::RunPlanDifferences(info.plan_json, rl::RunPlanJson(*run.config)).empty(), "and holds the run's plan");
        Check(info.ended.empty(), "a run folder that does not say how it ended was cut off");
    }
    const std::string at = rl::MarkRunEnded(run.folder, "stopped", "by the user");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(!at.empty() && listed.size() == 1 && listed[0].ended == "stopped" && listed[0].ended_message == "by the user" &&
              listed[0].kept.empty(),
          "a run that ended says how, and what it said");
    // Which of its two policies it kept is noted into that end, and only into that one
    rl::NoteRunKept(run.folder, at, "best");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1 && listed[0].ended == "stopped" && listed[0].kept == "best", "and which policy it kept");
    rl::NoteRunKept(run.folder, "2001-01-01T00:00:00Z", "last");
    rl::NoteRunKept(run.folder, "", "last");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1 && listed[0].kept == "best", "a note for another end of the run is left out");
    rl::NoteRunKept(run.folder, at, "last");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1 && listed[0].kept == "last" && listed[0].ended == "stopped", "the choice can change");
    rl::ClearRunEnded(run.folder);
    rl::NoteRunKept(run.folder, at, "best");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1 && listed[0].ended.empty() && listed[0].ended_message.empty() && listed[0].kept.empty() &&
              !fs::exists(run.folder / "ended.json"),
          "and no longer when it goes on: a note that comes late makes no end");
    Check(rl::RunCheckpointPolicyFile(folder) == folder / "model/policy.cyxmodel" &&
              rl::RunCheckpointPolicyFile(folder, true) == folder / "best/policy.cyxmodel",
          "the checkpoint's policy files have names");

    rl::OpenedRunCheckpoint opened;
    Check(rl::OpenRunCheckpoint(folder, opened, error), "the checkpoint opens", error);
    Check(SameProgress(opened.progress, Progress(40, true)), "every number of the run's progress comes back as it was");
    Check(opened.policy_file == folder / "model/policy.cyxmodel" && opened.best_policy_file == folder / "best/policy.cyxmodel" &&
              opened.replay_width == 0 && opened.index.folder == folder && opened.index.best_update == 3,
          "it names its policy and its best policy");
    {
        rl::ReplayBuffer buffer(kCapacity, 2, 1, "SAC");
        Check(!rl::FillReplay(opened, buffer, error) && error == "the checkpoint holds no replay buffer",
              "a checkpoint without a replay buffer fills none");
    }

    // The best policy is written once while it stays the best
    Check(rl::WriteRunCheckpoint(run, *Contents(80, -1, false, Best(3, -20.0f)), &first, second, error),
          "PPO: the next checkpoint is written", error);
    const fs::path next = run.folder / "steps-0000000080";
    Check(Shared(folder / "best/policy.cyxmodel", next / "best/policy.cyxmodel") && second.best_sha256 == first.best_sha256 &&
              second.best_update == 3,
          "the best policy that did not change is the same file in the next checkpoint");
    Check(rl::OpenRunCheckpoint(next, opened, error) && !opened.info.same_copies && !opened.progress.copies &&
              !fs::exists(next / "copies.bin") && SameProgress(opened.progress, Progress(80, false)),
          "a checkpoint without the environment's copies says so", error);
    const auto second_manifest = LoadCheckpointManifestV2(next, error);
    Check(second_manifest && second_manifest->parent_checkpoint_id == "ppo-1-steps-0000000040",
          "a checkpoint names the one before it");
    Check(rl::WriteRunCheckpoint(run, *Contents(120, -1, true, Best(11, -9.0f)), &second, third, error),
          "PPO: a third checkpoint is written", error);
    const fs::path last = run.folder / "steps-0000000120";
    Check(third.best_update == 11 && third.best_sha256 != second.best_sha256 &&
              (!links_work || !fs::equivalent(next / "best/policy.cyxmodel", last / "best/policy.cyxmodel")),
          "a new best policy is a new file");
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 3 && listed[0].steps == 120 && listed[1].steps == 80 && listed[2].steps == 40,
          "the newest checkpoint is listed first");

    // The same steps again
    rl::RunCheckpointIndex again;
    Check(rl::WriteRunCheckpoint(run, *Contents(120, -1, true, Best(11, -9.0f)), &third, again, error) &&
              again.folder == last && again.best_sha256 == third.best_sha256,
          "a run that trained nothing since its last checkpoint keeps that one", error);
    Check(!rl::WriteRunCheckpoint(run, *Contents(120, -1, true, Best(11, -9.0f)), &second, again, error) &&
              Has(error, "a checkpoint of step 120 is there already") && fs::is_regular_file(last / "manifest.json"),
          "a checkpoint of steps that another one holds is refused, and that one stays");

    // A file that is missing, or has one byte changed, is named
    if (const auto files = LoadCheckpointManifestV2(last, error)) {
        for (const auto& payload : files->payloads) {
            const fs::path file = last / payload.relative_path;
            const bool needed = payload.required;
            {
                const OneByteChanged changed(file);
                const bool opens = rl::OpenRunCheckpoint(last, opened, error);
                if (needed)
                    Check(!opens && error == payload.relative_path + " is not the file the checkpoint was written with",
                          "one byte changed in " + payload.relative_path + " is refused by its name", error);
                else
                    Check(opens && opened.best_policy_file.empty() && opened.index.best_update == 0 &&
                              opened.info.best_update == 0,
                          "a changed " + payload.relative_path + " is left out, and the run can go on", error);
            }
            {
                const Away away(file);
                const bool opens = rl::OpenRunCheckpoint(last, opened, error);
                if (needed)
                    Check(!opens && error == payload.relative_path + " is missing",
                          "a missing " + payload.relative_path + " is refused by its name", error);
                else
                    Check(opens && opened.best_policy_file.empty(),
                          "a missing " + payload.relative_path + " is left out", error);
            }
        }
        Check(rl::OpenRunCheckpoint(last, opened, error) && opened.best_policy_file == last / "best/policy.cyxmodel",
              "with its files back the checkpoint opens again", error);
    } else {
        Check(false, "the third checkpoint has a manifest", error);
    }

    // What a newer CyxWiz wrote, and a folder whose state is something else's
    {
        const fs::path runtime = last / "rl_runtime.json";
        const std::string before = ReadAll(runtime), manifest_before = ReadAll(last / "manifest.json");
        json newer = json::parse(before);
        newer["format_version"] = newer.at("format_version").get<int>() + 1;
        WriteAll(runtime, newer.dump(2));
        Reseal(last, "rl_runtime.json");
        Check(!rl::OpenRunCheckpoint(last, opened, error) && error == "the checkpoint was written by a newer CyxWiz",
              "a checkpoint of a newer format is refused as such", error);
        Check(rl::ListRunCheckpoints(run.folder).size() == 2, "and is not listed");
        WriteAll(runtime, R"({"format": "something else"})");
        Reseal(last, "rl_runtime.json");
        Check(!rl::OpenRunCheckpoint(last, opened, error) && error == "rl_runtime.json is not a training run's state",
              "a state that is not a training run's is refused as such", error);
        WriteAll(runtime, before);
        WriteAll(last / "manifest.json", manifest_before);
        Check(rl::OpenRunCheckpoint(last, opened, error) && rl::ListRunCheckpoints(run.folder).size() == 3,
              "with its own state back the checkpoint opens and is listed", error);
    }

    // A run that was killed while it wrote: the folder has no manifest
    {
        const Away no_manifest(last / "manifest.json");
        listed = rl::ListRunCheckpoints(run.folder);
        Check(listed.size() == 2 && listed[0].steps == 80, "a folder without its manifest is no checkpoint");
        Check(!rl::OpenRunCheckpoint(last, opened, error), "and does not open");
        Check(rl::OpenRunCheckpoint(next, opened, error), "the checkpoint before it is whole", error);
    }
    const fs::path cut = run.folder / "steps-0000000160";
    fs::create_directories(cut / "model");
    WriteAll(cut / "model/policy.cyxmodel", "half a file");
    rl::KeepNewestRunCheckpoints(run.folder, 5, cut);
    Check(fs::exists(cut), "the folder being written is left alone");
    Check(rl::WriteRunCheckpoint(run, *Contents(160, -1), &third, again, error) && again.folder == cut &&
              rl::OpenRunCheckpoint(cut, opened, error),
          "what a killed run left of a checkpoint is written over", error);
    fs::remove(cut / "manifest.json");
    rl::KeepNewestRunCheckpoints(run.folder, 2);
    listed = rl::ListRunCheckpoints(run.folder);
    Check(!fs::exists(cut) && listed.size() == 2 && listed[0].steps == 120 && listed[1].steps == 80 && !fs::exists(folder),
          "pruning keeps the newest checkpoints and removes what a killed run left");

    // A run that goes on from an earlier checkpoint sets the later ones aside
    Check(rl::SetAsideLaterRunCheckpoints(next, error), "the later checkpoints are set aside", error);
    listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 1 && listed[0].steps == 80 && fs::is_regular_file(run.folder / "older-steps-0000000120" / "manifest.json"),
          "they keep their files under another name");
    rl::KeepNewestRunCheckpoints(run.folder, 1);
    Check(fs::is_regular_file(run.folder / "older-steps-0000000120" / "manifest.json"), "and are never pruned");
    Check(!rl::SetAsideLaterRunCheckpoints(run.folder / "somewhere", error) && Has(error, "is not a training run's checkpoint"),
          "a folder that is no checkpoint sets nothing aside");
}

// ---------------------------------------------------------------- the replay buffer over several checkpoints

void CheckOversizedReplayDraw() {
    const auto largest = std::numeric_limits<size_t>::max();
    Check(rl::ReplayBuffer::BytesFor(3, largest, 1) == std::numeric_limits<uint64_t>::max() &&
              rl::ReplayBuffer::BytesFor(std::numeric_limits<int64_t>::max(), 2, 1) == std::numeric_limits<uint64_t>::max(),
          "replay size estimates saturate on row and capacity overflow");
    bool oversized = false;
    try { rl::ReplayBuffer too_wide(3, largest, 1, "SAC"); } catch (const std::overflow_error&) { oversized = true; }
    Check(oversized, "reject oversized rows before allocating");
    rl::ReplayBuffer buffer(3, 1, 1, "SAC");
    const float values[] = {0, 1, 2, 3, 4, 5};
    const uint8_t done[] = {0, 1, 0, 1, 0, 1};
    buffer.Add(values, values, values, values, done, 1);
    buffer.Add(values + 1, values + 1, values + 1, values + 1, done + 1, 5);
    const std::vector<float> expected{3, 3, 3, 3, 1, 4, 4, 4, 4, 0, 5, 5, 5, 5, 1};
    Check(buffer.Added() == 6 && buffer.Size() == 3 && buffer.Read(3, 3) == expected,
          "copies beyond capacity advance every step and retain only the newest rows");
    const auto limit = std::numeric_limits<int64_t>::max();
    bool rejected = false;
    rl::ReplayBuffer restored(3, 1, 1, "SAC");
    try { restored.Write(limit, expected.data(), 1); } catch (const std::invalid_argument&) { rejected = true; }
    Check(rejected && restored.Added() == 0, "refuse a saved range whose end overflows");
    if (rejected) {
        restored.Write(limit - 1, expected.data(), 1);
        rejected = false;
        try { restored.Read(limit, 1); } catch (const std::out_of_range&) { rejected = true; }
        Check(rejected, "refuse a read past the last representable transition");
        rejected = false;
        try { restored.Add(values, values, values, values, done, 1); } catch (const std::overflow_error&) { rejected = true; }
        Check(rejected && restored.Added() == limit, "refuse a draw past the step counter limit");
    }
}

void CheckReplay(const fs::path& root) {
    const rl::CheckpointedRun run = Run(root, "sac-1", RLAlgorithm::SAC);
    std::string error;
    // Steps 6, 9, 15, 27 with a buffer of 10: the first segment is still needed at
    // 15 (the buffer holds 5 to 14), and nothing of the first three at 27 (17 to 26)
    struct Step {
        int64_t steps, from;
        size_t segments;
    };
    const Step steps[] = {{6, 0, 1}, {9, 6, 2}, {15, 9, 3}, {27, 17, 1}};
    std::vector<rl::RunCheckpointIndex> written(4);
    for (size_t i = 0; i < 4; ++i) {
        const std::string at = "SAC, step " + std::to_string(steps[i].steps) + ": ";
        Check(rl::WriteRunCheckpoint(run, *Contents(steps[i].steps, steps[i].from), i > 0 ? &written[i - 1] : nullptr,
                                     written[i], error),
              at + "the checkpoint is written", error);
        Check(written[i].replay.size() == steps[i].segments,
              at + "it holds " + std::to_string(steps[i].segments) + " segment(s), not " + std::to_string(written[i].replay.size()));
        const int64_t held_from = std::max<int64_t>(0, steps[i].steps - kCapacity);
        const auto rows = Refilled(written[i].folder, error);
        Check(SameBits(rows, Rows(held_from, steps[i].steps - held_from)),
              at + "the buffer comes back with the transitions it held, in order", error);
    }
    Check(written[0].replay.size() == 1 && written[0].replay[0].file == "replay/rows-000000000000-6.bin" &&
              written[0].replay[0].bytes == 32 + 6 * kWidth * sizeof(float),
          "a segment is named by its first transition and its count");
    {
        const auto listed = rl::ListRunCheckpoints(run.folder);
        Check(!listed.empty() && listed[0].learner == "SAC" && listed[0].copies == run.config->copies &&
                  listed[0].steps_per_update == 0 && listed[0].learning_starts == run.config->sac.learning_starts &&
                  listed[0].learning_starts > 0,
              "a SAC run is listed with its copies and its random steps, and without steps of an update: its reports are "
              "named by their steps");
    }
    if (written[2].replay.size() == 3) {
        Check(Shared(written[0].folder / written[0].replay[0].file, written[2].folder / written[2].replay[0].file) &&
                  Shared(written[1].folder / written[1].replay[1].file, written[2].folder / written[2].replay[1].file),
              "the transitions of earlier checkpoints are the same files in a later one");
        Check(written[2].replay[2].first == 9 && written[2].replay[2].count == 6, "and only the new ones are written");
    }

    // Validate the entire saved range before writing any transitions. The
    // oldest segment alone may extend before the live portion of the ring.
    if (written[2].replay.size() == 3) {
        rl::OpenedRunCheckpoint original;
        Check(rl::OpenRunCheckpoint(written[2].folder, original, error), "multi-segment replay opens", error);
        const auto refuse = [&](const std::string& why, auto alter) {
            auto saved = original;
            alter(saved);
            rl::ReplayBuffer buffer(kCapacity, 2, 1, "SAC");
            Check(!rl::FillReplay(saved, buffer, error) && !error.empty() && buffer.Added() == 0,
                  why + " refused before changing the buffer", error);
        };
        if (original.index.replay.size() == 3) {
            refuse("duplicate segment", [](auto& c) { c.index.replay.push_back(c.index.replay.front()); });
            refuse("missing middle", [](auto& c) { c.index.replay.erase(c.index.replay.begin() + 1); });
            refuse("segment beyond the run", [](auto& c) { --c.progress.timesteps; });
            refuse("invalid byte count", [](auto& c) { ++c.index.replay.back().bytes; });
            refuse("overflowing end", [](auto& c) { c.index.replay.back().count = std::numeric_limits<int64_t>::max(); });
            refuse("negative progress", [](auto& c) { c.progress.timesteps = -1; });
        }
    }

    // Transitions that are missing, or there twice, or do not end where the run is
    rl::RunCheckpointIndex refused;
    Check(!rl::WriteRunCheckpoint(run, *Contents(33, 28), &written[3], refused, error) && Has(error, "are in no checkpoint") &&
              !fs::exists(run.folder / "steps-0000000033"),
          "a gap in the transitions is refused, and no folder stays", error);
    Check(!rl::WriteRunCheckpoint(run, *Contents(33, 26), &written[3], refused, error) &&
              Has(error, "are in the checkpoint before already"),
          "transitions the checkpoint before holds are refused", error);
    {
        auto contents = Contents(33, 27);
        contents->replay_rows.resize(contents->replay_rows.size() - kWidth);
        Check(!rl::WriteRunCheckpoint(run, *contents, &written[3], refused, error) && Has(error, "the run is at step 33"),
              "transitions that do not end where the run is are refused", error);
    }
    Check(!rl::WriteRunCheckpoint(run, *Contents(33, 27), nullptr, refused, error) && Has(error, "are in no checkpoint"),
          "without the checkpoint before, the buffer's older transitions are missed", error);

    // Pruning removes folders, not the transitions a kept checkpoint shares
    rl::KeepNewestRunCheckpoints(run.folder, 2);
    auto listed = rl::ListRunCheckpoints(run.folder);
    Check(listed.size() == 2 && listed[0].steps == 27 && listed[1].steps == 15 && !fs::exists(written[0].folder) &&
              !fs::exists(written[1].folder),
          "the two newest checkpoints are kept");
    Check(SameBits(Refilled(written[2].folder, error), Rows(5, 10)),
          "a kept checkpoint still holds the transitions it shared with removed ones", error);

    // A segment with one byte changed, a buffer of another size, a segment cut short after it was checked
    {
        const OneByteChanged changed(written[2].folder / written[2].replay[1].file);
        Check(Refilled(written[2].folder, error).empty() &&
                  error == written[2].replay[1].file + " is not the file the checkpoint was written with",
              "one byte changed in a replay segment is refused by its name", error);
    }
    Check(Refilled(written[2].folder, error, kCapacity + 1).empty() && Has(error, "the replay buffer holds 11 transitions of 7 numbers") &&
              Has(error, "held 10 of 7"),
          "a buffer of another size is not filled", error);
    {
        rl::OpenedRunCheckpoint opened;
        Check(rl::OpenRunCheckpoint(written[3].folder, opened, error), "the newest checkpoint opens", error);
        const fs::path segment = written[3].folder / written[3].replay[0].file;
        const std::string before = ReadAll(segment);
        WriteAll(segment, before.substr(0, before.size() - 5));
        rl::ReplayBuffer buffer(kCapacity, 2, 1, "SAC");
        Check(!rl::FillReplay(opened, buffer, error) && error == written[3].replay[0].file + " cannot be read",
              "a segment cut short is not read", error);
        WriteAll(segment, before);
    }
}

// ---------------------------------------------------------------- the writer

void CheckWriter(const fs::path& root) {
    const rl::CheckpointedRun run = Run(root, "td3-1", RLAlgorithm::TD3);
    std::string error;
    {
        rl::RunCheckpointWriter writer(run, 2);
        Check(writer.Free() && writer.ReplaySavedUntil() == 0 && writer.Last().folder.empty() && writer.Last().written == 0,
              "a writer starts with nothing written");
        writer.Write(Contents(6, 0));
        writer.Wait();
        auto last = writer.Last();
        Check(writer.Free() && last.error.empty() && last.folder == run.folder / "steps-0000000006" && last.steps == 6 &&
                  last.update == 0 && last.written == 1 && !last.saved_utc.empty() && writer.ReplaySavedUntil() == 6,
              "the writer writes a checkpoint and says so: " + last.error);
        writer.Write(Contents(9, writer.ReplaySavedUntil()));
        writer.Write(Contents(15, 9));  // waits for the one in hand
        writer.Wait();
        last = writer.Last();
        Check(last.error.empty() && last.written == 3 && last.steps == 15 && writer.ReplaySavedUntil() == 15,
              "one checkpoint is written after the other: " + last.error);
        auto listed = rl::ListRunCheckpoints(run.folder);
        Check(listed.size() == 2 && listed[0].steps == 15 && listed[1].steps == 9, "the writer keeps the newest two");
        Check(SameBits(Refilled(run.folder / "steps-0000000015", error), Rows(5, 10)),
              "what the writer wrote fills the buffer", error);

        // A write that fails leaves the checkpoint before, and the next one goes on from it
        writer.Write(Contents(21, 14));
        writer.Wait();
        last = writer.Last();
        Check(Has(last.error, "are in the checkpoint before already") && last.written == 3 && last.steps == 15 &&
                  writer.ReplaySavedUntil() == 15 && !fs::exists(run.folder / "steps-0000000021"),
              "a write that fails is said, and nothing of it stays: " + last.error);
        writer.Write(Contents(21, 15));
        writer.Wait();
        last = writer.Last();
        Check(last.error.empty() && last.written == 4 && writer.ReplaySavedUntil() == 21 &&
                  SameBits(Refilled(run.folder / "steps-0000000021", error), Rows(11, 10)),
              "the next write goes on from the last one that was written", last.error.empty() ? error : last.error);

        // The checkpoint before is gone (removed by hand): one write fails on it, the next holds the whole buffer
        fs::remove_all(run.folder / "steps-0000000021");
        writer.Write(Contents(24, 21));
        writer.Wait();
        last = writer.Last();
        Check(!last.error.empty() && writer.ReplaySavedUntil() == 0,
              "with the checkpoint before gone, the writer asks for the whole buffer: " + last.error);
        writer.Write(Contents(24, 14));
        writer.Wait();
        last = writer.Last();
        Check(last.error.empty() && SameBits(Refilled(run.folder / "steps-0000000024", error), Rows(14, 10)),
              "and writes it", last.error.empty() ? error : last.error);
    }

    // A run that goes on: its writer starts from the checkpoint it opened
    {
        rl::OpenedRunCheckpoint opened;
        Check(rl::OpenRunCheckpoint(run.folder / "steps-0000000024", opened, error), "the last checkpoint opens", error);
        rl::RunCheckpointWriter writer(run, 2);
        writer.StartFrom(opened.index);
        Check(writer.ReplaySavedUntil() == 24, "a writer that goes on knows which transitions are saved");
        writer.Write(Contents(30, 24));
        // The writer ends the write in hand before it goes
    }
    auto listed = rl::ListRunCheckpoints(run.folder);
    Check(!listed.empty() && listed[0].steps == 30, "a writer that is let go finishes its checkpoint first");
    Check(SameBits(Refilled(run.folder / "steps-0000000030", error), Rows(20, 10)),
          "the run that went on holds the transitions of both parts", error);
    const auto manifest = LoadCheckpointManifestV2(run.folder / "steps-0000000030", error);
    Check(manifest && manifest->parent_checkpoint_id == "td3-1-steps-0000000024", "and names the checkpoint it went on from");
}

void CheckRuns(const fs::path& root) {
    // Each run's newest checkpoint with a time of its own: saved within one second they are listed by name
    const auto saved_at = [&root](const char* run, const char* checkpoint, const char* at) {
        const fs::path file = root / run / checkpoint / "manifest.json";
        json manifest = json::parse(ReadAll(file));
        manifest["created_at"] = at;
        WriteAll(file, manifest.dump(2));
    };
    saved_at("ppo-1", "steps-0000000080", "2026-01-01T00:00:03Z");
    saved_at("sac-1", "steps-0000000027", "2026-01-01T00:00:01Z");
    saved_at("td3-1", "steps-0000000030", "2026-01-01T00:00:02Z");
    const auto runs = rl::ListCheckpointedRuns(root);
    std::map<std::string, int64_t> newest;
    for (const auto& run : runs) newest[run.run_id] = run.steps;
    Check(runs.size() == 3 && newest["ppo-1"] == 80 && newest["sac-1"] == 27 && newest["td3-1"] == 30,
          "the checkpoints folder lists each run by its newest checkpoint");
    Check(runs.size() == 3 && runs[0].run_id == "ppo-1" && runs[1].run_id == "td3-1" && runs[2].run_id == "sac-1",
          "the run saved last comes first");
    Check(rl::ListCheckpointedRuns(root / "nowhere").empty() && rl::ListRunCheckpoints(root / "nowhere").empty(),
          "a folder that is not there lists nothing");
}

// Checks that must not throw: what they throw is their failure
template <typename F>
void NoThrow(const std::string& what, F&& checks) {
    try {
        checks();
    } catch (const std::exception& e) {
        Check(false, what + " (it threw: " + e.what() + ")");
    }
}

// Folder names in a script the system's code page may lack, paths in other
// forms and files that hold nonsense: none of them breaks a listing, and each
// is taken or refused as what it is
void CheckOddNamesAndFiles(const fs::path& root) {
    std::string error;
    const fs::path other = root / fs::path(u8"\u8D70\u308B-1"), notes = fs::path(u8"\u7B14\u8BB0");
    NoThrow("a run folder named in another script is written, pruned, listed and opened", [&] {
        rl::CheckpointedRun named = Run(root, "sac-9", RLAlgorithm::SAC);
        named.folder = other;
        {
            rl::RunCheckpointWriter writer(named, 1);
            writer.Write(Contents(6, 0));
            writer.Wait();
            Check(writer.Last().error.empty() && writer.Last().written == 1,
                  "a run folder named in another script takes a checkpoint: " + writer.Last().error);
            fs::create_directories(other / notes);  // a folder of the user's own beside the checkpoints
            writer.Write(Contents(9, 6));
            writer.Wait();
            Check(writer.Last().error.empty() && writer.Last().written == 2 && !fs::exists(other / "steps-0000000006"),
                  "and the checkpoint before goes, with a folder of another name beside it: " + writer.Last().error);
        }
        const auto listed = rl::ListRunCheckpoints(other);
        Check(listed.size() == 1 && listed[0].steps == 9 && listed[0].run_id == "sac-9", "its checkpoint is listed");
        fs::create_directories(root / notes);
        Check(rl::ListCheckpointedRuns(root).size() == 4, "the checkpoints folder lists it beside the other runs");
        Check(SameBits(Refilled(other / "steps-0000000009", error), Rows(0, 9)), "its checkpoint opens and fills the buffer",
              error);
        Check(rl::SetAsideLaterRunCheckpoints(other / "steps-0000000009", error), "and later ones are set aside", error);
        fs::remove_all(root / notes);
    });

    NoThrow("a checkpoint named in another form is the same checkpoint", [&] {
        const fs::path run = root / "td3-1", name = "steps-0000000030";
        Check(!rl::MarkRunEnded(run, "stopped", "Stopped").empty(), "the run is marked as stopped");
        const auto slash = rl::ResumeCandidates(run / name / "");
        Check(slash.size() == 1 && slash[0].folder.filename() == name && fs::equivalent(slash[0].folder.parent_path(), run) &&
                  slash[0].ended == "stopped",
              "a checkpoint named with a separator at its end is found with its run");
        const fs::path before = fs::current_path();
        fs::current_path(run);
        const auto relative = rl::ResumeCandidates(name);
        const auto here = rl::ListRunCheckpoints(".");
        fs::current_path(before);
        Check(relative.size() == 1 && relative[0].folder.is_absolute() && relative[0].folder.filename() == name &&
                  fs::equivalent(relative[0].folder.parent_path(), run) && relative[0].ended == "stopped",
              "one named from inside its run's folder is found with its run");
        Check(!here.empty() && here[0].folder.is_absolute() && here[0].ended == "stopped",
              "and so are the checkpoints of the folder one stands in");
        rl::ClearRunEnded(run);
    });

    NoThrow("a state file that holds nonsense is left out", [&] {
        const fs::path broken = root / "broken-1";
        fs::copy(root / "td3-1", broken, fs::copy_options::recursive);  // it keeps two checkpoints
        const auto whole = rl::ListRunCheckpoints(broken);
        Check(whole.size() >= 2, "the copied run lists its checkpoints");
        if (whole.size() < 2) return;
        const fs::path runtime = whole[0].folder / "rl_runtime.json";
        const std::string good = ReadAll(runtime);
        for (const char* nonsense : {R"({"format": 1})", R"({"format": "cyxwiz.rl_run", "format_version": "1"})", "[1, 2]", "{"}) {
            WriteAll(runtime, nonsense);
            NoThrow(std::string("a state file that holds ") + nonsense, [&] {
                const auto own = rl::ListRunCheckpoints(broken);
                Check(own.size() + 1 == whole.size() && own[0].steps == whole[1].steps,
                      std::string("the run is listed by the checkpoint before, with a state file that holds ") + nonsense);
                bool listed = false;
                for (const auto& run : rl::ListCheckpointedRuns(root))
                    listed = listed || (run.folder.parent_path() == broken && run.steps == whole[1].steps);
                Check(listed, std::string("and so in the checkpoints folder, with ") + nonsense);
                Check(rl::ResumeCandidates(whole[0].folder).empty(), std::string("nothing goes on from ") + nonsense);
                rl::OpenedRunCheckpoint opened;
                Check(!rl::OpenRunCheckpoint(whole[0].folder, opened, error) && !error.empty(),
                      std::string("and the checkpoint does not open, with ") + nonsense);
            });
        }
        WriteAll(runtime, good);
        fs::remove_all(broken);
    });

    NoThrow("a saved plan that holds nonsense differs", [&] {
        const std::string now = rl::RunPlanJson(Config(RLAlgorithm::PPO));
        json no_settings = json::parse(now);
        no_settings.erase("settings");
        Check(!rl::RunPlanDifferences(no_settings.dump(), now).empty(), "a plan without any settings is not one of defaults");
        for (const char* plan : {R"({"learner": 5})", R"({"learner": "PPO", "networks": [1, 2]})",
                                 R"({"learner": "PPO", "settings": 3, "environment": "x", "networks": {"policy": 4}})"}) {
            NoThrow(std::string("the plan ") + plan, [&] {
                Check(!rl::RunPlanDifferences(plan, now).empty(), std::string("a saved plan that holds nonsense differs: ") + plan);
            });
        }
        json odd = json::parse(now);
        const bool layered = odd.contains("networks") && odd["networks"].contains("policy") &&
                             odd["networks"]["policy"].is_array() && !odd["networks"]["policy"].empty();
        Check(layered, "the plan names its policy network's layers");
        if (!layered) return;
        odd["networks"]["policy"][0] = 7;
        NoThrow("a layer that is a number", [&] {
            Check(!rl::RunPlanDifferences(odd.dump(), now).empty(), "a saved layer that is a number differs");
        });
        odd = json::parse(now);
        odd["networks"]["policy"][0]["type"] = "Dense";
        NoThrow("a layer whose type is a word", [&] {
            Check(!rl::RunPlanDifferences(odd.dump(), now).empty(), "a saved layer whose type is a word differs");
        });
    });

    NoThrow("an ending whose message is not UTF-8 is written", [&] {
        const fs::path run = root / "sac-1";
        const std::string at = rl::MarkRunEnded(run, "failed", std::string("the disk said \xE9\xE8 no"));
        const auto listed = rl::ListRunCheckpoints(run);
        Check(!at.empty() && !listed.empty() && listed[0].ended == "failed" && Has(listed[0].ended_message, "the disk said") &&
                  Has(listed[0].ended_message, " no"),
              "an ending whose message is not UTF-8 is written, and read back");
        rl::NoteRunKept(run, at, "best");
        const auto kept = rl::ListRunCheckpoints(run);
        Check(!kept.empty() && kept[0].kept == "best" && kept[0].ended == "failed", "and what the run kept is added to it");
        bool temporary = false;
        for (const auto& entry : fs::directory_iterator(run))
            temporary = temporary || Has(PathText(entry.path().filename()), ".tmp");
        Check(!temporary, "the run's folder holds no temporary file afterwards");
        rl::ClearRunEnded(run);
    });

    // A later checkpoint whose folder cannot be renamed (on Windows: one of its files is open), in a run
    // folder named in a script the code page may lack: the reason, not an exception
    NoThrow("a checkpoint that cannot be set aside gives the reason", [&] {
        rl::CheckpointedRun named = Run(root, "ppo-9", RLAlgorithm::PPO);
        named.folder = root / fs::path(u8"\u8D70\u308B-2");
        {
            rl::RunCheckpointWriter writer(named, 2);
            writer.Write(Contents(40, -1));
            writer.Wait();
            writer.Write(Contents(80, -1));
            writer.Wait();
            Check(writer.Last().error.empty() && fs::exists(named.folder / "steps-0000000040") &&
                      fs::exists(named.folder / "steps-0000000080"),
                  "the run keeps two checkpoints: " + writer.Last().error);
        }
        std::string why;
        bool aside = false;
        {
            std::ifstream held(named.folder / "steps-0000000080" / "manifest.json", std::ios::binary);
            aside = rl::SetAsideLaterRunCheckpoints(named.folder / "steps-0000000040", why);
        }
        // (where an open file does not hold its folder's name, the checkpoint is set aside)
        Check(aside ? fs::exists(named.folder / "older-steps-0000000080")
                    : Has(why, "cannot set ") && Has(why, "steps-0000000080 aside as older-steps-0000000080"),
              "it is set aside, or the reason names it: " + why);
        if (!aside)
            Check(rl::SetAsideLaterRunCheckpoints(named.folder / "steps-0000000040", why) &&
                      fs::exists(named.folder / "older-steps-0000000080"),
                  "once its file is closed it is set aside", why);
    });

    // What a checkpoint's files hold is on the disk before an older checkpoint goes
    WriteAll(root / "flushed", "x");
    Check(core::FlushToDisk(root / "flushed"), "a file's bytes are sent to the disk");
    Check(!core::FlushToDisk(root / "nowhere" / "file"), "a file that is not there is not");
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_rl_checkpoint_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    links_work = LinksWork(root);
    std::printf("hard links in the test folder: %s\n", links_work ? "yes" : "no (files are copied)");
    CheckPlans();
    try {
        CheckPpo(root);
        CheckOversizedReplayDraw();
        CheckReplay(root);
        CheckWriter(root);
        CheckRuns(root);
        CheckOddNamesAndFiles(root);
    } catch (const std::exception& e) {
        Check(false, std::string("no check throws: ") + e.what());
    }
    fs::remove_all(root, ec);
    if (failures == 0) std::printf("test_rl_checkpoint: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
