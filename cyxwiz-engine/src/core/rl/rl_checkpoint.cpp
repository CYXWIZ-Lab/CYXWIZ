#include "rl_checkpoint.h"

#include "../checkpoint_manifest.h"
#include "../exclusive_file.h"
#include "../path_text.h"
#include "../sha256_digest.h"
#include "../training_checkpoint.h"
#include "engine_terms.h"

#include <cyxwiz/cyxwiz.h>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace cyxwiz::rl {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* kPolicyPath = "model/policy.cyxmodel";
constexpr const char* kBestPath = "best/policy.cyxmodel";
constexpr const char* kRuntimePath = "rl_runtime.json";
constexpr const char* kCopiesPath = "copies.bin";
constexpr const char* kGraphPath = "graph.cyxgraph";
constexpr const char* kManifestFile = "manifest.json";
constexpr const char* kEndedFile = "ended.json";
constexpr const char* kLockFile = "run.lock";
constexpr const char* kPrefix = "steps-";
constexpr const char* kRuntimeFormat = "cyxwiz.rl_run";
constexpr int kRuntimeVersion = 1;
constexpr char kReplayMagic[8] = {'C', 'Y', 'X', 'R', 'L', 'R', 'B', '1'};
constexpr char kCopiesMagic[8] = {'C', 'Y', 'X', 'R', 'L', 'C', 'P', '1'};

// A replay segment's file: this header, then count x width floats
struct ReplayHeader {
    char magic[8];
    uint32_t width;
    uint32_t reserved;
    int64_t first;
    int64_t count;
};
static_assert(sizeof(ReplayHeader) == 32);

int64_t ReadCounter(const json& value, const char* field) {
    const auto& number = value.at(field);
    if (!number.is_number_integer() || (number.is_number_unsigned() &&
        number.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) ||
        number.get<int64_t>() < 0)
        throw std::invalid_argument(std::string("invalid checkpoint counter: ") + field);
    return number.get<int64_t>();
}

bool ValidRange(const ReplaySegment& segment) {
    return segment.first >= 0 && segment.count > 0 &&
           segment.count <= std::numeric_limits<int64_t>::max() - segment.first;
}

// Preflight the small index before copying any transitions to a device.
// The first segment can include older rows that fell out of the ring.
bool ValidateReplay(const OpenedRunCheckpoint& checkpoint, std::string& error) {
    const auto steps = checkpoint.progress.timesteps;
    if (steps < 0 || checkpoint.replay_capacity < 1 || !checkpoint.replay_width ||
        checkpoint.replay_width > std::numeric_limits<uint32_t>::max()) {
        error = "invalid replay progress, capacity or width";
        return false;
    }
    const uint64_t row_bytes = checkpoint.replay_width * sizeof(float);
    const auto max_rows = (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - sizeof(ReplayHeader)) / row_bytes;
    int64_t next = std::max<int64_t>(0, steps - checkpoint.replay_capacity);
    bool first = true;
    for (const auto& segment : checkpoint.index.replay) {
        if (!ValidRange(segment) || (first ? segment.first > next : segment.first != next) ||
            segment.first + segment.count <= next || segment.first + segment.count > steps ||
            static_cast<uint64_t>(segment.count) > max_rows ||
            segment.bytes != sizeof(ReplayHeader) + static_cast<uint64_t>(segment.count) * row_bytes) {
            error = "invalid replay range or size for " + segment.file;
            return false;
        }
        next = segment.first + segment.count;
        first = false;
    }
    if (next == steps) return true;
    error = "the replay buffer ends at step " + std::to_string(next) + ", expected " + std::to_string(steps);
    return false;
}
// The binary files (copies.bin, the replay segments) hold numbers as the machine does
static_assert(std::endian::native == std::endian::little);

// ---------------------------------------------------------------- JSON numbers

// JSON has no NaN and no infinity: they are written as words. A float or a
// double written as a number comes back with the same bits.
json Number(double v) {
    if (std::isfinite(v)) return v;
    return std::isnan(v) ? "nan" : v > 0.0 ? "inf" : "-inf";
}

double ReadNumber(const json& j) {
    if (j.is_number()) return j.get<double>();
    const std::string word = j.get<std::string>();
    if (word == "nan") return std::numeric_limits<double>::quiet_NaN();
    if (word == "inf") return std::numeric_limits<double>::infinity();
    if (word == "-inf") return -std::numeric_limits<double>::infinity();
    throw std::runtime_error("'" + word + "' is not a number");
}

template <class T>
json Numbers(const std::vector<T>& values) {
    json out = json::array();
    for (const T v : values) out.push_back(Number(static_cast<double>(v)));
    return out;
}

template <class T>
std::vector<T> ReadNumbers(const json& j) {
    std::vector<T> out;
    out.reserve(j.size());
    for (const auto& v : j) out.push_back(static_cast<T>(ReadNumber(v)));
    return out;
}

// ---------------------------------------------------------------- the plan

// A network's layers as the graph has them: the node's kind and its parameters. The name is the
// node's own, for a message; a renamed node is the same layer.
json LayersJson(const std::vector<CompiledLayer>& layers) {
    json out = json::array();
    for (const auto& layer : layers) {
        json one = {{"type", static_cast<int>(layer.type)}, {"name", layer.name}, {"parameters", layer.parameters}};
        if (!layer.extension_type_id.empty())
            one["parameters"]["extension"] = layer.extension_type_id + " " + layer.extension_version;
        out.push_back(std::move(one));
    }
    return out;
}

// A setting's value in a plan. A float is the shortest decimal that reads back
// as it (0.0003, not 0.00030000001424923539): a difference is shown to the
// user. Plans are only compared with each other, so both sides are made here.
json Shortest(float v) {
    if (!std::isfinite(v)) return Number(v);
    char text[40];
    for (int digits = 1; digits <= 9; ++digits) {
        std::snprintf(text, sizeof(text), "%.*g", digits, static_cast<double>(v));
        if (std::strtof(text, nullptr) == v) break;
    }
    return std::strtod(text, nullptr);
}
template <class T>
json Setting(const T& v) {
    if constexpr (std::is_same_v<T, float>)
        return Shortest(v);
    else if constexpr (std::is_same_v<T, RateSchedule>)
        return RateScheduleName(v);
    else
        return v;
}

// Each learner's settings by name. Every member of its struct is named in the
// binding, so a setting added to the struct does not compile here until it is
// named too; it then goes into `settings` (a run that goes on must have it
// unchanged) or into `may_change`. A setting added later needs nothing for the
// runs saved before it: RunPlanDifferences reads the one they lack as its
// default, which is why a new setting's default is what a run did without it.
#define CYXWIZ_PLAN(name) {#name, Setting(name)}
void LearnerPlan(const RLTrainingConfiguration& config, json& settings, json& may_change) {
    switch (config.algorithm) {
        case RLAlgorithm::PPO: {
            const auto& [total_timesteps, n_steps, batch_size, n_epochs, learning_rate, rate_schedule,
                         final_rate, adam_epsilon, gamma, gae_lambda, max_grad_norm, log_std_init, loss, seed,
                         normalize_observations, normalize_rewards, clip_observations, clip_rewards,
                         target_return] = config.ppo;
            const auto& [clip_range, clip_range_vf, ent_coef, vf_coef, normalize_advantage] = loss;
            settings = {CYXWIZ_PLAN(n_steps),        CYXWIZ_PLAN(batch_size),
                        CYXWIZ_PLAN(n_epochs),       CYXWIZ_PLAN(learning_rate),
                        CYXWIZ_PLAN(rate_schedule),  CYXWIZ_PLAN(final_rate),
                        CYXWIZ_PLAN(adam_epsilon),   CYXWIZ_PLAN(gamma),
                        CYXWIZ_PLAN(gae_lambda),     CYXWIZ_PLAN(max_grad_norm),
                        CYXWIZ_PLAN(log_std_init),   CYXWIZ_PLAN(clip_range),
                        CYXWIZ_PLAN(clip_range_vf),  CYXWIZ_PLAN(ent_coef),
                        CYXWIZ_PLAN(vf_coef),        CYXWIZ_PLAN(normalize_advantage),
                        CYXWIZ_PLAN(seed),           CYXWIZ_PLAN(normalize_observations),
                        CYXWIZ_PLAN(normalize_rewards), CYXWIZ_PLAN(clip_observations),
                        CYXWIZ_PLAN(clip_rewards)};
            may_change = {CYXWIZ_PLAN(total_timesteps), CYXWIZ_PLAN(target_return)};
            return;
        }
        case RLAlgorithm::SAC: {
            const auto& [total_timesteps, buffer_size, learning_starts, batch_size, learning_rate, rate_schedule,
                         final_rate, gamma, tau, train_freq, gradient_steps, target_update_interval,
                         ent_coef_auto, ent_coef, target_entropy_auto, target_entropy, seed,
                         normalize_observations, target_return, report_every] = config.sac;
            settings = {CYXWIZ_PLAN(buffer_size),         CYXWIZ_PLAN(learning_starts),
                        CYXWIZ_PLAN(batch_size),          CYXWIZ_PLAN(learning_rate),
                        CYXWIZ_PLAN(rate_schedule),       CYXWIZ_PLAN(final_rate),
                        CYXWIZ_PLAN(gamma),               CYXWIZ_PLAN(tau),
                        CYXWIZ_PLAN(train_freq),          CYXWIZ_PLAN(gradient_steps),
                        CYXWIZ_PLAN(target_update_interval), CYXWIZ_PLAN(ent_coef_auto),
                        CYXWIZ_PLAN(ent_coef),            CYXWIZ_PLAN(target_entropy_auto),
                        CYXWIZ_PLAN(target_entropy),      CYXWIZ_PLAN(seed),
                        CYXWIZ_PLAN(normalize_observations)};
            may_change = {CYXWIZ_PLAN(total_timesteps), CYXWIZ_PLAN(target_return), CYXWIZ_PLAN(report_every)};
            return;
        }
        case RLAlgorithm::TD3: {
            const auto& [total_timesteps, buffer_size, learning_starts, batch_size, learning_rate, rate_schedule,
                         final_rate, gamma, tau, train_freq, gradient_steps, policy_delay, action_noise,
                         action_noise_std, target_policy_noise, target_noise_clip, seed, normalize_observations,
                         target_return, report_every, actor_warmup_updates] = config.td3;
            settings = {CYXWIZ_PLAN(buffer_size),        CYXWIZ_PLAN(learning_starts),
                        CYXWIZ_PLAN(batch_size),         CYXWIZ_PLAN(learning_rate),
                        CYXWIZ_PLAN(rate_schedule),      CYXWIZ_PLAN(final_rate),
                        CYXWIZ_PLAN(gamma),              CYXWIZ_PLAN(tau),
                        CYXWIZ_PLAN(train_freq),         CYXWIZ_PLAN(gradient_steps),
                        CYXWIZ_PLAN(policy_delay),       CYXWIZ_PLAN(action_noise),
                        CYXWIZ_PLAN(action_noise_std),   CYXWIZ_PLAN(target_policy_noise),
                        CYXWIZ_PLAN(target_noise_clip),  CYXWIZ_PLAN(seed),
                        CYXWIZ_PLAN(normalize_observations), CYXWIZ_PLAN(actor_warmup_updates)};
            may_change = {CYXWIZ_PLAN(total_timesteps), CYXWIZ_PLAN(target_return), CYXWIZ_PLAN(report_every)};
            return;
        }
        case RLAlgorithm::DQN: {
            const auto& [total_timesteps, buffer_size, learning_starts, batch_size, learning_rate, rate_schedule,
                         final_rate, gamma, tau, train_freq, gradient_steps, target_update_interval,
                         exploration_fraction, exploration_initial_eps, exploration_final_eps, max_grad_norm, seed,
                         normalize_observations, target_return, report_every] = config.dqn;
            settings = {CYXWIZ_PLAN(buffer_size),             CYXWIZ_PLAN(learning_starts),
                        CYXWIZ_PLAN(batch_size),              CYXWIZ_PLAN(learning_rate),
                        CYXWIZ_PLAN(rate_schedule),           CYXWIZ_PLAN(final_rate),
                        CYXWIZ_PLAN(gamma),                   CYXWIZ_PLAN(tau),
                        CYXWIZ_PLAN(train_freq),              CYXWIZ_PLAN(gradient_steps),
                        CYXWIZ_PLAN(target_update_interval),  CYXWIZ_PLAN(exploration_fraction),
                        CYXWIZ_PLAN(exploration_initial_eps), CYXWIZ_PLAN(exploration_final_eps),
                        CYXWIZ_PLAN(max_grad_norm),           CYXWIZ_PLAN(seed),
                        CYXWIZ_PLAN(normalize_observations)};
            may_change = {CYXWIZ_PLAN(total_timesteps), CYXWIZ_PLAN(target_return), CYXWIZ_PLAN(report_every)};
            return;
        }
    }
}
#undef CYXWIZ_PLAN

// A plan's learner settings, each one it lacks at its default: a plan written
// before a setting existed goes on with a graph that leaves it alone, and its
// difference from one that does not is named. A plan without settings, or one
// of no learner known here, is taken as it is.
json SettingsWithDefaults(const json& plan) {
    json settings = plan.value("settings", json::object());
    if (!plan.contains("settings") || !settings.is_object()) return settings;
    for (const RLAlgorithm algorithm : {RLAlgorithm::PPO, RLAlgorithm::SAC, RLAlgorithm::TD3, RLAlgorithm::DQN}) {
        if (plan.value("learner", std::string()) != RLAlgorithmName(algorithm)) continue;
        RLTrainingConfiguration defaults;
        defaults.algorithm = algorithm;
        json its_settings, may_change;
        LearnerPlan(defaults, its_settings, may_change);
        settings.insert(its_settings.begin(), its_settings.end());  // leaves the ones it has
    }
    return settings;
}

json PlanJson(const RLTrainingConfiguration& config) {
    const auto& info = config.environment;
    json observation = json::array(), actions = json::array(), terms = json::array();
    for (const auto& group : info.observation)
        observation.push_back({{"name", group.name}, {"size", group.size}, {"policy_sees", group.policy_sees}});
    for (const auto& action : info.actions)
        actions.push_back({{"name", action.name},
                           {"low", Number(action.low)},
                           {"high", Number(action.high)},
                           {"choices", action.choices}});
    for (const auto& term : info.reward_terms) terms.push_back(term.name);
    // Which code its Python terms run is in the settings as a record of its own: the terms themselves
    // are compared, as a policy file's are
    json settings = json::object();
    for (const auto& [name, value] : config.environment_settings)
        settings[name] = name == kEngineTermsSetting ? StampEngineTerms(value) : value;
    json learner_settings, may_change;
    LearnerPlan(config, learner_settings, may_change);
    return {{"learner", RLAlgorithmName(config.algorithm)},
            {"settings", learner_settings},
            {"free", may_change},
            {"environment",
             {{"key", config.environment_key},
              {"id", info.id},
              {"settings", settings},
              {"copies", config.copies},
              {"observation", observation},
              {"actions", actions},
              {"reward_terms", terms},
              {"endings", info.endings},
              {"max_episode_steps", info.max_episode_steps}}},
            {"networks",
             {{"policy", LayersJson(config.policy_layers)},
              {"value", LayersJson(config.value_layers)},
              {"q", LayersJson(config.q_layers)}}}};
}

std::string Shown(const json& value) {
    if (value.is_null()) return "nothing";
    if (value.is_string()) return "'" + value.get<std::string>() + "'";
    std::string text = value.dump();
    if (text.size() > 60) text = text.substr(0, 57) + "...";
    return text;
}

// One line for each value of `saved` and `now` that differs, named `what` and its key
void Differences(const std::string& what, const json& saved, const json& now, std::vector<std::string>& out) {
    if (saved == now) return;
    if (saved.is_object() && now.is_object()) {
        std::set<std::string> keys;
        for (const auto& [key, value] : saved.items()) keys.insert(key);
        for (const auto& [key, value] : now.items()) keys.insert(key);
        for (const auto& key : keys)
            Differences(what + " " + key, saved.value(key, json()), now.value(key, json()), out);
        return;
    }
    out.push_back(what + ": " + Shown(saved) + " in the saved run, " + Shown(now) + " now");
}

// The same for a network's layers, one by one
void LayerDifferences(const std::string& network, const json& saved, const json& now, std::vector<std::string>& out) {
    if (saved == now) return;
    if (!saved.is_array() || !now.is_array() || saved.size() != now.size()) {
        out.push_back(network + "'s layers: " + std::to_string(saved.size()) + " in the saved run, " +
                      std::to_string(now.size()) + " now");
        return;
    }
    for (size_t i = 0; i < saved.size(); ++i) {
        const std::string layer = network + "'s layer " + std::to_string(i + 1);
        if (!saved[i].is_object() || !now[i].is_object() || saved[i].value("type", -1) != now[i].value("type", -1))
            out.push_back(layer + ": " + Shown(saved[i].value("name", json())) + " in the saved run, " +
                          Shown(now[i].value("name", json())) + " now");
        else
            Differences(layer, saved[i].value("parameters", json::object()), now[i].value("parameters", json::object()),
                        out);
    }
}

// ---------------------------------------------------------------- progress

json ProgressJson(const RunProgress& p) {
    // Every member is named, so one added to the struct does not compile here
    // until it is written too (and read back in ProgressFromJson)
    const auto& [timesteps, updates, episodes, random, recent_episodes, recent_terms, return_stats, gradient_steps,
                 vector_steps, last_report, next_gradient_step, learner, copies] = p;
    const auto& [learner_updates, target_updates, exploration_rate] = learner;
    static_cast<void>(copies);  // in copies.bin
    json recent = json::array(), terms = json::array();
    for (const auto& [episode_return, length] : recent_episodes)
        recent.push_back(json::array({Number(episode_return), length}));
    for (const auto& episode : recent_terms)
        terms.push_back(json{{"terms", Numbers(episode.terms)}, {"ending", episode.ending}});
    return {{"timesteps", timesteps},
            {"updates", updates},
            {"episodes", episodes},
            {"random", random},
            {"recent", recent},
            {"recent_terms", terms},
            {"return_stats",
             {{"mean", Numbers(return_stats.mean)},
              {"var", Numbers(return_stats.var)},
              {"count", Number(return_stats.count)}}},
            {"gradient_steps", gradient_steps},
            {"vector_steps", vector_steps},
            {"last_report", last_report},
            {"next_gradient_step", next_gradient_step},
            {"learner",
             {{"updates", learner_updates},
              {"target_updates", target_updates},
              {"exploration_rate", Number(exploration_rate)}}}};
}

RunProgress ProgressFromJson(const json& j) {
    RunProgress p;
    p.timesteps = ReadCounter(j, "timesteps");
    p.updates = j.at("updates").get<int>();
    p.episodes = j.at("episodes").get<int>();
    p.random = j.at("random").get<uint64_t>();
    for (const auto& episode : j.at("recent"))
        p.recent.emplace_back(static_cast<float>(ReadNumber(episode.at(0))), episode.at(1).get<int>());
    for (const auto& episode : j.at("recent_terms")) {
        EpisodeTermLog::Episode e;
        e.terms = ReadNumbers<float>(episode.at("terms"));
        e.ending = episode.at("ending").get<int>();
        p.recent_terms.push_back(std::move(e));
    }
    const auto& stats = j.at("return_stats");
    p.return_stats.mean = ReadNumbers<double>(stats.at("mean"));
    p.return_stats.var = ReadNumbers<double>(stats.at("var"));
    p.return_stats.count = ReadNumber(stats.at("count"));
    p.gradient_steps = j.at("gradient_steps").get<int64_t>();
    p.vector_steps = j.at("vector_steps").get<int64_t>();
    p.last_report = j.at("last_report").get<int64_t>();
    p.next_gradient_step = j.at("next_gradient_step").get<int>();
    const auto& learner = j.at("learner");
    p.learner.updates = learner.at("updates").get<int64_t>();
    p.learner.target_updates = learner.at("target_updates").get<int64_t>();
    p.learner.exploration_rate = static_cast<float>(ReadNumber(learner.at("exploration_rate")));
    return p;
}

// copies.bin: the magic, then each list as its byte count and its bytes
template <class T>
void AddSection(std::string& out, const std::vector<T>& values) {
    const uint64_t bytes = values.size() * sizeof(T);
    out.append(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    if (bytes > 0) out.append(reinterpret_cast<const char*>(values.data()), static_cast<size_t>(bytes));
}

std::string CopiesBytes(const CopiesProgress& c) {
    // Every member is named, as in ProgressJson
    const auto& [environment, observations, raw_observations, episode_returns, episode_lengths, discounted_returns,
                 term_sums] = c;
    std::string out(kCopiesMagic, sizeof(kCopiesMagic));
    AddSection(out, environment);
    AddSection(out, observations);
    AddSection(out, raw_observations);
    AddSection(out, episode_returns);
    AddSection(out, episode_lengths);
    AddSection(out, discounted_returns);
    AddSection(out, term_sums);
    return out;
}

template <class T>
bool ReadSection(std::string_view& in, std::vector<T>& values) {
    uint64_t bytes = 0;
    if (in.size() < sizeof(bytes)) return false;
    std::memcpy(&bytes, in.data(), sizeof(bytes));
    in.remove_prefix(sizeof(bytes));
    if (bytes > in.size() || bytes % sizeof(T) != 0) return false;
    values.resize(static_cast<size_t>(bytes / sizeof(T)));
    if (bytes > 0) std::memcpy(values.data(), in.data(), static_cast<size_t>(bytes));
    in.remove_prefix(static_cast<size_t>(bytes));
    return true;
}

bool CopiesFromBytes(std::string_view in, CopiesProgress& c) {
    if (in.size() < sizeof(kCopiesMagic) || std::memcmp(in.data(), kCopiesMagic, sizeof(kCopiesMagic)) != 0) return false;
    in.remove_prefix(sizeof(kCopiesMagic));
    return ReadSection(in, c.environment) && ReadSection(in, c.observations) && ReadSection(in, c.raw_observations) &&
           ReadSection(in, c.episode_returns) && ReadSection(in, c.episode_lengths) &&
           ReadSection(in, c.discounted_returns) && ReadSection(in, c.term_sums) && in.empty();
}

// ---------------------------------------------------------------- files

bool ReadFile(const fs::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return false;
    out.resize(static_cast<size_t>(size));
    in.seekg(0);
    if (size > 0) in.read(out.data(), size);
    return static_cast<bool>(in);
}

bool Sha256Of(std::initializer_list<std::string_view> parts, std::string& digest, std::string& error) {
    Sha256Hasher hasher;
    for (const auto part : parts)
        if (!part.empty() && !hasher.Update(part, error)) return false;
    return hasher.Finish(digest, error);
}

// One checkpoint folder being written: each file is described for the manifest as it is written
struct Folder {
    fs::path root;
    CheckpointManifestV2 manifest;

    void Describe(const std::string& relative, CheckpointPayloadKind kind, bool required, uint64_t bytes,
                  const std::string& sha256) {
        CheckpointPayloadDescriptor payload;
        payload.kind = kind;
        payload.relative_path = relative;
        payload.byte_size = bytes;
        payload.sha256 = sha256;
        payload.required = required;
        manifest.payloads.push_back(std::move(payload));
    }

    // The file's bytes are `parts` one after the other. Flushed and closed
    // before it is described: a full disk shows there, not at the write into
    // the stream's buffer.
    bool Write(const std::string& relative, CheckpointPayloadKind kind, std::initializer_list<std::string_view> parts,
               std::string& error, uint64_t* bytes_out = nullptr, std::string* sha256_out = nullptr) {
        const fs::path path = root / relative;
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        uint64_t bytes = 0;
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            for (const auto part : parts) {
                if (out && !part.empty()) out.write(part.data(), static_cast<std::streamsize>(part.size()));
                bytes += part.size();
            }
            if (!out || !out.flush()) {
                error = "cannot write " + PathText(path);
                return false;
            }
            out.close();
            if (out.fail()) {
                error = "cannot close " + PathText(path);
                return false;
            }
        }
        std::string digest;
        if (!Sha256Of(parts, digest, error)) return false;
        Describe(relative, kind, true, bytes, digest);
        if (bytes_out) *bytes_out = bytes;
        if (sha256_out) *sha256_out = digest;
        return true;
    }

    // A file another writer made in this folder
    bool Take(const std::string& relative, CheckpointPayloadKind kind, bool required, std::string& error,
              uint64_t* bytes_out = nullptr, std::string* sha256_out = nullptr) {
        const fs::path path = root / relative;
        std::error_code ec;
        const uint64_t bytes = fs::file_size(path, ec);
        std::string digest;
        if (ec || !Sha256File(path, digest, error)) {
            if (error.empty()) error = "cannot read " + PathText(path);
            return false;
        }
        Describe(relative, kind, required, bytes, digest);
        if (bytes_out) *bytes_out = bytes;
        if (sha256_out) *sha256_out = digest;
        return true;
    }

    // The same file as the checkpoint before has it: a hard link, or a copy
    // where the file system has none
    bool Share(const fs::path& from, const std::string& relative, std::string& error) {
        const fs::path to = root / relative;
        std::error_code ec;
        fs::create_directories(to.parent_path(), ec);
        fs::create_hard_link(from, to, ec);
        if (!ec) return true;
        fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
        if (!ec) return true;
        error = "cannot take " + PathText(fs::path(from).make_preferred()) + " into " + PathText(root) + ": " + ec.message();
        return false;
    }
};

std::optional<int64_t> StepsOfName(const std::string& name) {
    const std::string prefix = kPrefix;
    if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0) return std::nullopt;
    int64_t steps = 0;
    for (size_t i = prefix.size(); i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9' || steps > (std::numeric_limits<int64_t>::max() - 9) / 10) return std::nullopt;
        steps = steps * 10 + (name[i] - '0');
    }
    return steps;
}

// The path whole and without a separator at its end: its parent is then the folder it is in, also for one
// given from the folder one stands in
fs::path WholePath(const fs::path& path) {
    std::error_code ec;
    fs::path whole = fs::absolute(path, ec);
    if (ec) whole = path;
    whole = whole.lexically_normal();
    if (!whole.has_filename() && whole != whole.root_path()) whole = whole.parent_path();
    return whole;
}

// The run folder's steps-* folders: (steps, path, has a manifest), by steps
struct Found {
    int64_t steps = 0;
    fs::path path;
    bool complete = false;
};
// The folders in `folder`, without throwing (none when it cannot be read)
std::vector<fs::path> Folders(const fs::path& folder) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code is;
        if (it->is_directory(is)) out.push_back(it->path());
    }
    return out;
}

std::vector<Found> FindCheckpoints(const fs::path& run_folder) {
    std::vector<Found> found;
    std::error_code ec;
    for (const fs::path& path : Folders(run_folder)) {
        const auto steps = StepsOfName(PathText(path.filename()));
        if (steps) found.push_back({*steps, path, fs::exists(path / kManifestFile, ec)});
    }
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.steps < b.steps; });
    return found;
}

// What the run folder says of its end; null: nothing that can be read
json EndedOf(const fs::path& run_folder) {
    std::string text;
    if (!ReadFile(run_folder / kEndedFile, text)) return {};
    json ended = json::parse(text, nullptr, false);
    return ended.is_object() ? ended : json();
}

std::string Text(const json& object, const char* key) {
    return object.is_object() && object.contains(key) && object[key].is_string() ? object[key].get<std::string>()
                                                                               : std::string();
}

// Whole or not at all: written beside the file, then moved over it, so a run that is cut while it writes
// leaves the file as it was. A message that is not UTF-8 (a system's own words can be in its code page) keeps
// its other letters.
bool WriteEnded(const fs::path& run_folder, const json& ended) {
    const fs::path file = run_folder / kEndedFile, beside = run_folder / (std::string(kEndedFile) + ".tmp");
    std::error_code ec;
    bool written = false;
    {
        std::ofstream out(beside, std::ios::binary | std::ios::trunc);
        out << ended.dump(2, ' ', false, json::error_handler_t::replace);
        written = static_cast<bool>(out.flush());
    }
    if (written) fs::rename(beside, file, ec);
    if (written && !ec) return true;
    fs::remove(beside, ec);
    return false;
}

}  // namespace

// ---------------------------------------------------------------- the plan

std::string RunPlanJson(const RLTrainingConfiguration& config) { return PlanJson(config).dump(); }

std::vector<std::string> RunPlanDifferences(const std::string& saved_plan_json, const std::string& plan_json_now) {
    const json saved = json::parse(saved_plan_json, nullptr, false), now = json::parse(plan_json_now, nullptr, false);
    if (!saved.is_object()) return {"the saved run's plan cannot be read"};
    if (!now.is_object()) return {"the graph's plan cannot be read"};
    std::vector<std::string> out;
    // A plan whose parts are of another kind than a plan's (a file changed by hand, or damaged) cannot be read
    try {
        const std::string learner = saved.value("learner", std::string("the learner"));
        if (saved.value("learner", std::string()) != now.value("learner", std::string())) {
            out.push_back("the learner: " + Shown(saved.value("learner", json())) + " in the saved run, " +
                          Shown(now.value("learner", json())) + " now");
            return out;  // its settings are another learner's
        }
        Differences(learner, SettingsWithDefaults(saved), SettingsWithDefaults(now), out);
        Differences("the environment's", saved.value("environment", json::object()),
                    now.value("environment", json::object()), out);
        const json saved_networks = saved.value("networks", json::object()),
                   networks = now.value("networks", json::object());
        for (const char* network : {"policy", "value", "q"})
            LayerDifferences(std::string("the ") + (std::string(network) == "q" ? "Q" : network) + " network",
                             saved_networks.value(network, json::array()), networks.value(network, json::array()), out);
    } catch (const json::exception&) {
        return {"the saved run's plan cannot be read"};
    }
    return out;
}

// ---------------------------------------------------------------- writing

std::string RunCheckpointName(int64_t steps) {
    char name[48];
    std::snprintf(name, sizeof(name), "%s%010lld", kPrefix, static_cast<long long>(steps));
    return name;
}

bool WriteRunCheckpoint(const CheckpointedRun& run, const RunCheckpointContents& contents,
                        const RunCheckpointIndex* previous, RunCheckpointIndex& written, std::string& error) {
    error.clear();
    written = {};
    if (!run.config || run.graph_json.empty() || run.run_id.empty() || run.folder.empty()) {
        error = "the run has no folder, graph or name to save under";
        return false;
    }
    const RunProgress& progress = contents.progress;
    const std::string name = RunCheckpointName(progress.timesteps);
    Folder folder;
    folder.root = run.folder / name;
    std::error_code ec;
    if (fs::exists(folder.root / kManifestFile, ec)) {
        if (previous && previous->folder == folder.root) {
            written = *previous;  // nothing trained since it
            return true;
        }
        error = "a checkpoint of step " + std::to_string(progress.timesteps) + " is there already: " + PathText(folder.root);
        return false;
    }
    fs::remove_all(folder.root, ec);  // what a cut write left
    fs::create_directories(folder.root, ec);
    if (ec) {
        error = "cannot make " + PathText(folder.root) + ": " + ec.message();
        return false;
    }
    // Until its manifest is published the folder is no checkpoint
    struct Unfinished {
        const fs::path& path;
        bool published = false;
        ~Unfinished() {
            std::error_code ignored;
            if (!published) fs::remove_all(path, ignored);
        }
    } unfinished{folder.root};

    try {
        const RLTrainingConfiguration& config = *run.config;
        const char* learner = RLAlgorithmName(config.algorithm);

        // ---- The policy file itself
        fs::create_directories(folder.root / "model", ec);
        PolicyRecord record;
        record.config = &config;
        record.graph_json = &run.graph_json;
        record.updates = &contents.updates;
        record.reports = &contents.reports;
        record.compute_path_json = contents.compute_path_json;
        record.steps = progress.timesteps;
        record.mean_return = contents.mean_return;
        if (!WritePolicyFile(record, contents.policy, folder.root / kPolicyPath, error) ||
            !folder.Take(kPolicyPath, CheckpointPayloadKind::ModelParameters, true, error))
            return false;

        // ---- The best policy so far: the one before has it already when it has not changed
        if (contents.best) {
            const BestPolicy& best = *contents.best;
            std::string not_shared;
            if (previous && previous->best_update == best.update && best.update != 0 &&
                folder.Share(previous->folder / kBestPath, kBestPath, not_shared)) {
                folder.Describe(kBestPath, CheckpointPayloadKind::ModelParameters, false, previous->best_bytes,
                                previous->best_sha256);
                written.best_bytes = previous->best_bytes;
                written.best_sha256 = previous->best_sha256;
            } else {
                fs::create_directories(folder.root / "best", ec);
                // Its file holds the run as it was then: the reports up to its own
                std::vector<PpoUpdateMetrics> updates;
                std::vector<OffPolicyUpdateMetrics> reports;
                for (const auto& update : contents.updates)
                    if (update.update <= best.update) updates.push_back(update);
                for (const auto& report : contents.reports)
                    if (report.report <= best.update) reports.push_back(report);
                PolicyRecord best_record;
                best_record.config = &config;
                best_record.graph_json = &run.graph_json;
                best_record.updates = &updates;
                best_record.reports = &reports;
                best_record.steps = best.steps;
                best_record.mean_return = best.mean_return;
                if (!WritePolicyFile(best_record, best.snapshot, folder.root / kBestPath, error) ||
                    !folder.Take(kBestPath, CheckpointPayloadKind::ModelParameters, false, error, &written.best_bytes,
                                 &written.best_sha256))
                    return false;
            }
            written.best_update = best.update;
        }

        // ---- The environment's copies
        if (progress.copies) {
            const std::string bytes = CopiesBytes(*progress.copies);
            if (!folder.Write(kCopiesPath, CheckpointPayloadKind::EnvironmentState, {bytes}, error)) return false;
        }

        // ---- The replay buffer: the older transitions as the checkpoint before has them, then the new
        json replay = nullptr;
        if (contents.replay_width > 0) {
            const int64_t count = static_cast<int64_t>(contents.replay_rows.size() / contents.replay_width);
            if (contents.replay_capacity < 1 || contents.replay_width > std::numeric_limits<uint32_t>::max() ||
                contents.replay_first < 0 || count > std::numeric_limits<int64_t>::max() - contents.replay_first) {
                error = "invalid replay capacity, width or transition range";
                return false;
            }
            const int64_t added = contents.replay_first + count;
            if (contents.replay_rows.size() % contents.replay_width != 0 || added != progress.timesteps) {
                error = "the replay buffer's transitions end at step " + std::to_string(added) + ", the run is at step " +
                        std::to_string(progress.timesteps);
                return false;
            }
            const int64_t held_from = std::max<int64_t>(0, added - contents.replay_capacity);
            if (previous)
                for (const ReplaySegment& segment : previous->replay) {
                    if (!ValidRange(segment)) {
                        error = "invalid previous replay range for " + segment.file;
                        return false;
                    }
                    if (segment.first + segment.count <= held_from) continue;  // it left the buffer
                    if (segment.first + segment.count > contents.replay_first) {
                        error = "the replay buffer's transitions from step " + std::to_string(contents.replay_first) +
                                " are in the checkpoint before already";
                        return false;
                    }
                    if (!folder.Share(previous->folder / segment.file, segment.file, error)) return false;
                    folder.Describe(segment.file, CheckpointPayloadKind::ReplayBuffer, true, segment.bytes, segment.sha256);
                    written.replay.push_back(segment);
                }
            int64_t next = written.replay.empty() ? contents.replay_first : written.replay.front().first;
            const int64_t starts = next;
            for (const ReplaySegment& segment : written.replay) {
                if (segment.first != next) break;
                next = segment.first + segment.count;
            }
            if (starts > held_from || next != contents.replay_first) {
                error = "the replay buffer's transitions from step " + std::to_string(std::min(held_from, next)) +
                        " to step " + std::to_string(contents.replay_first) + " are in no checkpoint";
                return false;
            }
            if (count > 0) {
                char file[80];
                std::snprintf(file, sizeof(file), "replay/rows-%012lld-%lld.bin",
                              static_cast<long long>(contents.replay_first), static_cast<long long>(count));
                ReplayHeader header{};
                std::memcpy(header.magic, kReplayMagic, sizeof(kReplayMagic));
                header.width = static_cast<uint32_t>(contents.replay_width);
                header.first = contents.replay_first;
                header.count = count;
                ReplaySegment segment;
                segment.file = file;
                segment.first = contents.replay_first;
                segment.count = count;
                if (!folder.Write(file, CheckpointPayloadKind::ReplayBuffer,
                                  {std::string_view(reinterpret_cast<const char*>(&header), sizeof(header)),
                                   std::string_view(reinterpret_cast<const char*>(contents.replay_rows.data()),
                                                    contents.replay_rows.size() * sizeof(float))},
                                  error, &segment.bytes, &segment.sha256))
                    return false;
                written.replay.push_back(std::move(segment));
            }
            json segments = json::array();
            for (const ReplaySegment& segment : written.replay)
                segments.push_back({{"file", segment.file}, {"first", segment.first}, {"count", segment.count}});
            replay = {{"capacity", contents.replay_capacity}, {"width", contents.replay_width}, {"segments", segments}};
        }

        // ---- The graph, and where the run is
        const json plan = PlanJson(config);
        if (!folder.Write(kGraphPath, CheckpointPayloadKind::GraphSnapshot, {run.graph_json}, error)) return false;
        json runtime = {{"format", kRuntimeFormat},
                        {"format_version", kRuntimeVersion},
                        {"run_id", run.run_id},
                        {"learner", learner},
                        {"environment", config.environment.id},
                        {"why", contents.why},
                        {"seconds", contents.seconds},
                        {"mean_return", Number(contents.mean_return)},
                        {"same_copies", progress.copies.has_value()},
                        {"plan", plan},
                        {"progress", ProgressJson(progress)},
                        {"replay", replay},
                        {"best", nullptr}};
        if (contents.best)
            runtime["best"] = {{"update", contents.best->update},
                               {"steps", contents.best->steps},
                               {"mean_return", Number(contents.best->mean_return)}};
        if (!folder.Write(kRuntimePath, CheckpointPayloadKind::RLRunState, {runtime.dump(2)}, error)) return false;

        // ---- The manifest, last: it is the commit
        CheckpointManifestV2& manifest = folder.manifest;
        manifest.kind = CheckpointKindName(CheckpointKind::Resume);
        manifest.checkpoint_id = run.run_id + "-" + name;
        manifest.run_id = run.run_id;
        if (previous && !previous->folder.empty())
            manifest.parent_checkpoint_id = run.run_id + "-" + PathText(previous->folder.filename());
        manifest.created_at = CheckpointUtcNow();
        manifest.engine_version = GetVersionString();
        manifest.backend_version = CheckpointBackendVersion();
        const std::string environment = plan.at("environment").dump();
        if (!Sha256Of({run.graph_json}, manifest.graph_fingerprint, error) ||
            !Sha256Of({environment}, manifest.dataset_fingerprint, error))
            return false;
        manifest.partition_fingerprint = "copies " + std::to_string(config.copies);
        manifest.model_type = std::string(learner) + " policy";
        manifest.optimizer_type = "Adam";
        manifest.loss_type = learner;
        manifest.precision = "float32";
        manifest.completed_epoch = progress.updates;
        manifest.optimizer_step = static_cast<int>(
            std::min<int64_t>(progress.gradient_steps, std::numeric_limits<int>::max()));
        // The run's own draws go on from the saved state, and the layers' follow from the seed and the update
        manifest.rng_state_present = true;
        manifest.sampler_state_present = true;
        if (!SaveCheckpointManifestV2Atomic(folder.root, manifest, error)) return false;
        unfinished.published = true;
        written.folder = folder.root;
        return true;
    } catch (const std::exception& e) {
        error = std::string("the checkpoint could not be written: ") + e.what();
        return false;
    }
}

namespace {

// What a checkpoint's folder holds is on the disk: its files, then its own name. A file the checkpoint before
// holds too (a hard link, as the older replay segments are) went there with that one. False when something
// could not be sent.
bool OnDisk(const fs::path& folder) {
    std::error_code ec;
    bool all = true;
    for (fs::recursive_directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code is;
        if (!it->is_regular_file(is)) continue;
        if (const auto links = fs::hard_link_count(it->path(), is); !is && links > 1) continue;
        all = core::FlushToDisk(it->path()) && all;
    }
    return !ec && all && core::FlushToDisk(folder);
}

}  // namespace

void KeepNewestRunCheckpoints(const fs::path& run_folder, int keep, const fs::path& writing) {
    std::error_code ec;
    const auto found = FindCheckpoints(run_folder);
    size_t complete = 0;
    for (const auto& f : found) complete += f.complete ? 1 : 0;
    size_t remove = complete > static_cast<size_t>(std::max(0, keep)) ? complete - static_cast<size_t>(std::max(0, keep)) : 0;
    for (const auto& f : found) {
        if (!f.complete) {
            if (f.path != writing) fs::remove_all(f.path, ec);  // a write that was cut
        } else if (remove > 0) {
            fs::remove_all(f.path, ec);
            --remove;
        }
    }
}

std::string MarkRunEnded(const fs::path& run_folder, const std::string& state, const std::string& message) {
    std::error_code ec;
    fs::create_directories(run_folder, ec);
    const std::string at = CheckpointUtcNow();
    if (WriteEnded(run_folder, {{"state", state}, {"message", message}, {"at", at}})) return at;
    spdlog::warn("Checkpoints: how the run ended was not written into {}", PathText(run_folder));
    return {};
}

void NoteRunKept(const fs::path& run_folder, const std::string& at, const std::string& kept) {
    json ended = EndedOf(run_folder);
    if (at.empty() || Text(ended, "at") != at || Text(ended, "kept") == kept) return;
    ended["kept"] = kept;
    if (!WriteEnded(run_folder, ended))
        spdlog::warn("Checkpoints: which policy the run kept was not written into {}", PathText(run_folder));
}

void ClearRunEnded(const fs::path& run_folder) {
    std::error_code ec;
    fs::remove(run_folder / kEndedFile, ec);
}

fs::path RunLockFile(const fs::path& run_folder) { return run_folder / kLockFile; }
fs::path RunCheckpointGraphFile(const fs::path& checkpoint_folder) { return checkpoint_folder / kGraphPath; }

fs::path RunCheckpointPolicyFile(const fs::path& checkpoint_folder, bool best) {
    return checkpoint_folder / (best ? kBestPath : kPolicyPath);
}

RunCheckpointWriter::RunCheckpointWriter(CheckpointedRun run, int keep)
    : run_(std::move(run)), keep_(std::max(1, keep)), worker_([this] { Work(); }) {}

RunCheckpointWriter::~RunCheckpointWriter() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    wake_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void RunCheckpointWriter::StartFrom(RunCheckpointIndex previous) {
    const std::lock_guard<std::mutex> lock(mutex_);
    int64_t saved = 0;
    for (const ReplaySegment& segment : previous.replay) {
        if (!ValidRange(segment)) throw std::invalid_argument("Invalid replay range for " + segment.file);
        saved = std::max(saved, segment.first + segment.count);
    }
    replay_saved_until_ = saved;
    previous_ = std::move(previous);
    has_previous_ = true;
}

bool RunCheckpointWriter::Free() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return !writing_;
}

int64_t RunCheckpointWriter::ReplaySavedUntil() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return replay_saved_until_;
}

void RunCheckpointWriter::Write(std::unique_ptr<RunCheckpointContents> contents) {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [this] { return !writing_; });
        next_ = std::move(contents);
        writing_ = true;
    }
    wake_.notify_all();
}

void RunCheckpointWriter::Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock, [this] { return !writing_; });
}

RunCheckpointWriter::Result RunCheckpointWriter::Last() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return last_;
}

void RunCheckpointWriter::Work() {
    for (;;) {
        std::unique_ptr<RunCheckpointContents> job;
        RunCheckpointIndex previous;
        bool has_previous = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return quit_ || next_ != nullptr; });
            if (!next_) return;  // asked to end, with nothing left to write
            job = std::move(next_);
            previous = previous_;
            has_previous = has_previous_;
        }
        RunCheckpointIndex written;
        std::string error;
        bool ok = false;
        try {
            ok = WriteRunCheckpoint(run_, *job, has_previous ? &previous : nullptr, written, error);
        } catch (const std::exception& e) {
            ok = false;
            error = e.what();
        }
        // Whether the checkpoint before is still whole, when this one was not written. Looked up before the
        // lock is taken: whoever shows the run's state waits on that lock, and a disk can be slow.
        bool intact = true;
        if (ok) {
            spdlog::info("Checkpoints: step {} saved in {}", job->progress.timesteps, PathText(written.folder));
            // The older checkpoints go once this one is on the disk: a power cut then leaves one that is
            // whole. When it cannot be sent there they stay until the next one.
            try {
                if (OnDisk(written.folder))
                    KeepNewestRunCheckpoints(run_.folder, keep_);
                else
                    spdlog::warn("Checkpoints: step {} could not be sent to the disk; the older checkpoints stay until "
                                 "the next one",
                                 job->progress.timesteps);
            } catch (const std::exception& e) {
                spdlog::warn("Checkpoints: the older checkpoints were not removed: {}", e.what());
            }
        } else {
            spdlog::warn("Checkpoints: step {} was not saved: {}", job->progress.timesteps, error);
            std::error_code ec;
            intact = has_previous && fs::exists(previous.folder / kManifestFile, ec);
            for (size_t i = 0; intact && i < previous.replay.size(); ++i)
                intact = fs::exists(previous.folder / previous.replay[i].file, ec);
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (ok) {
                previous_ = written;
                has_previous_ = true;
                if (job->replay_width > 0) replay_saved_until_ = job->progress.timesteps;
                last_.folder = written.folder;
                last_.update = job->progress.updates;
                last_.steps = job->progress.timesteps;
                last_.saved_utc = CheckpointUtcNow();
                last_.error.clear();
                ++last_.written;
            } else {
                last_.error = error;
                // The checkpoint before is gone, or a file of it (removed by hand, or its disk): the next
                // holds the whole buffer
                if (has_previous && !intact) {
                    has_previous_ = false;
                    previous_ = {};
                    replay_saved_until_ = 0;
                }
            }
            writing_ = false;
        }
        wake_.notify_all();
    }
}

// ---------------------------------------------------------------- reading

namespace {

// What the manifest and rl_runtime.json say of a checkpoint folder; false with the reason
bool ReadInfo(const fs::path& folder, const CheckpointManifestV2& manifest, RunCheckpointInfo& info, json& runtime,
              std::string& error) {
    std::string text;
    if (!ReadFile(folder / kRuntimePath, text)) {
        error = std::string(kRuntimePath) + " is missing";
        return false;
    }
    runtime = json::parse(text, nullptr, false);
    try {
        if (!runtime.is_object() || runtime.value("format", std::string()) != kRuntimeFormat) {
            error = std::string(kRuntimePath) + " is not a training run's state";
            return false;
        }
        if (runtime.value("format_version", 0) > kRuntimeVersion) {
            error = "the checkpoint was written by a newer CyxWiz";
            return false;
        }
        const json& progress = runtime.at("progress");
        info.folder = folder;
        info.run_id = manifest.run_id;
        info.learner = runtime.value("learner", std::string());
        info.environment = runtime.value("environment", std::string());
        info.saved_utc = manifest.created_at;
        info.engine_version = manifest.engine_version;
        info.backend_version = manifest.backend_version;
        info.steps = ReadCounter(progress, "timesteps");
        info.update = progress.at("updates").get<int>();
        info.call_cut = progress.at("next_gradient_step").get<int>() >= 0;
        info.same_copies = runtime.value("same_copies", false);
        info.mean_return = static_cast<float>(ReadNumber(runtime.at("mean_return")));
        info.seconds = runtime.value("seconds", 0.0);
        const json& plan = runtime.at("plan");
        info.plan_json = plan.dump();
        info.total_steps = plan.at("free").value("total_timesteps", int64_t{0});
        if (plan.contains("environment") && plan["environment"].is_object()) {
            const auto& environment = plan["environment"];
            info.environment_key = environment.value("key", std::string());
            info.copies = environment.value("copies", 0);
        }
        if (plan.contains("settings") && plan["settings"].is_object()) {
            if (info.learner == "PPO")
                info.steps_per_update = plan["settings"].value("n_steps", int64_t{0}) * info.copies;
            else
                info.learning_starts = plan["settings"].value("learning_starts", int64_t{0});
        }
        if (runtime.contains("best") && runtime["best"].is_object()) {
            info.best_update = runtime["best"].value("update", 0);
            info.best_steps = runtime["best"].value("steps", int64_t{0});
            info.best_mean_return = static_cast<float>(ReadNumber(runtime["best"].at("mean_return")));
        }
        const json ended = EndedOf(folder.parent_path());
        info.ended = Text(ended, "state");
        info.ended_message = Text(ended, "message");
        info.kept = Text(ended, "kept");
        return true;
    } catch (const std::exception& e) {
        error = std::string(kRuntimePath) + " cannot be read: " + e.what();
        return false;
    }
}

}  // namespace

std::vector<RunCheckpointInfo> ListRunCheckpoints(const fs::path& folder) {
    const fs::path run_folder = WholePath(folder);
    std::vector<RunCheckpointInfo> out;
    auto found = FindCheckpoints(run_folder);
    std::reverse(found.begin(), found.end());
    for (const auto& f : found) {
        if (!f.complete) continue;
        RunCheckpointInfo info;
        json runtime;
        std::string error;
        const auto manifest = LoadCheckpointManifestV2(f.path, error);
        if (manifest && ReadInfo(f.path, *manifest, info, runtime, error)) out.push_back(std::move(info));
    }
    if (!out.empty() && core::ExclusiveFile::HeldNow(RunLockFile(run_folder)))
        for (auto& info : out) info.training = true;
    return out;
}

std::vector<RunCheckpointInfo> ResumeCandidates(const fs::path& given) {
    const fs::path path = WholePath(given);
    std::error_code ec;
    if (!fs::exists(path / kManifestFile, ec)) return ListRunCheckpoints(path);
    RunCheckpointInfo info;
    json runtime;
    std::string error;
    const auto manifest = LoadCheckpointManifestV2(path, error);
    if (!manifest || !ReadInfo(path, *manifest, info, runtime, error)) return {};
    info.training = core::ExclusiveFile::HeldNow(RunLockFile(path.parent_path()));
    return {std::move(info)};
}

std::string ResumeProblem(const RunCheckpointInfo& checkpoint, const RLTrainingConfiguration& config) {
    const json now = PlanJson(config);
    const auto differences = RunPlanDifferences(checkpoint.plan_json, now.dump());
    if (!differences.empty()) {
        std::string why = "The graph is not the one this run was trained with: " + differences.front();
        if (differences.size() > 1)
            why += " (and " + std::to_string(differences.size() - 1) + (differences.size() == 2 ? " more difference)" : " more differences)");
        return why + ".";
    }
    // A training call a Stop cut is finished first, also when that is all that is left
    if (checkpoint.steps >= now.at("free").value("total_timesteps", int64_t{0}) && !checkpoint.call_cut)
        return std::string("This run trained all its steps. Raise Total steps on the ") + RLAlgorithmName(config.algorithm) +
               " node to train it further.";
    return {};
}

std::vector<RunCheckpointInfo> ListCheckpointedRuns(const fs::path& checkpoints_folder) {
    std::vector<RunCheckpointInfo> out;
    for (const fs::path& folder : Folders(WholePath(checkpoints_folder))) {
        // The run's newest checkpoint that can be read; the older ones are
        // not opened (a run may keep up to a hundred, each with its copies' state)
        auto found = FindCheckpoints(folder);
        for (auto f = found.rbegin(); f != found.rend(); ++f) {
            if (!f->complete) continue;
            RunCheckpointInfo info;
            json runtime;
            std::string error;
            const auto manifest = LoadCheckpointManifestV2(f->path, error);
            if (!manifest || !ReadInfo(f->path, *manifest, info, runtime, error)) continue;
            info.training = core::ExclusiveFile::HeldNow(RunLockFile(folder));
            out.push_back(std::move(info));
            break;
        }
    }
    std::sort(out.begin(), out.end(), [](const RunCheckpointInfo& a, const RunCheckpointInfo& b) {
        return a.saved_utc != b.saved_utc ? a.saved_utc > b.saved_utc : a.run_id > b.run_id;
    });
    return out;
}

bool OpenRunCheckpoint(const fs::path& given, OpenedRunCheckpoint& out, std::string& error) {
    const fs::path folder = WholePath(given);
    error.clear();
    out = {};
    const auto manifest = LoadCheckpointManifestV2(folder, error);
    if (!manifest) return false;
    // Every file as the manifest describes it, before any of them is read: a
    // changed file is said to be changed, not to hold something odd. One the
    // run can go on without (the best policy so far) is left out when it is
    // missing or changed.
    std::map<std::string, const CheckpointPayloadDescriptor*> files;
    for (const auto& payload : manifest->payloads) {
        const fs::path path = folder / payload.relative_path;
        std::error_code ec;
        std::string why;
        if (!fs::is_regular_file(path, ec)) {
            why = payload.relative_path + " is missing";
        } else {
            std::string digest, unread;
            const auto size = fs::file_size(path, ec);
            if (ec || size != payload.byte_size || !Sha256File(path, digest, unread) || digest != payload.sha256)
                why = payload.relative_path + " is not the file the checkpoint was written with";
        }
        if (why.empty()) {
            files[payload.relative_path] = &payload;
        } else if (payload.required) {
            error = why;
            return false;
        } else {
            spdlog::warn("Checkpoints: {} in {}; the run goes on without it", why, PathText(folder));
        }
    }
    if (!files.count(kPolicyPath) || !files.count(kRuntimePath)) {
        error = "the checkpoint holds no policy";
        return false;
    }
    json runtime;
    if (!ReadInfo(folder, *manifest, out.info, runtime, error)) return false;
    try {
        out.progress = ProgressFromJson(runtime.at("progress"));
        out.policy_file = folder / kPolicyPath;
        out.index.folder = folder;
        if (out.info.same_copies) {
            std::string bytes;
            CopiesProgress copies;
            if (!files.count(kCopiesPath) || !ReadFile(folder / kCopiesPath, bytes) || !CopiesFromBytes(bytes, copies)) {
                error = std::string(kCopiesPath) + " cannot be read";
                return false;
            }
            out.progress.copies = std::move(copies);
        }
        if (const auto best = files.find(kBestPath); best != files.end() && out.info.best_update != 0) {
            out.best_policy_file = folder / kBestPath;
            out.index.best_update = out.info.best_update;
            out.index.best_bytes = best->second->byte_size;
            out.index.best_sha256 = best->second->sha256;
        } else {
            out.best_update_lost = out.info.best_update;
            out.info.best_update = 0;  // none kept, or its file is gone
            out.info.best_mean_return = std::numeric_limits<float>::quiet_NaN();
        }
        if (runtime.contains("replay") && runtime["replay"].is_object()) {
            const json& replay = runtime["replay"];
            out.replay_capacity = ReadCounter(replay, "capacity");
            const auto width = ReadCounter(replay, "width");
            if (width > std::numeric_limits<uint32_t>::max() || !replay.at("segments").is_array())
                throw std::invalid_argument("invalid replay width or segment list");
            out.replay_width = static_cast<size_t>(width);
            for (const auto& s : replay.at("segments")) {
                ReplaySegment segment;
                segment.file = s.at("file").get<std::string>();
                segment.first = ReadCounter(s, "first");
                segment.count = ReadCounter(s, "count");
                const auto file = files.find(segment.file);
                if (file == files.end() || segment.count < 1 || segment.first < 0) {
                    error = "the replay segment " + segment.file + " is not in the checkpoint";
                    return false;
                }
                segment.bytes = file->second->byte_size;
                segment.sha256 = file->second->sha256;
                out.index.replay.push_back(std::move(segment));
            }
            if (!ValidateReplay(out, error)) return false;
        }
        return true;
    } catch (const std::exception& e) {
        error = std::string("the checkpoint cannot be read: ") + e.what();
        return false;
    }
}

bool FillReplay(const OpenedRunCheckpoint& checkpoint, ReplayBuffer& buffer, std::string& error) {
    error.clear();
    const size_t width = checkpoint.replay_width;
    if (width == 0) {
        error = "the checkpoint holds no replay buffer";
        return false;
    }
    if (buffer.Capacity() != checkpoint.replay_capacity || buffer.Width() != width) {
        error = "the replay buffer holds " + std::to_string(buffer.Capacity()) + " transitions of " +
                std::to_string(buffer.Width()) + " numbers; the saved run's held " +
                std::to_string(checkpoint.replay_capacity) + " of " + std::to_string(width);
        return false;
    }
    if (!ValidateReplay(checkpoint, error)) return false;
    // The transitions still in the buffer when it was saved: the first segment may begin before them
    const int64_t added = checkpoint.progress.timesteps;
    const int64_t held_from = std::max<int64_t>(0, added - checkpoint.replay_capacity);
    int64_t next = held_from;
    // A part of a segment at a time: a buffer of a million steps is hundreds of megabytes
    const uint64_t row_bytes = width * sizeof(float);
    const int64_t part_rows = std::max<int64_t>(1, static_cast<int64_t>((uint64_t{32} << 20) / row_bytes));
    std::vector<float> rows;
    try {
        for (const ReplaySegment& segment : checkpoint.index.replay) {
            std::ifstream in(checkpoint.index.folder / segment.file, std::ios::binary);
            ReplayHeader header{};
            if (!in || !in.read(reinterpret_cast<char*>(&header), sizeof(header))) {
                error = segment.file + " cannot be read";
                return false;
            }
            if (std::memcmp(header.magic, kReplayMagic, sizeof(kReplayMagic)) != 0 || header.width != width ||
                header.first != segment.first || header.count != segment.count) {
                error = segment.file + " is not a replay segment of this run";
                return false;
            }
            const int64_t skip = next - segment.first;
            if (skip > 0) in.seekg(static_cast<std::streamoff>(sizeof(header) + static_cast<uint64_t>(skip) * row_bytes));
            for (int64_t left = segment.count - skip; left > 0;) {
                const int64_t count = std::min(left, part_rows);
                rows.resize(static_cast<size_t>(count) * width);
                if (!in.read(reinterpret_cast<char*>(rows.data()),
                             static_cast<std::streamsize>(rows.size() * sizeof(float)))) {
                    error = segment.file + " cannot be read";
                    return false;
                }
                buffer.Write(next, rows.data(), count);
                next += count;
                left -= count;
            }
        }
    } catch (const std::exception& e) {
        error = std::string("the replay buffer could not be filled: ") + e.what();
        return false;
    }
    if (next != added) {
        error = "the checkpoint's replay segments hold the transitions up to step " + std::to_string(next) +
                "; the run was at step " + std::to_string(added);
        return false;
    }
    return true;
}

bool SetAsideLaterRunCheckpoints(const fs::path& given, std::string& error) {
    const fs::path checkpoint = WholePath(given);
    const auto steps = StepsOfName(PathText(checkpoint.filename()));
    if (!steps) {
        error = PathText(checkpoint) + " is not a training run's checkpoint";
        return false;
    }
    for (const auto& f : FindCheckpoints(checkpoint.parent_path())) {
        if (f.steps <= *steps) continue;
        std::error_code ec;
        if (!f.complete) {
            fs::remove_all(f.path, ec);
            continue;
        }
        fs::path aside;
        if (!SetCheckpointAside(f.path, aside, error)) return false;
    }
    return true;
}

}  // namespace cyxwiz::rl
