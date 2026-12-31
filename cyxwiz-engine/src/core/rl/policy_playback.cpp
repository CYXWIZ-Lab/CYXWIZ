#include "policy_playback.h"

#include "../../plugin/registries/plugin_environment_registry.h"
#include "../execution_device_context.h"
#include "../execution_device_preferences.h"
#include "engine_terms.h"
#include "rl_common.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>

namespace cyxwiz::rl {

namespace {

constexpr size_t kKeptReturns = 50;

void KeepReturn(std::vector<double>& returns, double r) {
    returns.push_back(r);
    if (returns.size() > kKeptReturns) returns.erase(returns.begin());
}

// The copies of one policy, of which one is watched. A start of an evaluation
// is a copy of a batch, so the others are made and played too.
struct Copies {
    Copies(plugin::EnvironmentBatch* batch, int watched_copy)
        : watched(static_cast<size_t>(watched_copy)),
          count(batch ? static_cast<size_t>(batch->Count()) : 0),
          width(batch ? static_cast<size_t>(batch->ObservationSize()) : 0),
          obs(count * width),
          final_obs(count * width),
          rewards(count),
          terminated(count),
          truncated(count),
          out{obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data()} {}

    float Reward() const { return rewards[watched]; }
    bool Ended() const { return terminated[watched] || truncated[watched]; }
    // The watched copy's row; `rows` holds a row for each copy
    std::vector<float> Watched(const std::vector<float>& rows, size_t row) const {
        const auto first = rows.begin() + static_cast<std::ptrdiff_t>(watched * row);
        return {first, first + static_cast<std::ptrdiff_t>(row)};
    }

    size_t watched, count, width;
    std::vector<float> obs, final_obs, rewards;
    std::vector<uint8_t> terminated, truncated;
    plugin::PluginEnvironmentStepBuffers out;
};

}  // namespace

std::optional<std::map<std::string, std::string>> GhostSettings(
    const std::map<std::string, std::string>& played, const std::map<std::string, std::string>& ghost_own,
    int ghost_observation_size, const std::function<int(const std::map<std::string, std::string>&)>& observation_size,
    std::string& error) {
    std::map<std::string, std::string> mixed = played;
    // What a Python term observes is the ghost's own, also when both have as many numbers
    const auto terms_of = [](const std::map<std::string, std::string>& settings) {
        const auto it = settings.find(kEngineTermsSetting);
        return it == settings.end() ? std::string() : it->second;
    };
    if (auto terms = MixEngineTerms(terms_of(played), terms_of(ghost_own)); terms.empty()) mixed.erase(kEngineTermsSetting);
    else mixed[kEngineTermsSetting] = std::move(terms);
    int size = observation_size(mixed);
    // Each of the ghost's own values that changes the observation is taken
    for (const auto& [key, value] : ghost_own) {
        if (size == ghost_observation_size) break;
        if (key == kEngineTermsSetting) continue;
        const auto it = mixed.find(key);
        if (it != mixed.end() && it->second == value) continue;
        auto trial = mixed;
        trial[key] = value;
        const int trial_size = observation_size(trial);
        if (trial_size >= 0 && trial_size != size) {
            mixed = std::move(trial);
            size = trial_size;
        }
    }
    // and each the ghost does not name, which it was trained with at its default
    for (const auto& [key, value] : played) {
        if (size == ghost_observation_size) break;
        if (key == kEngineTermsSetting || ghost_own.count(key)) continue;
        auto trial = mixed;
        trial.erase(key);
        const int trial_size = observation_size(trial);
        if (trial_size >= 0 && trial_size != size) {
            mixed = std::move(trial);
            size = trial_size;
        }
    }
    if (size != ghost_observation_size) {
        error = "The ghost observes " + std::to_string(ghost_observation_size) + " values; this environment gives " +
                std::to_string(size) + ".";
        return std::nullopt;
    }
    return mixed;
}

PolicyPlayback::~PolicyPlayback() { Stop(); }

bool PolicyPlayback::Start(std::shared_ptr<TrainedPolicy> policy, PlaybackSpeed speed, bool best, std::string& error) {
    Stop();
    // SetConditions is for this Start only, whether it starts or not
    has_conditions_ = pending_conditions_;
    settings_ = std::move(pending_settings_);
    first_seed_ = pending_seed_;
    start_ = std::max(0, pending_start_);
    copies_ = std::max(start_ + 1, pending_copies_);
    repeat_ = pending_repeat_;
    ghost_settings_ = std::move(pending_ghost_settings_);
    pending_start_ = 0;
    pending_copies_ = 1;
    pending_repeat_ = false;
    pending_ghost_settings_.reset();
    pending_conditions_ = false;
    pending_settings_.clear();
    episode_start_ = std::move(pending_episode_start_);
    pending_episode_start_ = nullptr;
    ghost_ = std::move(pending_ghost_);
    ghost_name_ = std::move(pending_ghost_name_);
    played_name_ = std::move(pending_played_name_);
    pending_ghost_.reset();
    pending_ghost_name_.clear();
    pending_played_name_.clear();
    remove_ghost_ = false;
    if (!policy || !policy->policy) {
        error = "There is no trained policy to play.";
        return false;
    }
    policy_ = std::move(policy);
    stop_ = false;
    paused_ = false;
    new_episode_ = false;
    best_ = best;
    speed_ = static_cast<int>(speed);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot_ = Snapshot{};
        snapshot_.state = State::Playing;
    }
    worker_ = std::thread(&PolicyPlayback::Run, this);
    return true;
}

void PolicyPlayback::SetConditions(std::map<std::string, std::string> settings, uint64_t first_seed) {
    pending_conditions_ = true;
    pending_settings_ = std::move(settings);
    pending_seed_ = first_seed;
    pending_start_ = 0;
    pending_copies_ = 1;
    pending_repeat_ = false;
    pending_ghost_settings_.reset();
}

void PolicyPlayback::SetEvaluatedStart(EvaluatedStart start) {
    SetConditions(std::move(start.settings), start.seed);
    pending_start_ = start.start;
    pending_copies_ = start.copies;
    pending_repeat_ = true;
    pending_ghost_settings_ = std::move(start.ghost_settings);
}

void PolicyPlayback::SetEpisodeStart(EpisodeStart hook) { pending_episode_start_ = std::move(hook); }

void PolicyPlayback::SetGhost(std::shared_ptr<TrainedPolicy> ghost, std::string ghost_name, std::string played_name) {
    pending_ghost_ = std::move(ghost);
    pending_ghost_name_ = std::move(ghost_name);
    pending_played_name_ = std::move(played_name);
}

void PolicyPlayback::Pause() {
    paused_ = true;
    std::lock_guard<std::mutex> lock(mutex_);
    if (snapshot_.state == State::Playing) snapshot_.state = State::Paused;
}

void PolicyPlayback::Resume() {
    paused_ = false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (snapshot_.state == State::Paused) snapshot_.state = State::Playing;
}

void PolicyPlayback::NewEpisode() { new_episode_ = true; }

void PolicyPlayback::Stop() {
    stop_ = true;
    if (worker_.joinable()) worker_.join();
}

PolicyPlayback::Snapshot PolicyPlayback::Get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_;
}

std::shared_ptr<TrainedPolicy> PolicyPlayback::Policy() const { return policy_; }

void PolicyPlayback::Run() {
    const auto fail = [this](const std::string& why) {
        spdlog::error("Policy playback: {}", why);
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot_.state = State::Failed;
        snapshot_.message = why;
    };
    try {
        auto& p = *policy_;
        // Act on the device the policy's networks live on (its training run's route)
        const auto activation = Device(p.device_type, p.device_id).ActivateExact(false);
        if (!activation.success) return fail("the policy's device did not start: " + activation.message);
        // The device is in use while it plays: Preferences > Devices waits, as for a training
        const ScopedActiveExecutionDeviceContext in_use;
        // Observed and policed as a training run is: the policy's device is
        // the provider target, and under Strict a provider failure stops it.
        // A preview (Trace::None) observes nothing: the training it plays
        // beside records its own trace, and the preview's calls are not that
        // training's
        const PolicyRunScopes provider_scopes(
            p.device_type, p.device_id, GetSessionExecutionPolicy().value_or(ExecutionPolicy::Compatibility),
            trace_ == Trace::Active ? &RecordNeuralDispatchForActiveTrace : nullptr);
        std::string error;
        auto batch = plugin::PluginEnvironmentRegistry::Instance().Create(
            p.config.environment_key, has_conditions_ ? settings_ : p.config.environment_settings, copies_, error);
        if (!batch) return fail(error);
        const auto& info = batch->Info();
        if (static_cast<size_t>(info.ObservationSize()) != p.config.observation_size ||
            info.ActionSize() != p.config.environment.ActionSize())
            return fail("The policy was trained on " + std::to_string(p.config.observation_size) +
                        " observed values; the environment now gives " + std::to_string(info.ObservationSize()) +
                        ": its plugin, its settings or the code of its Python terms changed since.");
        std::string show_error;
        const bool shown = batch->ShowCopy(start_, show_error);
        if (!show_error.empty()) spdlog::warn("Policy playback: {}", show_error);

        // The ghost: the same environment, with the played copy's conditions
        // where it observes the same
        std::unique_ptr<plugin::EnvironmentBatch> ghost_batch;
        bool ghost_in_view = false;
        std::string ghost_note;
        if (ghost_ && ghost_->policy) {
            auto& registry = plugin::PluginEnvironmentRegistry::Instance();
            const auto& played_settings = has_conditions_ ? settings_ : p.config.environment_settings;
            const std::string key = ghost_->config.environment_key;
            std::string ghost_error;
            const auto observation_size = [&registry, &key](const std::map<std::string, std::string>& settings) {
                plugin::PluginEnvironmentRegistry::Environment described;
                std::string describe_error;
                if (!registry.Describe(key, settings, described, describe_error)) return -1;
                return described.info.ObservationSize();
            };
            // An evaluation's start: exactly what the ghost was evaluated with
            const auto ghost_settings =
                ghost_settings_ ? ghost_settings_
                                : GhostSettings(played_settings, ghost_->config.environment_settings,
                                                static_cast<int>(ghost_->config.observation_size), observation_size,
                                                ghost_error);
            if (key != p.config.environment_key) ghost_note = "The ghost plays another environment.";
            else if (!ghost_settings) ghost_note = ghost_error;
            else if (!(ghost_batch = registry.Create(key, *ghost_settings, copies_, ghost_error))) ghost_note = ghost_error;
            // Its plugin or its Python terms may have changed since it was trained
            if (ghost_batch && (static_cast<size_t>(ghost_batch->Info().ObservationSize()) != ghost_->config.observation_size ||
                                ghost_batch->Info().ActionSize() != ghost_->config.environment.ActionSize())) {
                ghost_note = "The ghost observes " + std::to_string(ghost_->config.observation_size) +
                             " values; this environment now gives " + std::to_string(ghost_batch->Info().ObservationSize()) + ".";
                ghost_batch.reset();
            }
            if (ghost_batch) {
                std::string ghost_show_error;
                ghost_in_view = shown && ghost_batch->ShowCopyAsGhost(start_, ghost_name_, ghost_show_error);
                if (!ghost_show_error.empty()) spdlog::warn("Policy playback: {}", ghost_show_error);
                if (shown && !ghost_in_view) ghost_note = "The view does not draw a ghost; its numbers are here.";
                // Both names in the view's live numbers (the training watch labels its own)
                if (shown && !episode_start_) {
                    plugin::PluginShownCopyLabel label;
                    label.rows.push_back({"Policy", played_name_});
                    batch->LabelShownCopy(label);
                }
            } else {
                spdlog::warn("Policy playback: the ghost does not play: {}", ghost_note);
            }
        }
        Copies ghost_copies(ghost_batch.get(), start_);
        // The ghost stops (Remove the ghost, or a step that failed): the policy plays on
        const auto drop_ghost = [this, &ghost_batch, &batch, shown](const std::string& why) {
            if (!ghost_batch) return;
            std::string ignored;
            ghost_batch->ShowCopyAsGhost(-1, "", ignored);
            ghost_batch.reset();
            if (shown && !episode_start_) batch->LabelShownCopy({});  // the view's own words again
            std::lock_guard<std::mutex> lock(mutex_);
            snapshot_.ghost = false;
            snapshot_.ghost_in_view = false;
            snapshot_.ghost_note = why;
        };

        const size_t act_size = static_cast<size_t>(info.ActionSize());
        Copies copies(batch.get(), start_);
        // Before every episode: the hook may change the networks and the view's label
        const auto episode_starts = [this, &p, &batch, shown]() {
            if (!episode_start_) return;
            const auto label = episode_start_(p);
            if (label && shown) batch->LabelShownCopy(*label);
        };
        episode_starts();
        uint64_t episode_seed = has_conditions_ ? first_seed_ : p.config.ppo.seed + 1000;
        if (!batch->Reset(episode_seed, copies.obs.data(), error)) return fail(error);
        if (ghost_batch && !ghost_batch->Reset(episode_seed, ghost_copies.obs.data(), error)) drop_ghost(error);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            snapshot_.episode = 1;
            snapshot_.observation = copies.Watched(copies.obs, copies.width);
            snapshot_.shown_in_view = shown;
            snapshot_.ghost = ghost_batch != nullptr;
            snapshot_.ghost_in_view = ghost_in_view && ghost_batch;
            if (snapshot_.ghost_note.empty()) snapshot_.ghost_note = ghost_note;  // a failed Reset said its own
            snapshot_.ghost_episode = ghost_batch ? 1 : 0;
        }
        uint64_t ghost_sample_seed = (ghost_ ? ghost_->config.ppo.seed : 0) ^ 0x5A5A5A5Aull;
        uint64_t sample_seed = p.config.ppo.seed ^ 0xA5A5A5A5ull;
        bool played_waits = false, ghost_waits = false;  // repeat_: its episode ended, the other's has not
        auto next_step = std::chrono::steady_clock::now();
        while (!stop_) {
            if (remove_ghost_.exchange(false)) drop_ghost("");  // also while paused
            if (paused_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                next_step = std::chrono::steady_clock::now();
                continue;
            }
            const bool both_ended = played_waits && (ghost_waits || !ghost_batch);
            if (new_episode_.exchange(false) || both_ended) {
                episode_starts();
                if (!repeat_) ++episode_seed;
                if (!batch->Reset(episode_seed, copies.obs.data(), error)) return fail(error);
                // Both start again together, on one seed
                if (ghost_batch && !ghost_batch->Reset(episode_seed, ghost_copies.obs.data(), error)) drop_ghost(error);
                played_waits = ghost_waits = false;
                std::lock_guard<std::mutex> lock(mutex_);
                ++snapshot_.episode;
                snapshot_.step = 0;
                snapshot_.episode_return = 0.0;
                snapshot_.observation = copies.Watched(copies.obs, copies.width);
                if (ghost_batch) {
                    ++snapshot_.ghost_episode;
                    snapshot_.ghost_step = 0;
                    snapshot_.ghost_return = 0.0;
                }
            }
            const bool plays = !played_waits;
            std::vector<float> actions;
            if (plays) {
                actions = PolicyActions(p, copies.obs, copies.count, best_, ++sample_seed);
                if (!batch->Step(actions.data(), copies.out, error)) return fail(error);
            }
            if (ghost_batch && !ghost_waits) {  // the ghost's step, with its own actions
                const auto ghost_actions =
                    PolicyActions(*ghost_, ghost_copies.obs, ghost_copies.count, best_, ++ghost_sample_seed);
                if (!ghost_batch->Step(ghost_actions.data(), ghost_copies.out, error)) {
                    drop_ghost(error);
                } else {
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++snapshot_.ghost_step;
                    snapshot_.ghost_return += ghost_copies.Reward();
                    if (ghost_copies.Ended()) {
                        KeepReturn(snapshot_.ghost_returns, snapshot_.ghost_return);
                        if (repeat_) {
                            ghost_waits = true;  // its numbers stay
                        } else {
                            ++snapshot_.ghost_episode;
                            snapshot_.ghost_step = 0;
                            snapshot_.ghost_return = 0.0;
                        }
                    }
                }
            }
            // The copy started its next episode in Step
            if (plays && copies.Ended() && !repeat_) episode_starts();
            if (plays) {
                std::lock_guard<std::mutex> lock(mutex_);
                ++snapshot_.step;
                snapshot_.episode_return += copies.Reward();
                snapshot_.action = copies.Watched(actions, act_size);
                // The state the episode ended on stays on screen until the next step
                snapshot_.observation = copies.Watched(copies.Ended() ? copies.final_obs : copies.obs, copies.width);
                if (copies.Ended()) {
                    KeepReturn(snapshot_.returns, snapshot_.episode_return);
                    if (repeat_) {
                        played_waits = true;  // its numbers stay
                    } else {
                        ++snapshot_.episode;
                        snapshot_.step = 0;
                        snapshot_.episode_return = 0.0;
                    }
                }
            }
            // Pace: the environment's step time, or four times faster, or none
            const auto speed = static_cast<PlaybackSpeed>(speed_.load());
            if (speed == PlaybackSpeed::Fastest || info.step_seconds <= 0.0) {
                next_step = std::chrono::steady_clock::now();
                continue;
            }
            const double seconds = info.step_seconds / (speed == PlaybackSpeed::Times4 ? 4.0 : 1.0);
            next_step += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(seconds));
            const auto now = std::chrono::steady_clock::now();
            if (next_step > now) std::this_thread::sleep_until(next_step);
            else next_step = now;  // behind: do not race to catch up
        }
        drop_ghost("");
        batch->ShowCopy(-1, show_error);
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot_.state = State::Stopped;
        snapshot_.shown_in_view = false;
    } catch (const std::exception& e) {
        fail(std::string("the policy could not play: ") + e.what());
    }
}

}  // namespace cyxwiz::rl
