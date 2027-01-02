#pragma once

// Proximal Policy Optimization in the Engine (TOFIX195 S4.2): collects a
// rollout from N copies of an environment, computes GAE on the device and
// updates a policy network and a value network for K epochs of minibatches,
// as Stable-Baselines3's PPO does (its defaults, its loss: cyxwiz/rl/ppo.h).
// The networks are ordinary built models (IExecutableModel); updates go
// through the supervised trainer's ApplyOptimizerStep. GUI-free.

#include "../executable_model.h"
#include "../../plugin/interfaces/i_environment_provider.h"
#include "episode_terms.h"
#include "policy_parts.h"
#include "rate_schedule.h"
#include "rl_common.h"
#include "run_progress.h"
#include "training_environment.h"
#include "vec_normalize.h"

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/rl/ppo.h>
#include <cyxwiz/tensor.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {
namespace rl {

// Stable-Baselines3 PPO's defaults.
struct PpoConfig {
    int64_t total_timesteps = 100000;
    int n_steps = 2048;        // per copy, per rollout
    int batch_size = 64;
    int n_epochs = 10;
    float learning_rate = 3e-4f;
    RateSchedule rate_schedule = RateSchedule::Constant;  // how the rate moves (rate_schedule.h)
    float final_rate = 0.0f;     // where a Linear schedule ends
    float adam_epsilon = 1e-5f;
    float gamma = 0.99f;
    float gae_lambda = 0.95f;
    float max_grad_norm = 0.5f;  // over the policy, the value and log_std together; 0: off
    float log_std_init = 0.0f;
    PpoLossSettings loss;
    uint64_t seed = 0;
    // VecNormalize; its gamma is the trainer's
    bool normalize_observations = false;
    bool normalize_rewards = false;
    float clip_observations = 10.0f;
    float clip_rewards = 10.0f;
    // Stop once the last 100 episodes average at least this; NaN: run all steps
    float target_return = std::numeric_limits<float>::quiet_NaN();
};

// After each update.
struct PpoUpdateMetrics {
    int update = 0;
    int64_t timesteps = 0;
    int episodes = 0;                 // finished so far
    float mean_episode_return = 0.0f; // over the last 100 episodes (NaN before the first)
    float mean_episode_length = 0.0f;
    float learning_rate = 0.0f;       // the rate its gradient steps were taken with
    float loss = 0.0f;
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float entropy_loss = 0.0f;
    float approx_kl = 0.0f;
    float clip_fraction = 0.0f;
    float explained_variance = 0.0f;
    float std = 0.0f;                 // mean action standard deviation (Gaussian)
    float steps_per_second = 0.0f;
    bool reached_target = false;      // the run stops after this update
    // How this update ran, part by part: the networks first ("fused
    // small-network kernels (<provider>)" or "ArrayFire operations (<why>)"),
    // then the Adam step and PPO's sample, loss and GAE, each with the
    // provider that ran it or ArrayFire (FormatComputePath)
    std::string compute_path;
    // The same as data: the networks, then each op
    std::vector<ComputePathPart> compute_parts;
    // "<name>. <fix>" when the networks are on ArrayFire because a provider
    // is missing and can be supplied; empty otherwise (NetworkRoute)
    std::string missing_provider;
    // The environment batch's own numbers at this update (a curriculum's
    // level, how many episodes fell; IEnvironmentBatch::Stats), for the dashboard
    std::vector<plugin::PluginEnvironmentStat> environment_stats;
    // For an environment that names them: each reward term's part of an episode's
    // return and how episodes ended, over the same last 100 episodes as the mean
    // return (the parts add up to it). Empty otherwise, and before the first
    // episode ends.
    std::vector<RewardTermPart> reward_terms;
    std::vector<EpisodeEnding> endings;
};

// Stable-Baselines3's MlpPolicy initialisation (ortho_init): every weight
// matrix orthogonal with gain sqrt 2, the last one (the output layer) with
// output_gain (0.01 for a policy, 1 for a value network), biases zero. Draws
// from the current ArrayFire random engine.
void InitializeLikeStableBaselines3(IExecutableModel& model, float output_gain);

// What a run of PpoTrainer leaves to play or save: the networks, the log
// standard deviation, the observation statistics and the optimizers' states
// ("policy", "value", and "log_std" for a continuous policy).
struct PpoTrainedState {
    std::unique_ptr<IExecutableModel> policy;
    std::unique_ptr<IExecutableModel> value;
    Tensor log_std;
    std::unique_ptr<VecNormalize> normalizer;
    std::map<std::string, OptimizerState> optimizers;
};

// The policy as it is between two updates (a training preview, TOFIX212 P5):
// its parameters, the log standard deviations and the observation statistics,
// copied so the trainer goes on changing its own.
struct PpoPolicyCopy {
    std::map<std::string, Tensor> parameters;
    Tensor log_std;                            // empty for a discrete policy
    std::unique_ptr<VecNormalize> normalizer;
};

class PpoTrainer {
public:
    // policy: observations [B, obs] -> means [B, A] (continuous) or logits [B, K] (discrete);
    // value: observations [B, obs] -> [B, 1].
    PpoTrainer(TrainingEnvironment environment, std::unique_ptr<IExecutableModel> policy,
               std::unique_ptr<IExecutableModel> value, PpoConfig config);
    ~PpoTrainer();

    // Before Train: a run that goes on, instead of a new one. `state`: what
    // its checkpoint holds (its networks were given to the constructor),
    // `progress`: where it was. False with the reason when they do not fit.
    bool ContinueFrom(PpoTrainedState state, RunProgress progress, std::string& error);
    // Before Train: note where the run is after each update (Progress), which
    // saves the environment's copies when it can
    void KeepProgress() { keep_progress_ = true; }
    // Where the run was after its last update, with the networks and
    // statistics of Parts: from on_update, or after Train. Null before the
    // first update and without KeepProgress.
    const RunProgress* Progress() const { return progress_ ? &*progress_ : nullptr; }
    // The networks, statistics and optimizers now (from on_update, or after
    // Train, on the thread that trains). optimizers false: without their
    // states, which a copy to play does not need.
    bool Parts(PolicyParts& out, std::string& error, bool optimizers = true);

    // Runs to total_timesteps, or until Stop, which undoes the update it
    // cuts: the run ends as it was after the last one it reported. False with
    // the reason on an environment or device failure. After two of them the
    // networks, the optimizers and the observation and reward statistics are
    // as they were after the last good update (TakeTrained gives them), and
    // EndedWithSoundNetworks is true:
    // - an update's gradient became NaN or infinite (EndedOnNonFiniteGradient):
    //   that update is undone;
    // - the environment failed a step (EndedOnFailedStep): the rollout it was
    //   in is left out, as a Stop leaves one out.
    bool Train(const std::function<void(const PpoUpdateMetrics&)>& on_update, std::string& error);
    bool EndedOnNonFiniteGradient() const { return ended_on_nonfinite_gradient_; }
    bool EndedOnFailedStep() const { return ended_on_failed_step_; }
    bool EndedWithSoundNetworks() const { return ended_on_nonfinite_gradient_ || ended_on_failed_step_; }
    // Before Train: called once, on the thread that trains, when the run has
    // all it starts from (its statistics and copies put back, or its first
    // reset done) and before its first step. False from it, with the reason,
    // ends Train there.
    void BeforeFirstStep(std::function<bool(std::string&)> hook) { before_first_step_ = std::move(hook); }

    void Stop() { stop_ = true; }
    void Pause() { paused_ = true; }
    void Resume() { paused_ = false; }
    // Where Train says which part of an update it is in: false while it
    // collects the rollout, true while it learns from it (the canvas).
    void ReportPartTo(std::atomic<bool>* learning) { learning_ = learning; }

    // Moves out what Train left (once, after Train). False with the reason
    // when Train never started or an optimizer's state cannot be exported.
    bool TakeTrained(PpoTrainedState& out, std::string& error);
    // A copy of the policy now. Call between updates (from on_update), on the
    // thread that trains. False before Train set the networks up.
    bool CopyPolicy(PpoPolicyCopy& out, std::string& error);

private:
    bool CheckSetup(std::string& error) const;

    TrainingEnvironment environment_;
    std::unique_ptr<IExecutableModel> policy_;
    std::unique_ptr<IExecutableModel> value_;
    PpoConfig config_;
    Tensor log_std_;
    std::unique_ptr<Optimizer> policy_optimizer_;
    std::unique_ptr<Optimizer> value_optimizer_;
    std::unique_ptr<Optimizer> log_std_optimizer_;
    std::unique_ptr<VecNormalize> normalizer_;
    // The networks as whole-network kernels, while the provider serves them
    std::unique_ptr<FusedMlp> policy_fused_;
    std::unique_ptr<FusedMlp> value_fused_;
    NetworkRoute network_route_;  // the worker's own; each update carries its words (compute_path)
    std::atomic<bool> stop_{false};
    std::atomic<bool> paused_{false};
    std::atomic<bool>* learning_ = nullptr;  // ReportPartTo
    bool ended_on_nonfinite_gradient_ = false;
    bool ended_on_failed_step_ = false;
    std::function<bool(std::string&)> before_first_step_;  // BeforeFirstStep
    std::unique_ptr<VecNormalize> continue_normalizer_;  // ContinueFrom's, until Train
    std::optional<RunProgress> continue_;                // the same
    bool keep_progress_ = false;
    std::optional<RunProgress> progress_;
};

}  // namespace rl
}  // namespace cyxwiz
