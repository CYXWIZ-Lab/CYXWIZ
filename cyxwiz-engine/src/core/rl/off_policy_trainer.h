#pragma once

// The off-policy training loop (TOFIX216), as Stable-Baselines3 2.7's
// OffPolicyAlgorithm runs SAC, TD3 and DQN: uniform random actions (DQN:
// random choices) until learning_starts, then the learner's exploring
// actions; each step's transitions into a replay buffer on the training
// device (an ended copy's next observation is its final one; a choice kept as
// one value), then the learner's AfterStep (SB3's _on_step); every train_freq
// steps, gradient_steps updates of the learner from minibatches drawn from
// it; a report every report_every environment steps. The learner (SacLearner,
// Td3Learner, DqnLearner) holds the networks and its algorithm's update.
// GUI-free.

#include "../executable_model.h"
#include "episode_terms.h"
#include "policy_parts.h"
#include "policy_health.h"
#include "rate_schedule.h"
#include "rl_common.h"
#include "replay_buffer.h"
#include "run_progress.h"
#include "training_environment.h"
#include "vec_normalize.h"

#include <cyxwiz/optimizers/optimizer_base.h>
#include <cyxwiz/tensor.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

// The loop's own settings, SB3's names; each algorithm's config gives them.
struct OffPolicySettings {
    int64_t total_timesteps = 1000000;
    int64_t buffer_size = 1000000;
    int64_t learning_starts = 100;
    int batch_size = 256;
    float learning_rate = 3e-4f;
    RateSchedule rate_schedule = RateSchedule::Constant;
    float final_rate = 0.0f;
    int train_freq = 1;
    int gradient_steps = 1;
    float gamma = 0.99f;  // VecNormalize's reward discount (observations only here)
    uint64_t seed = 1;
    bool normalize_observations = false;
    float target_return = std::numeric_limits<float>::quiet_NaN();  // NaN: no early stop
    int64_t report_every = 1000;
};

// The loop's settings of a SAC, TD3 or DQN config (each names them as the loop does)
template <class Config>
OffPolicySettings LoopSettings(const Config& c) {
    OffPolicySettings s;
    s.total_timesteps = c.total_timesteps;
    s.buffer_size = c.buffer_size;
    s.learning_starts = c.learning_starts;
    s.batch_size = c.batch_size;
    s.learning_rate = c.learning_rate;
    s.rate_schedule = c.rate_schedule;
    s.final_rate = c.final_rate;
    s.train_freq = c.train_freq;
    s.gradient_steps = c.gradient_steps;
    s.gamma = c.gamma;
    s.seed = c.seed;
    s.normalize_observations = c.normalize_observations;
    s.target_return = c.target_return;
    s.report_every = c.report_every;
    return s;
}


// Reported every report_every environment steps (and at the end, or at a
// Stop), the losses averaged over the gradient steps since the last report.
struct OffPolicyUpdateMetrics {
    int report = 0;
    int64_t timesteps = 0;
    int64_t updates = 0;               // gradient steps so far
    bool learning = false;             // past learning_starts
    int episodes = 0;
    float mean_episode_return = 0.0f;  // over the last 100 episodes (NaN before the first)
    float mean_episode_length = 0.0f;
    // The rate the optimizers hold: the last gradient steps', or before the first
    // the one the run starts with (TD3's actor is below it in its warm-up)
    float learning_rate = 0.0f;
    float critic_loss = 0.0f;          // the Q networks' loss (DQN: its Huber loss)
    float actor_loss = 0.0f;
    float mean_q = 0.0f;               // the critics' value of the actor's actions (DQN: of the chosen ones)
    float exploration_rate = 0.0f;     // DQN: the share of random choices now (epsilon)
    float ent_coef = 0.0f;             // SAC: the entropy weight
    float ent_coef_loss = 0.0f;        // SAC, when the weight is learned
    int64_t buffer_size = 0;
    int64_t buffer_capacity = 0;
    uint64_t buffer_bytes = 0;         // the whole table on the device
    float steps_per_second = 0.0f;
    bool reached_target = false;       // the run stops after this report
    // How the run computes: the networks, then the Adam step, each with the
    // provider that runs it or ArrayFire with the reason (FormatComputePath)
    std::string compute_path;
    std::vector<ComputePathPart> compute_parts;  // the same as data
    // "<name>. <fix>" when the networks are on ArrayFire because a provider
    // is missing and can be supplied; empty otherwise (NetworkRoute)
    std::string missing_provider;
    std::vector<plugin::PluginEnvironmentStat> environment_stats;
    // For an environment that names them: each reward term's part of an episode's
    // return and how episodes ended, over the same last 100 episodes as the mean
    // return (the parts add up to it). Empty otherwise, and before the first
    // episode ends.
    std::vector<RewardTermPart> reward_terms;
    std::vector<EpisodeEnding> endings;
    std::optional<PolicyHealth> policy_health;  // absent without a fresh actor update
};

// Device outputs already produced by the latest actor update and its two
// critic passes. Transient only, never used for optimization or checkpointing.
struct PolicyHealthSample {
    Tensor actions, first, second;
    std::optional<PolicyHealth> Take();
};

// An algorithm's networks and update, driven by OffPolicyLoop. Every random
// draw comes from next_seed, in the loop's order, so a seed gives one run.
class OffPolicyLearner {
public:
    using NextSeed = std::function<uint64_t()>;
    virtual ~OffPolicyLearner() = default;

    // Actions to explore with, for observations [N, obs] (past the random
    // steps): in [-1, 1] [N, A] for continuous actions; for a choice of
    // actions, N choice indices (as floats)
    virtual Tensor Explore(const Tensor& observations, const NextSeed& next_seed) = 0;
    // The random steps' uniform actions [N, A] as the environment gets them:
    // as they are, unless the learner adds its exploration noise to them too
    // (TD3, as SB3 does)
    virtual Tensor Warmup(const Tensor& actions, const NextSeed& /*next_seed*/) { return actions; }
    // After each step of the copies, its transitions stored (SB3's _on_step):
    // timesteps, the environment steps so far; vector_steps, the steps of the
    // copies so far. DQN moves its target network and its epsilon here.
    virtual void AfterStep(int64_t /*timesteps*/, int64_t /*vector_steps*/) {}
    // One gradient step on a replay batch; gradient_step counts within this
    // training call (SB3's train(), whose counters some settings follow)
    virtual void Learn(const ReplayBuffer::Batch& batch, int gradient_step, const NextSeed& next_seed) = 0;
    // The learning rate of every one of its optimizers, from here on. The loop
    // sets it before each round of gradient steps when its schedule moves the
    // rate, and never otherwise.
    virtual void SetLearningRate(double rate) = 0;
    // The rate its optimizers hold
    virtual double LearningRate() const = 0;
    // The losses averaged over the gradient steps since the last report into
    // metrics (left as they are when there were none), then starts again
    virtual void Report(OffPolicyUpdateMetrics& metrics) = 0;
    // Every tensor it trains: its networks' parameters, their targets' and
    // its own loose ones. The loop reads them once per report, before the
    // report is given, so that no report, checkpoint or kept policy holds a
    // NaN or an infinity.
    virtual std::vector<Tensor> Weights() const = 0;
    // Its own counts, for a run that goes on later
    virtual LearnerCounters Counters() const { return {}; }
    virtual void RestoreCounters(const LearnerCounters& /*counters*/) {}
    // How the networks run, and why when that is not a provider
    virtual const NetworkRoute& Route() const = 0;
    // Whether its optimizers still step together on the provider, and why not
    virtual const AdamRoute& Adam() const = 0;
    // Its words: "fused small-network kernels (<provider>)" or "ArrayFire
    // operations (<why>)"
    const std::string& NetworkPath() const { return Route().text; }
};

// The environment and the loop's settings every off-policy learner needs:
// continuous, bounded actions (choices: a choice of actions, DQN's); counts of
// at least 1 (the random steps first at least 0); a schedule that can move the
// learning rate. algorithm names it in the reasons ("SAC").
bool CheckOffPolicySetup(const TrainingEnvironment& environment, const OffPolicySettings& settings,
                         const std::string& algorithm, std::string& error, bool choices = false);

class OffPolicyLoop {
public:
    using ReplayFill = std::function<bool(ReplayBuffer& buffer, std::string& error)>;

    OffPolicyLoop(TrainingEnvironment environment, OffPolicySettings settings, std::string algorithm);

    const TrainingEnvironment& Environment() const { return environment_; }
    const OffPolicySettings& Settings() const { return settings_; }
    const std::string& Algorithm() const { return algorithm_; }

    // Runs to total_timesteps, the target return, or a Stop. False with the
    // reason on an environment or device failure (the replay buffer not
    // fitting included), and on a number that is NaN or infinite:
    // - a step the environment failed (EndedOnFailedStep), or a number it
    //   gave that is not finite: an observation, a reward, what a copy ended
    //   on (EndedOnEnvironmentNumber). That step is not counted: nothing of it
    //   reaches the replay buffer, the statistics or the networks. The run
    //   reports where it is, as at a Stop, but without its copies (they are in
    //   no known state, or one of them holds that number: a run that goes on
    //   from there starts new episodes), and EndedWithSoundNetworks is true:
    //   the networks are sound, and as the last report says. A reset that
    //   fails or gives such a number (the run's first, or the one a run goes
    //   on with) ends the run before a step, with nothing to keep.
    // - one of the learner's: in its actions (looked at before the
    //   environment gets them) or in its weights (read once per report,
    //   before the report is given). The run ends without another report, so
    //   nothing that follows its last one is kept.
    // Call CheckOffPolicySetup first.
    bool Run(OffPolicyLearner& learner, const std::function<void(const OffPolicyUpdateMetrics&)>& on_report,
             std::string& error);
    bool EndedOnEnvironmentNumber() const { return ended_on_environment_number_; }
    bool EndedOnFailedStep() const { return ended_on_failed_step_; }
    bool EndedWithSoundNetworks() const { return ended_on_environment_number_ || ended_on_failed_step_; }
    // Before Run: called once, on the thread that trains, when the run has
    // all it starts from (its replay buffer filled, its statistics and copies
    // put back, or its first reset done) and before its first step or
    // gradient step. False from it, with the reason, ends Run there.
    void BeforeFirstStep(std::function<bool(std::string&)> hook) { before_first_step_ = std::move(hook); }
    // Before Run: a run that goes on where `progress` left it, with the
    // observation statistics of `normalizer`. replay: puts its transitions
    // back into the buffer, which is empty.
    void ContinueFrom(RunProgress progress, std::unique_ptr<VecNormalize> normalizer, ReplayFill replay);
    // Before Run: note where the run is at each report (Progress), which
    // saves the environment's copies when it can
    void KeepProgress() { keep_progress_ = true; }
    // Where the run is at its last report, a Stop's included: from on_report,
    // or after Run. Null before the first and without KeepProgress.
    const RunProgress* Progress() const { return progress_ ? &*progress_ : nullptr; }
    // The run's replay buffer (null before Run)
    const ReplayBuffer* Buffer() const { return buffer_.get(); }

    void Stop() { stop_ = true; }
    void Pause() { paused_ = true; }
    void Resume() { paused_ = false; }

    // The observation statistics a run used (null before Run)
    const VecNormalize* Normalizer() const { return normalizer_.get(); }
    std::unique_ptr<VecNormalize> TakeNormalizer() { return std::move(normalizer_); }

private:
    TrainingEnvironment environment_;
    OffPolicySettings settings_;
    std::string algorithm_;
    std::unique_ptr<VecNormalize> normalizer_;
    std::unique_ptr<ReplayBuffer> buffer_;
    std::optional<RunProgress> continue_;                // ContinueFrom's, until Run
    std::unique_ptr<VecNormalize> continue_normalizer_;  // the same
    ReplayFill continue_replay_;                         // the same
    bool keep_progress_ = false;
    std::optional<RunProgress> progress_;
    bool ended_on_environment_number_ = false;
    bool ended_on_failed_step_ = false;
    std::function<bool(std::string&)> before_first_step_;  // BeforeFirstStep
    std::atomic<bool> stop_{false};
    std::atomic<bool> paused_{false};
};

// An off-policy learner's actor as it is between two reports (a training
// preview), with the observation statistics
struct ActorCopy {
    std::map<std::string, Tensor> parameters;
    std::unique_ptr<VecNormalize> normalizer;
};

// ---- Pieces the learners share

// PyTorch's default nn.Linear initialisation, which SB3's SAC and TD3 keep:
// every weight and bias uniform in +-1/sqrt(fan_in). Draws from the current
// ArrayFire random engine.
void InitializeLikeTorchLinear(IExecutableModel& model);
// SB3's optimizer for the off-policy learners: th.optim.Adam with its defaults
std::unique_ptr<Optimizer> OffPolicyAdam(float learning_rate);
// A network's parameters copied into its target
void CopyParameters(IExecutableModel& from, IExecutableModel& to);
// target = (1 - tau) * target + tau * network, parameter by parameter
void PolyakUpdate(IExecutableModel& network, IExecutableModel& target, float tau);
// The first value of a device tensor
float FirstValue(const Tensor& t);
// The parameters of every one of the networks (OffPolicyLearner::Weights)
std::vector<Tensor> NetworkWeights(const NamedNetworks& networks);

// One Adam step for each of several networks (or loose tensors, as SAC's log
// entropy weight): in one launch when the device's provider steps Adam
// (AdamOptimizer::StepTogether), else each through ApplyOptimizerStep.
// adam: whether to try one launch; cleared, for good, with why, when it
// cannot (refused before any provider call, or the call failed).
// max_grad_norm > 0: all the gradients' global norm clipped to it first
// (clip_grad_norm_, DQN's).
struct OffPolicyUpdate {
    Optimizer* optimizer;
    IExecutableModel* model;                    // its parameters, or (null)
    std::map<std::string, Tensor>* parameters;  // these, updated in place
    std::map<std::string, Tensor>* gradients;
};
// planned_tensors: the count joint_adam_steps.h gives for this step, from the
// learner's real networks; the step's own tensor count is checked against it
// (NoteJointAdamStep), so the placement plan and the run ask the same question.
void StepOffPolicyOptimizers(const std::vector<OffPolicyUpdate>& updates, AdamRoute& adam, const char* learner,
                              size_t planned_tensors, float max_grad_norm = 0.0f);

// ---- The trainer around a learner

// What SacTrainer, Td3Trainer and DqnTrainer share: the loop, the networks
// until Train hands them to the learner, Stop / Pause / Resume and what a run
// leaves. Each trainer checks its own setup and builds its own learner;
// TrainedState holds networks, normalizer and optimizers.
template <class Learner, class Networks, class Config, class TrainedState>
class OffPolicyTrainer {
public:
    virtual ~OffPolicyTrainer() = default;

    // Runs to total_timesteps, the target return, or a Stop. False with the
    // reason on an environment or device failure (the replay buffer not
    // fitting included), and on a number that is NaN or infinite
    // (OffPolicyLoop::Run says what is left then).
    bool Train(const std::function<void(const OffPolicyUpdateMetrics&)>& on_report, std::string& error) {
        error.clear();
        if (!CheckSetup(error)) return false;
        try {
            // A new learner copies its networks into their targets; a run that
            // goes on has targets of its own
            std::map<std::string, std::map<std::string, Tensor>> saved;
            if (continue_)
                for (const auto& [name, network] : networks_.Named())
                    for (const auto& [key, tensor] : network->GetParameters()) saved[name][key] = tensor.Clone();
            learner_ = MakeLearner(std::move(networks_));
            if (continue_) {
                for (const auto& [name, network] : learner_->Networks().Named()) network->SetParameters(saved.at(name));
                if (!learner_->ImportOptimizers(continue_->optimizers, error)) return false;
                learner_->RestoreCounters(continue_counters_);
                GiveMore(*learner_, *continue_);
                continue_.reset();
            }
        } catch (const std::exception& e) {
            error = loop_.Algorithm() + " training failed: " + e.what();
            return false;
        }
        return loop_.Run(*learner_, on_report, error);
    }

    // Before Train: a run that goes on, instead of a new one. `state`: what its
    // checkpoint holds (its networks were given to the constructor),
    // `progress`: where it was, `replay`: OffPolicyLoop::ContinueFrom's.
    // False with the reason when they do not fit.
    bool ContinueFrom(TrainedState state, RunProgress progress, OffPolicyLoop::ReplayFill replay, std::string& error) {
        if (!state.normalizer) {
            error = "the saved run has no observation statistics";
            return false;
        }
        continue_counters_ = progress.learner;
        loop_.ContinueFrom(std::move(progress), std::move(state.normalizer), std::move(replay));
        continue_ = std::move(state);
        return true;
    }
    // The networks, statistics and optimizers now (from on_report, or after
    // Train, on the thread that trains). optimizers false: without their
    // states, which a copy to play does not need.
    bool Parts(PolicyParts& out, std::string& error, bool optimizers = true) {
        if (!learner_ || !loop_.Normalizer()) {
            error = loop_.Algorithm() + " has no policy to keep yet.";
            return false;
        }
        out = {};
        out.networks = learner_->Networks().Named();
        out.normalizer = loop_.Normalizer();
        MoreParts(*learner_, out);
        return !optimizers || learner_->ExportOptimizers(out.optimizers, error);
    }

    void Stop() { loop_.Stop(); }
    void Pause() { loop_.Pause(); }
    void Resume() { loop_.Resume(); }

    // Its loop (a run stops, pauses and resumes it there)
    OffPolicyLoop& Loop() { return loop_; }

    // Moves out what Train left (once, after Train). False with the reason.
    bool TakeTrained(TrainedState& out, std::string& error) {
        if (!learner_ || !loop_.Normalizer()) {
            error = loop_.Algorithm() + " has not trained a policy.";
            return false;
        }
        std::map<std::string, OptimizerState> optimizers;
        if (!learner_->ExportOptimizers(optimizers, error)) return false;
        out.optimizers = std::move(optimizers);
        TakeMore(*learner_, out);
        out.networks = std::move(learner_->Networks());
        out.normalizer = loop_.TakeNormalizer();
        learner_.reset();
        return true;
    }

    // A copy of the policy network now (the actor; DQN's Q network). Call
    // from on_report, on the thread that trains.
    bool CopyPolicy(ActorCopy& out, std::string& error) {
        if (!learner_ || !loop_.Normalizer()) {
            error = loop_.Algorithm() + " has no policy to copy yet.";
            return false;
        }
        out.parameters.clear();
        for (const auto& [name, tensor] : (learner_->Networks().*policy_)->GetParameters())
            out.parameters[name] = tensor.Clone();
        out.normalizer = std::make_unique<VecNormalize>(*loop_.Normalizer());
        return true;
    }

protected:
    // Which of the networks a preview copies
    using PolicyNetwork = std::unique_ptr<IExecutableModel> Networks::*;

    OffPolicyTrainer(TrainingEnvironment environment, Networks networks, Config config, std::string algorithm,
                     PolicyNetwork policy)
        : loop_(std::move(environment), LoopSettings(config), std::move(algorithm)), networks_(std::move(networks)),
          config_(std::move(config)), policy_(policy) {}

    // The trainer's own rules on its networks and config (CheckOffPolicySetup's among them)
    virtual bool CheckSetup(std::string& error) const = 0;
    // Its learner on the networks; throws when it cannot be built
    virtual std::unique_ptr<Learner> MakeLearner(Networks networks) = 0;
    // What the learner leaves besides the networks and optimizers (SAC: its entropy weight)
    virtual void TakeMore(Learner& /*learner*/, TrainedState& /*out*/) {}
    // The same given back to a learner that goes on, and named for its policy file
    virtual void GiveMore(Learner& /*learner*/, const TrainedState& /*state*/) {}
    virtual void MoreParts(Learner& /*learner*/, PolicyParts& /*out*/) {}

    OffPolicyLoop loop_;
    Networks networks_;  // until Train hands them to the learner
    Config config_;

private:
    PolicyNetwork policy_;
    std::unique_ptr<Learner> learner_;
    std::optional<TrainedState> continue_;  // ContinueFrom's, until Train
    LearnerCounters continue_counters_;
};

}  // namespace cyxwiz::rl
