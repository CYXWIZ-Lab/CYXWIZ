// A run that stopped goes on where it was (core/rl/run_progress): PPO, SAC,
// TD3 and DQN, each stopped half-way and continued by a new trainer from what
// the first one left, end with the weights, optimizers and statistics of a run
// that was never stopped, bit for bit, when the environment can save its copies.
// The stop comes between two updates, in the middle of a rollout or in the
// middle of the learning (with Dropout in the networks). An environment that
// cannot save its copies starts new episodes and the run's counts go on. All of
// it once more with a learning rate that goes down: every update's rate is
// Stable-Baselines3's, on all of a learner's optimizers, and a longer run moves
// it. What does not fit the run is refused. The replay buffer's transitions leave and
// come back whole, also past its capacity.
//
//   test_rl_run_progress
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "../src/core/executable_model.h"
#include "../src/core/rl/dqn_trainer.h"
#include "../src/core/rl/ppo_trainer.h"
#include "../src/core/rl/sac_trainer.h"
#include "../src/core/rl/td3_trainer.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/test_device_selection.h"

#include <arrayfire.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

std::vector<float> Host(const Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

// ---------------------------------------------------------------- the environment

// A point on a line to push onto a target: an episode ends on it (terminated,
// named), past 1.4 (terminated, unnamed) or after 15 steps. Two reward terms.
// Its actions are a push in [-1, 1], or a choice of left, nothing and right.
struct World {
    std::vector<float> x, target;
    std::vector<int32_t> t;
    uint64_t rng = 1;
    std::function<void()> on_step;  // a test's own, before each step

    float Uniform() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<float>((rng >> 40) & 0xFFFFFF) / float(0xFFFFFF) * 2.0f - 1.0f;
    }
    void Start(size_t i) {
        x[i] = Uniform();
        target[i] = Uniform();
        t[i] = 0;
    }
};

// A check's own: the environment refuses its saved copies back, and how often it was reset
bool g_refuses_copies = false;
int g_resets = 0;
// A check's own: every run's learning rate goes down to kFinalRate, its total steps are this many times the
// usual, and an off-policy run reports this often
bool g_linear = false;
int g_longer = 1;
int64_t g_report_every = 200;
constexpr float kRate = 1e-3f, kFinalRate = 2e-4f;

rl::TrainingEnvironment Reach(std::shared_ptr<World> w, int copies, bool choice, bool can_save) {
    w->x.resize(copies);
    w->target.resize(copies);
    w->t.resize(copies);
    rl::TrainingEnvironment env;
    env.info.id = env.info.name = "Reach";
    env.info.observation = {{"State", 2}};
    env.info.actions.resize(1);
    if (choice) env.info.actions[0].choices = 3;
    else {
        env.info.actions[0].low = -1.0f;
        env.info.actions[0].high = 1.0f;
    }
    env.info.max_episode_steps = 15;
    env.info.reward_terms = {{"distance", ""}, {"push", ""}};
    env.info.endings = {"on target"};
    env.count = copies;
    env.reset = [w](uint64_t seed, float* obs, std::string&) {
        ++g_resets;
        w->rng = seed * 2654435761ull + 1;
        for (size_t i = 0; i < w->x.size(); ++i) {
            w->Start(i);
            obs[2 * i] = w->x[i];
            obs[2 * i + 1] = w->target[i];
        }
        return true;
    };
    env.step = [w, choice](const float* actions, const plugin::PluginEnvironmentStepBuffers& out, std::string&) {
        if (w->on_step) w->on_step();
        for (size_t i = 0; i < w->x.size(); ++i) {
            const float push = choice ? actions[i] - 1.0f : std::clamp(actions[i], -1.0f, 1.0f);
            w->x[i] += 0.2f * push;
            const float distance = std::abs(w->x[i] - w->target[i]);
            out.reward_terms[2 * i] = -distance;
            out.reward_terms[2 * i + 1] = -0.01f * push * push;
            out.rewards[i] = out.reward_terms[2 * i] + out.reward_terms[2 * i + 1];
            const bool there = distance < 0.02f, lost = std::abs(w->x[i]) > 1.4f;
            out.terminated[i] = there || lost;
            out.ended_by[i] = there ? 0 : -1;
            out.truncated[i] = ++w->t[i] >= 15 && !out.terminated[i];
            if (out.terminated[i] || out.truncated[i]) {
                out.final_observations[2 * i] = w->x[i];
                out.final_observations[2 * i + 1] = w->target[i];
                w->Start(i);
            }
            out.observations[2 * i] = w->x[i];
            out.observations[2 * i + 1] = w->target[i];
        }
        return true;
    };
    if (!can_save) return env;
    env.save = [w](std::vector<uint8_t>& state, std::string&) {
        const size_t n = w->x.size();
        state.resize(8 + 12 * n);
        std::memcpy(state.data(), &w->rng, 8);
        std::memcpy(state.data() + 8, w->x.data(), 4 * n);
        std::memcpy(state.data() + 8 + 4 * n, w->target.data(), 4 * n);
        std::memcpy(state.data() + 8 + 8 * n, w->t.data(), 4 * n);
        return true;
    };
    env.restore = [w](const std::vector<uint8_t>& state, std::string& error) {
        if (g_refuses_copies) {
            error = "its plugin changed";
            return false;
        }
        const size_t n = w->x.size();
        if (state.size() != 8 + 12 * n) {
            error = "another number of copies";
            return false;
        }
        std::memcpy(&w->rng, state.data(), 8);
        std::memcpy(w->x.data(), state.data() + 8, 4 * n);
        std::memcpy(w->target.data(), state.data() + 8 + 4 * n, 4 * n);
        std::memcpy(w->t.data(), state.data() + 8 + 8 * n, 4 * n);
        return true;
    };
    return env;
}

// ---------------------------------------------------------------- the networks

// An identity layer that tells the test when its network learns, so that a
// Stop can land in the middle of an update
std::function<void()> g_on_learning_forward;
class WatchModule : public Module {
public:
    Tensor Forward(const Tensor& input) override {
        if (IsTraining() && g_on_learning_forward) g_on_learning_forward();
        return input;
    }
    Tensor Backward(const Tensor& grad_output) override { return grad_output; }
    std::string GetName() const override { return "Watch"; }
};

struct Net {
    bool dropout = false;
    bool watch = false;
};

// Dense - tanh [- Dropout] - Dense [- tanh] [- Watch]
std::unique_ptr<IExecutableModel> Mlp(size_t in, size_t out, Net net, bool tanh = false) {
    auto model = std::make_shared<SequentialModel>();
    model->Add<LinearModule>(in, 24);
    model->Add<TanhModule>();
    if (net.dropout) model->Add<DropoutModule>(0.1f);
    model->Add<LinearModule>(24, out);
    if (tanh) model->Add<TanhModule>();
    if (net.watch) model->Add<WatchModule>();
    auto executable = std::make_unique<SequentialExecutableModel>(model);
    rl::InitializeLikeTorchLinear(*executable);
    return executable;
}

// A tensor's bytes, whatever its type (an optimizer counts its steps in whole numbers)
std::vector<uint8_t> Bytes(const Tensor& t) {
    const auto* data = static_cast<const uint8_t*>(t.ReadData());
    return std::vector<uint8_t>(data, data + t.NumBytes());
}

using Weights = std::map<std::string, std::vector<uint8_t>>;

Weights Read(const rl::PolicyParts& parts) {
    Weights out;
    for (const auto& [name, network] : parts.networks)
        for (const auto& [key, tensor] : network->GetParameters()) out[std::string(name) + "." + key] = Bytes(tensor);
    for (const auto& [name, tensor] : parts.tensors) out[name] = Bytes(tensor);
    for (const auto& [name, state] : parts.optimizers)
        for (const auto& [key, tensor] : state.tensors) out["optimizer " + std::string(name) + "." + key] = Bytes(tensor);
    const auto stats = [&out](const char* name, const rl::RunningMeanStd& s) {
        for (const auto* values : {&s.mean, &s.var}) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(values->data());
            out[std::string(name) + (values == &s.mean ? " mean" : " var")].assign(
                bytes, bytes + values->size() * sizeof(double));
        }
    };
    stats("observations", parts.normalizer->ObservationStats());
    stats("returns", parts.normalizer->ReturnStats());
    return out;
}

// Each optimizer's learning rate
std::map<std::string, double> Rates(const rl::PolicyParts& parts) {
    std::map<std::string, double> out;
    for (const auto& [name, state] : parts.optimizers) out[name] = state.learning_rate;
    return out;
}

// What a report said of the learning rate, and what each optimizer held then
struct RateSeen {
    int64_t steps = 0;
    int64_t updates = 0;  // gradient steps (off-policy)
    float reported = 0.0f;
    std::map<std::string, double> held;
};

// The names whose bits differ
std::string Differences(const Weights& a, const Weights& b) {
    std::string out;
    if (a.size() != b.size()) out += "another number of tensors; ";
    for (const auto& [name, values] : a) {
        const auto other = b.find(name);
        if (other == b.end() || values != other->second) out += name + "; ";
    }
    return out;
}

// What a run ended with
struct End {
    bool ok = false;
    std::string error;
    Weights weights;
    int64_t timesteps = 0;
    int episodes = 0, reports = 0;
    float mean_return = 0.0f;
    std::vector<rl::RewardTermPart> terms;
    bool cut_as_meant = true;  // the Stop came where the test wanted it
    std::vector<RateSeen> rates;              // at each report
    std::map<std::string, double> last_held;  // what the optimizers are left with

    template <class Trainer>
    void SeeRate(Trainer& trainer, int64_t steps, int64_t updates, float reported) {
        rl::PolicyParts parts;
        std::string why;
        Check(trainer.Parts(parts, why), "the optimizers can be read at a report: " + why);
        rates.push_back({steps, updates, reported, Rates(parts)});
    }
};

enum class Cut {
    Never,
    BetweenUpdates,  // from the report of the half-way update
    InARollout,      // from the environment, some steps after it
    WhileLearning,   // from a network, in the first gradient step after it (its networks have the Watch layer)
    AtTheEnd,        // the same in the run's last update, or its last training call: what goes on only ends it
};
const char* Name(Cut cut) {
    return cut == Cut::BetweenUpdates ? "between updates"
           : cut == Cut::InARollout   ? "in a rollout"
           : cut == Cut::AtTheEnd     ? "at the end"
                                      : "while learning";
}

// ---------------------------------------------------------------- PPO

struct PpoLeft {
    rl::PpoTrainedState state;
    rl::RunProgress progress;
};

struct PpoCase {
    bool choice = false;
    bool can_save = true;
    Net net{};  // {}: a case may name some members only (GCC warns of one without a default that is left out)
    int copies = 4;
};

constexpr int64_t kPpoSteps = 4 * 32 * 10;  // ten updates of four copies

End TrainPpo(const PpoCase& c, Cut cut, PpoLeft* left, PpoLeft* from) {
    rl::PpoConfig config;
    config.total_timesteps = kPpoSteps * g_longer;
    config.n_steps = 32;
    config.batch_size = 64;
    config.n_epochs = 4;
    config.learning_rate = kRate;
    if (g_linear) {
        config.rate_schedule = rl::RateSchedule::Linear;
        config.final_rate = kFinalRate;
    }
    config.seed = 11;
    config.normalize_observations = config.normalize_rewards = true;
    auto world = std::make_shared<World>();
    End end;
    SeedCurrentArrayFireRandomEngine(from ? 999 : 5);  // a run that goes on takes no weight from it
    std::unique_ptr<IExecutableModel> policy, value;
    if (from) {
        policy = std::move(from->state.policy);
        value = std::move(from->state.value);
    } else {
        policy = Mlp(2, c.choice ? 3 : 1, c.net);
        value = Mlp(2, 1, {.dropout = c.net.dropout});
    }
    rl::PpoTrainer trainer(Reach(world, c.copies, c.choice, c.can_save), std::move(policy), std::move(value), config);
    trainer.KeepProgress();
    if (from && !trainer.ContinueFrom(std::move(from->state), std::move(from->progress), end.error)) return end;
    bool half = false, learned_after = false;
    int steps_after = 0;
    world->on_step = [&]() {
        if (cut == Cut::InARollout && half && ++steps_after == 13) trainer.Stop();
    };
    g_on_learning_forward = [&]() {
        if (!(cut == Cut::WhileLearning && half) && !(cut == Cut::AtTheEnd && end.reports == 9)) return;
        learned_after = true;
        trainer.Stop();
    };
    end.ok = trainer.Train(
        [&](const rl::PpoUpdateMetrics& m) {
            end.timesteps = m.timesteps;
            end.episodes = m.episodes;
            end.reports = m.update;
            end.mean_return = m.mean_episode_return;
            end.terms = m.reward_terms;
            end.SeeRate(trainer, m.timesteps, m.update, m.learning_rate);
            if (m.update < 5) return;
            half = true;
            if (cut == Cut::BetweenUpdates) trainer.Stop();
        },
        end.error);
    g_on_learning_forward = nullptr;
    rl::PolicyParts parts;
    if (!end.ok || !trainer.Parts(parts, end.error)) return end;
    end.weights = Read(parts);
    end.last_held = Rates(parts);
    // A cut update is not one: the run stays at its fifth (its ninth, cut at the end)
    const int stays = cut == Cut::AtTheEnd ? 9 : 5;
    end.cut_as_meant =
        cut == Cut::Never || (end.reports == stays && trainer.Progress()->updates == stays &&
                              (cut != Cut::InARollout || steps_after == 13) &&
                              ((cut != Cut::WhileLearning && cut != Cut::AtTheEnd) || learned_after));
    if (left) {
        left->progress = *trainer.Progress();
        Check(trainer.TakeTrained(left->state, end.error), "PPO's networks can be taken: " + end.error);
    }
    return end;
}

// ---------------------------------------------------------------- SAC, TD3, DQN

template <class State>
struct Left {
    State state;
    rl::RunProgress progress;
    int64_t first_row = 0;
    std::vector<float> rows;
};

constexpr int64_t kOffPolicySteps = 1200;
// TD3 with a rate that goes down also warms its actor up, past the half of the run
constexpr int kActorWarmup = 60;

template <class Trainer, class Networks, class State, class Config>
End TrainOffPolicy(Config config, bool choice, bool can_save, Networks networks, Cut cut, Left<State>* left,
                   Left<State>* from, int copies = 4) {
    config.total_timesteps = kOffPolicySteps * g_longer;
    config.buffer_size = 400;  // the ring turns over before the half
    config.learning_starts = 200;
    config.batch_size = 32;
    config.train_freq = 4;
    config.gradient_steps = 3;
    config.report_every = g_report_every;
    config.learning_rate = kRate;
    if (g_linear) {
        config.rate_schedule = rl::RateSchedule::Linear;
        config.final_rate = kFinalRate;
    }
    config.normalize_observations = true;
    config.seed = 3;
    auto world = std::make_shared<World>();
    End end;
    Trainer trainer(Reach(world, copies, choice, can_save), std::move(from ? from->state.networks : networks), config);
    trainer.Loop().KeepProgress();
    if (from) {
        const auto fill = [from](rl::ReplayBuffer& buffer, std::string&) {
            buffer.Write(from->first_row, from->rows.data(), static_cast<int64_t>(from->rows.size() / buffer.Width()));
            return true;
        };
        if (!trainer.ContinueFrom(std::move(from->state), std::move(from->progress), fill, end.error)) return end;
    }
    bool half = false;
    int steps_after = 0, steps = 0;
    world->on_step = [&]() {
        ++steps;
        if (cut == Cut::InARollout && half && ++steps_after == 9) trainer.Stop();
    };
    g_on_learning_forward = [&]() {
        if ((cut == Cut::WhileLearning && half) || (cut == Cut::AtTheEnd && steps == kOffPolicySteps / copies))
            trainer.Stop();
    };
    end.ok = trainer.Train(
        [&](const rl::OffPolicyUpdateMetrics& m) {
            end.timesteps = m.timesteps;
            end.episodes = m.episodes;
            end.reports = m.report;
            end.mean_return = m.mean_episode_return;
            end.terms = m.reward_terms;
            end.SeeRate(trainer, m.timesteps, m.updates, m.learning_rate);
            if (m.timesteps < kOffPolicySteps / 2) return;
            half = true;
            if (cut == Cut::BetweenUpdates) trainer.Stop();
        },
        end.error);
    g_on_learning_forward = nullptr;
    rl::PolicyParts parts;
    if (!end.ok || !trainer.Parts(parts, end.error)) return end;
    end.weights = Read(parts);
    end.last_held = Rates(parts);
    const rl::RunProgress& progress = *trainer.Loop().Progress();
    // The half's report is at 600 steps, 150 steps of the copies: the ninth step after it is not one that
    // trains, and the first that trains is the 152nd, whose first gradient step the Stop cuts after
    if (cut == Cut::BetweenUpdates) end.cut_as_meant = progress.timesteps == 600 && progress.next_gradient_step < 0;
    if (cut == Cut::InARollout)
        end.cut_as_meant = progress.timesteps == 636 && progress.next_gradient_step < 0 && progress.last_report == 600;
    if (cut == Cut::WhileLearning)
        end.cut_as_meant = progress.timesteps == 608 && progress.next_gradient_step == 1 && progress.last_report == 600;
    // The run's steps are all taken: what is left of it is the rest of its last training call
    if (cut == Cut::AtTheEnd)
        end.cut_as_meant = progress.timesteps == kOffPolicySteps && progress.next_gradient_step == 1;
    if (left) {
        const rl::ReplayBuffer& buffer = *trainer.Loop().Buffer();
        left->first_row = buffer.Added() - buffer.Size();
        left->rows = buffer.Read(left->first_row, buffer.Size());
        left->progress = progress;
        Check(trainer.TakeTrained(left->state, end.error), "the networks can be taken: " + end.error);
    }
    return end;
}

End TrainSac(Net net, bool can_save, Cut cut, Left<rl::SacTrainedState>* left, Left<rl::SacTrainedState>* from,
             int copies = 4) {
    SeedCurrentArrayFireRandomEngine(from ? 999 : 5);
    rl::SacNetworks n{Mlp(2, 2, {.dropout = net.dropout}), Mlp(3, 1, net), Mlp(3, 1, {}), Mlp(3, 1, net), Mlp(3, 1, {})};
    return TrainOffPolicy<rl::SacTrainer>(rl::SacConfig{}, false, can_save, std::move(n), cut, left, from, copies);
}

End TrainTd3(Net net, bool can_save, Cut cut, Left<rl::Td3TrainedState>* left, Left<rl::Td3TrainedState>* from) {
    SeedCurrentArrayFireRandomEngine(from ? 999 : 5);
    rl::Td3Networks n{Mlp(2, 1, {}, true), Mlp(2, 1, {}, true), Mlp(3, 1, net), Mlp(3, 1, {}), Mlp(3, 1, net), Mlp(3, 1, {})};
    rl::Td3Config config;
    if (g_linear) config.actor_warmup_updates = kActorWarmup;
    return TrainOffPolicy<rl::Td3Trainer>(config, false, can_save, std::move(n), cut, left, from);
}

End TrainDqn(Net net, bool can_save, Cut cut, Left<rl::DqnTrainedState>* left, Left<rl::DqnTrainedState>* from) {
    SeedCurrentArrayFireRandomEngine(from ? 999 : 5);
    rl::DqnNetworks n{Mlp(2, 3, net), Mlp(2, 3, net)};
    rl::DqnConfig config;
    config.target_update_interval = 100;  // the target moves several times in each half
    config.exploration_fraction = 0.8f;   // and the exploration rate falls through the cut
    return TrainOffPolicy<rl::DqnTrainer>(config, true, can_save, std::move(n), cut, left, from);
}

// ---------------------------------------------------------------- the checks

// Each report's rate against the one its last gradient steps are taken with in Stable-Baselines3: PPO's update
// from the steps its own rollout ends at; the others' training call, every fourth step of the four copies past
// the first 200 steps, from the steps so far. Before the first it is the rate the run starts with. Every
// optimizer holds it, TD3's actor the share of it that its warm-up has reached.
void CheckRates(const std::string& what, const End& end, int64_t total) {
    Check(!end.rates.empty(), what + ": a run that trains reports its rate");
    const bool ppo = what.starts_with("PPO");
    for (const RateSeen& seen : end.rates) {
        const int64_t trained_at = ppo ? seen.steps : seen.steps <= 200 ? 0 : seen.steps - seen.steps % 16;
        const double first = kRate, last = kFinalRate;
        const double want =
            g_linear ? last + (first - last) * (1.0 - static_cast<double>(trained_at) / static_cast<double>(total)) : first;
        const std::string at = what + ", at step " + std::to_string(seen.steps) + ": ";
        Check(seen.reported == static_cast<float>(want),
              at + "the report's rate is " + std::to_string(seen.reported * 1e3) + "e-3, not " + std::to_string(want * 1e3) + "e-3");
        for (const auto& [name, held] : seen.held) {
            const bool warming = g_linear && what.starts_with("TD3") && name == "actor" && seen.updates > 0;
            const double share = warming ? std::min(1.0, static_cast<double>(seen.updates / 2) / kActorWarmup) : 1.0;
            Check(held == want * share, at + "the " + name + " optimizer holds " + std::to_string(held * 1e3) + "e-3, not " +
                                            std::to_string(want * share * 1e3) + "e-3");
        }
        Check(seen.held.size() == (ppo ? (what.find("a choice") == std::string::npos ? 3u : 2u)
                                       : what.starts_with("SAC") ? 4u
                                       : what.starts_with("TD3") ? 3u
                                                                 : 1u),
              at + "every optimizer was looked at");
    }
}

// `run(cut, left, from)`: a whole run, one that is cut and leaves, one that goes on from what it left
template <class LeftState, class Run>
void CheckGoesOn(const std::string& what, bool can_save, std::initializer_list<Cut> cuts, const Run& run, int64_t total) {
    End whole;
    if (can_save) {
        whole = run(Cut::Never, nullptr, nullptr);
        Check(whole.ok && whole.timesteps == total, what + ": a whole run trains: " + whole.error);
        if (!whole.ok) return;
        CheckRates(what, whole, total);
    }
    for (const Cut cut : cuts) {
        const std::string name = what + ", cut " + Name(cut);
        LeftState left;
        const End first = run(cut, &left, nullptr);
        Check(first.ok && first.timesteps * 2 >= total && (first.timesteps < total || cut == Cut::AtTheEnd),
              name + ": it stops after half: " + std::to_string(first.timesteps) + " steps " + first.error);
        if (!first.ok) continue;
        Check(first.cut_as_meant, name + ": the Stop came where the test meant it");
        CheckRates(name, first, total);
        Check(first.last_held == first.rates.back().held,
              name + ": the optimizers are left with the rate of its last report");
        Check(left.progress.copies.has_value() == can_save, name + ": its copies are kept when they can be");
        const End second = run(Cut::Never, nullptr, &left);
        Check(second.ok && second.timesteps == total, name + ": it goes on to the end: " + second.error);
        if (!second.ok) continue;
        CheckRates(name + ", gone on", second, total);
        Check(!can_save || second.last_held == whole.last_held, name + ": it ends with the rate of a run that never stopped");
        if (!can_save) {
            Check(second.episodes > first.episodes, name + ": its episodes go on being counted");
            continue;
        }
        const std::string differ = Differences(whole.weights, second.weights);
        Check(differ.empty(), name + ": the same bits as a run that never stopped; other: " + differ);
        Check(second.episodes == whole.episodes && second.mean_return == whole.mean_return,
              name + ": the same episodes");
        bool same_terms = second.terms.size() == whole.terms.size() && !whole.terms.empty();
        for (size_t i = 0; same_terms && i < whole.terms.size(); ++i)
            same_terms = second.terms[i].per_episode == whole.terms[i].per_episode;
        Check(same_terms, name + ": the same reward terms");
        // The first half alone is not already the whole run
        Check(!Differences(whole.weights, first.weights).empty(), name + ": the second half trained");
    }
}

// For each learner: plain networks (the device's fused kernels take them where it has them) cut between
// updates and in a rollout, networks with the Watch layer cut while they learn, and an environment that
// cannot save its copies
template <class LeftState, class Run>
void CheckLearner(const std::string& what, const Run& run, int64_t total) {
    const std::initializer_list<Cut> outside{Cut::BetweenUpdates, Cut::InARollout};
    CheckGoesOn<LeftState>(what, true, outside,
                           [&](Cut cut, LeftState* left, LeftState* from) { return run(Net{}, true, cut, left, from); },
                           total);
    CheckGoesOn<LeftState>(what + ", Dropout", true, {Cut::WhileLearning, Cut::AtTheEnd},
                           [&](Cut cut, LeftState* left, LeftState* from) {
                               return run(Net{.dropout = true, .watch = true}, true, cut, left, from);
                           },
                           total);
    CheckGoesOn<LeftState>(what + " (copies not saved)", false, {Cut::BetweenUpdates},
                           [&](Cut cut, LeftState* left, LeftState* from) { return run(Net{}, false, cut, left, from); },
                           total);
}

// The same with a rate that goes down. Then every update of a run, not each report's alone; and a run that goes
// on for twice its steps, whose rate moves up to what the longer run has there
template <class LeftState, class Run>
void CheckLinearRate(const std::string& what, const Run& run, int64_t total) {
    g_linear = true;
    CheckLearner<LeftState>(what + ", linear rate", run, total);

    g_report_every = 16;  // a training call's steps
    const End every = run(Net{}, true, Cut::Never, nullptr, nullptr);
    g_report_every = 200;
    Check(every.ok, what + ": a run that reports every update trains: " + every.error);
    CheckRates(what + ", every update", every, total);
    Check(!every.rates.empty() && every.rates.back().reported == kFinalRate,
          what + ": the run's last update is at the final rate itself");

    LeftState left;
    const End first = run(Net{}, true, Cut::BetweenUpdates, &left, nullptr);
    g_longer = 2;
    const End longer = run(Net{}, true, Cut::Never, nullptr, &left);
    g_longer = 1;
    Check(first.ok && longer.ok && longer.timesteps == 2 * total,
          what + ": a run goes on for twice its steps: " + longer.error);
    CheckRates(what + ", twice as long", longer, 2 * total);
    Check(!first.rates.empty() && !longer.rates.empty() && longer.rates.front().reported > first.rates.back().reported,
          what + ": more total steps raise a rate that goes down");
    g_linear = false;
}

void CheckRefusals() {
    {
        PpoLeft left;
        const End first = TrainPpo({}, Cut::BetweenUpdates, &left, nullptr);
        const End other = TrainPpo({.copies = 8}, Cut::Never, nullptr, &left);
        Check(first.ok && !other.ok && other.error.find("not of this environment") != std::string::npos,
              "PPO: a run of four copies does not go on with eight: " + other.error);
    }
    {
        PpoLeft left;
        const End first = TrainPpo({}, Cut::BetweenUpdates, &left, nullptr);
        left.state.optimizers.erase("value");
        const End other = TrainPpo({}, Cut::Never, nullptr, &left);
        Check(first.ok && !other.ok && other.error == "the saved run has no value optimizer",
              "PPO: a saved run without an optimizer is refused: " + other.error);
    }
    {
        Left<rl::SacTrainedState> left;
        const End first = TrainSac({}, true, Cut::BetweenUpdates, &left, nullptr);
        left.state.optimizers.erase("q2");
        const End other = TrainSac({}, true, Cut::Never, nullptr, &left);
        Check(first.ok && !other.ok && other.error.find("the saved run has no q2 optimizer") != std::string::npos,
              "SAC: a saved run without an optimizer is refused: " + other.error);
    }
    {
        Left<rl::SacTrainedState> left;
        const End first = TrainSac({}, true, Cut::BetweenUpdates, &left, nullptr);
        left.rows.resize(left.rows.size() / 2);  // half of its transitions
        const End other = TrainSac({}, true, Cut::Never, nullptr, &left);
        Check(first.ok && !other.ok && !other.error.empty(),
              "SAC: a run whose transitions are not all there is refused: " + other.error);
    }
}

// An environment that does not take its copies back (another version of its plugin wrote them, say) costs
// the run the episodes they were in: it goes on from a reset, bit for bit as a run whose copies were never
// saved does
template <class LeftState, class Run>
void CheckCopiesRefused(const std::string& what, const Run& run, int64_t total) {
    LeftState with, without;
    const End first = run(true, Cut::BetweenUpdates, &with, nullptr);
    const End plain = run(false, Cut::BetweenUpdates, &without, nullptr);
    const bool held = with.progress.copies.has_value() && !without.progress.copies.has_value();
    g_refuses_copies = true;
    g_resets = 0;
    const End second = run(true, Cut::Never, nullptr, &with);
    const int resets = g_resets;
    g_refuses_copies = false;
    const End other = run(false, Cut::Never, nullptr, &without);
    Check(first.ok && plain.ok && held && second.ok && other.ok && second.timesteps == total && resets == 1,
          what + ": copies that are refused back do not end the run; it resets them once (" + std::to_string(resets) +
              ") " + second.error);
    if (!second.ok || !other.ok) return;
    const std::string differ = Differences(other.weights, second.weights);
    Check(differ.empty() && second.episodes == other.episodes && second.mean_return == other.mean_return,
          what + ": it goes on as a run whose copies were not saved; other: " + differ);
    // The reward terms its copies had summed belong to the episodes they lost: the new ones start at nothing
    bool same_terms = second.terms.size() == other.terms.size() && !other.terms.empty();
    for (size_t i = 0; same_terms && i < other.terms.size(); ++i)
        same_terms = second.terms[i].per_episode == other.terms[i].per_episode;
    Check(same_terms, what + ": its new episodes' reward terms start at nothing");
}

void CheckReplayRows() {
    rl::ReplayBuffer buffer(10, 2, 1, "SAC");
    const auto add = [&](int from, int count) {
        std::vector<float> obs, act, rewards, next;
        std::vector<uint8_t> done;
        for (int i = from; i < from + count; ++i) {
            obs.insert(obs.end(), {i + 0.1f, i + 0.2f});
            act.push_back(i + 0.3f);
            rewards.push_back(i + 0.4f);
            next.insert(next.end(), {i + 0.5f, i + 0.6f});
            done.push_back(i % 3 == 0);
        }
        buffer.Add(obs.data(), act.data(), rewards.data(), next.data(), done.data(), static_cast<size_t>(count));
    };
    for (int i = 0; i < 9; ++i) add(3 * i, 3);  // 27 in all: 17 to 26 are held
    Check(buffer.Added() == 27 && buffer.Size() == 10 && buffer.Width() == 7, "the buffer counts what it was given");
    static uint64_t checkpoint_bytes;
    checkpoint_bytes = 0;
    std::vector<float> rows;
    {
        ScopedArrayFireHostSyncObserver observe([](const ArrayFireHostSyncEvent& event) {
            if (event.attribution_category == "checkpoint_output" && event.attribution_operation == "ReplayBuffer::Read")
                checkpoint_bytes += event.bytes;
        });
        rows = buffer.Read(17, 10);
    }
    Check(checkpoint_bytes == 70 * sizeof(float), "checkpoint accounting covers both sides of the ring");
    bool right = rows.size() == 70;
    for (int i = 0; right && i < 10; ++i) {
        const float* row = rows.data() + 7 * i;
        const float n = static_cast<float>(17 + i);
        const float want[7] = {n + 0.1f, n + 0.2f, n + 0.3f, n + 0.4f, n + 0.5f, n + 0.6f, (17 + i) % 3 == 0 ? 1.0f : 0.0f};
        right = std::equal(row, row + 7, want);
    }
    Check(right, "the steps leave in order across the ring's end");
    rl::ReplayBuffer again(10, 2, 1, "SAC");
    again.Write(17, rows.data(), 4);
    again.Write(21, rows.data() + 28, 6);
    Check(again.Added() == 27 && again.Read(17, 10) == rows, "and come back");
    const auto a = buffer.Sample(16, 5), b = again.Sample(16, 5);
    Check(Host(a.observations) == Host(b.observations) && Host(a.rewards) == Host(b.rewards) &&
              Host(a.dones) == Host(b.dones),
          "a sample draws the same steps from both");
    const auto refused = [](const std::function<void()>& call) {
        try {
            call();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    Check(refused([&] { buffer.Read(16, 2); }) && refused([&] { buffer.Read(20, 8); }),
          "steps the buffer does not hold are refused");
    Check(refused([&] { again.Write(27, rows.data(), 1); }), "more steps than it has room for are refused");
    rl::ReplayBuffer gap(10, 2, 1, "SAC");
    gap.Write(0, rows.data(), 2);
    Check(refused([&] { gap.Write(3, rows.data(), 1); }), "a gap between the steps is refused");
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return EXIT_FAILURE;
    CheckReplayRows();
    for (const bool choice : {false, true}) {
        const std::string name = std::string("PPO, ") + (choice ? "a choice" : "a push");
        const auto run = [&](Net net, bool can_save, Cut cut, PpoLeft* left, PpoLeft* from) {
            return TrainPpo({.choice = choice, .can_save = can_save, .net = net}, cut, left, from);
        };
        CheckLearner<PpoLeft>(name, run, kPpoSteps);
        CheckLinearRate<PpoLeft>(name, run, kPpoSteps);
    }
    const auto sac = [](Net net, bool can_save, Cut cut, Left<rl::SacTrainedState>* left,
                        Left<rl::SacTrainedState>* from) { return TrainSac(net, can_save, cut, left, from); };
    CheckLearner<Left<rl::SacTrainedState>>("SAC", sac, kOffPolicySteps);
    CheckLinearRate<Left<rl::SacTrainedState>>("SAC", sac, kOffPolicySteps);
    CheckLearner<Left<rl::Td3TrainedState>>("TD3", TrainTd3, kOffPolicySteps);
    CheckLinearRate<Left<rl::Td3TrainedState>>("TD3", TrainTd3, kOffPolicySteps);
    CheckLearner<Left<rl::DqnTrainedState>>("DQN", TrainDqn, kOffPolicySteps);
    CheckLinearRate<Left<rl::DqnTrainedState>>("DQN", TrainDqn, kOffPolicySteps);
    CheckRefusals();
    CheckCopiesRefused<PpoLeft>(
        "PPO", [](bool can_save, Cut cut, PpoLeft* left, PpoLeft* from) { return TrainPpo({.can_save = can_save}, cut, left, from); },
        kPpoSteps);
    CheckCopiesRefused<Left<rl::SacTrainedState>>(
        "SAC",
        [](bool can_save, Cut cut, Left<rl::SacTrainedState>* left, Left<rl::SacTrainedState>* from) {
            return TrainSac({}, can_save, cut, left, from);
        },
        kOffPolicySteps);
    if (failures == 0) std::printf("test_rl_run_progress: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
