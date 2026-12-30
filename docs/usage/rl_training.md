# Training a policy (PPO, SAC, TD3 and DQN)

New to it? [Train, play and export a policy](rl_walkthrough.md) walks through the three examples step by step.

The Engine trains reinforcement learning policies itself, from a graph on
the canvas: no Python, no Stable-Baselines3. Four algorithms, each written to
match Stable-Baselines3's (losses, gradients, updates, normalisation and
defaults checked against PyTorch and SB3; see
`cyxwiz-engine/tests/computation_truth/README.md`):

- **PPO** (on-policy): learns from fresh rollouts, discrete or continuous
  actions, quick per step. The graph and settings are below.
- **SAC** (Soft Actor-Critic, off-policy): learns continuous actions from a
  replay buffer of past steps, so it needs far fewer environment steps for
  the same return (on HalfCheetah about twice PPO's return in the same
  1,000,000 steps), but each step costs more. See [SAC](#sac).
- **TD3** (Twin Delayed DDPG, off-policy): learns continuous actions from a
  replay buffer too, with a deterministic policy that explores with added
  noise. Same graph shape as SAC. See [TD3](#td3).
- **DQN** (Deep Q-Network, off-policy): learns a choice of actions from a
  replay buffer, with one Q network and no Policy Head; it explores by
  choosing at random a share of the time. See [DQN](#dqn).

With observation normalization enabled, DQN, SAC and TD3 store raw
observations in replay. The learner uses the latest statistics for both
observations in each transition. All gradient steps after one environment
step share those statistics on the device. The next update uses fresh
statistics.

## The graph

```
Environment ─Observation─▶ Dense ▶ Tanh ▶ Dense ▶ Tanh ▶ Policy Head ─▶┐
            ─Observation─▶ Dense ▶ Tanh ▶ Dense ▶ Tanh ▶ Value Head  ─▶ PPO
            ─Environment─────────────────────────────────────────────▶┘
```

The quickest start: the **Pattern Browser** (View > Patterns) has **PPO (MLP
64-64)** under Reinforcement Learning; **Insert Pattern** drops the whole
graph (choose the hidden width and the activation when you insert it).

| Node | What it does |
|---|---|
| **Environment** | Picks an environment (the built-in CartPole-v1, or one a loaded plugin offers, such as the Simulation (MuJoCo) plugin's InvertedPendulum-v5 and HalfCheetah-v5; see [Environments](rl_environments.md)) and how many **Copies** step side by side. Properties lists the environment's facts (observation, actions, episode limit, step time) and its own settings, with the plugin's labels and checks; **Task rules** opens [what the task is](#the-task-rules-tab) in words. **Observation** feeds both networks; **Environment** goes to PPO. |
| Layers | Ordinary layer nodes, the ones supervised graphs use: Dense, the activations, Layer Norm, Dropout. The policy and the value network are separate chains, as in SB3's MlpPolicy. |
| **Policy Head** | Ends the policy layers. Adds the output layer sized from the environment: one logit per choice (categorical) for discrete actions, one mean per action (Gaussian, with one learned log standard deviation per action, **Log std at start**) for continuous ones. Properties shows what it adds. Do not put a Softmax before it. |
| **Value Head** | Ends the value layers: adds the one-output layer (the expected return). |
| **PPO** | The training settings (below). **Tuned for <environment>** loads tuned values for CartPole-v1, InvertedPendulum-v5 and HalfCheetah-v5 (RL Zoo's, or the Engine's tested ones; hover for the source). |

The Environment node also has five task pins (Observations, Rewards, Ends,
Start, Actions). They are for an environment that takes its task from the
graph, which a plugin can offer: the task is then five nodes of terms wired
into those pins. See [Build a task from nodes](rl_task_nodes.md). Every other
environment has its own task and ignores the pins.

The networks start as SB3's do: orthogonal weights with gain sqrt 2, the
policy's output layer 0.01, the value's 1, biases zero.

## PPO's settings

Hover a label in Properties for its Stable-Baselines3 name. The defaults are
SB3's.

| Group | Setting (SB3 name) | Default |
|---|---|---|
| Run | Total steps (`total_timesteps`) | 100000 |
| | Stop at a mean return / Target return: stop once the last 100 episodes average it | off / 475 |
| | Seed (`seed`): the copies, the weights, the actions and the minibatches | 1 |
| Rollout | Steps per copy (`n_steps`); one rollout is Copies x Steps per copy | 2048 |
| | Discount (`gamma`), GAE lambda (`gae_lambda`) | 0.99, 0.95 |
| Update | Epochs (`n_epochs`), Minibatch size (`batch_size`) | 10, 64 |
| | Learning rate (`learning_rate`, Adam with eps 1e-5) | 0.0003 |
| | Clip range (`clip_range`), Value clip (`clip_range_vf`, 0 off) | 0.2, 0 |
| | Entropy weight (`ent_coef`), Value weight (`vf_coef`) | 0, 0.5 |
| | Max gradient norm (`max_grad_norm`, over both networks, as PyTorch's `clip_grad_norm_`; 0 is off) | 0.5 |
| | Normalise advantages (`normalize_advantage`) | on |
| Normalise | Observations, Rewards: running statistics as SB3's VecNormalize (clip 10) | off |

## SAC

```
Environment ─Observation─▶ Dense ▶ ReLU ▶ Dense ▶ ReLU ▶ Policy Head ─▶┐
            ─Observation─▶ Dense ▶ ReLU ▶ Dense ▶ ReLU ▶ Q Head      ─▶ SAC
            ─Environment─────────────────────────────────────────────▶┘
```

The Pattern Browser has **SAC (MLP 256-256)** under Reinforcement Learning.
SAC learns continuous actions only (InvertedPendulum-v5, HalfCheetah-v5);
on CartPole's choice of actions Compile says to train it with PPO.

| Node | What it does |
|---|---|
| **Policy Head** | Feeding SAC, it adds the actor's output: a mean and a log standard deviation per action, squashed by tanh into the action's range (Properties says so). |
| **Q Head** | Ends the Q layers with one output, the value of an action in a state. The action joins the first Q layer's input, so the Q layers must start with a Dense. SAC builds two Q networks of this shape and a slowly following target copy of each. |
| **SAC** | The training settings (below). **Tuned for HalfCheetah-v5** loads RL Zoo's values (hover for the source); for InvertedPendulum the defaults are the tested ones. Properties also shows what the **Replay buffer** takes on the training device (and a note when it would not fit) and the **Target entropy** it aims for. |

The networks start as SB3's SAC does (PyTorch's default initialisation).

| Group | Setting (SB3 name) | Default |
|---|---|---|
| Run | Total steps (`total_timesteps`) | 1000000 |
| | Stop at a mean return / Target return | off / 4000 |
| | Seed (`seed`) | 1 |
| Replay buffer | Buffer size (`buffer_size`): steps kept on the training device | 1000000 (Preferences > Simulation > Replay buffer size sets a new node's) |
| | Random steps first (`learning_starts`): uniform random actions before learning | 100 |
| Updates | Batch size (`batch_size`), Learning rate (`learning_rate`, Adam) | 256, 0.0003 |
| | Discount (`gamma`), Target update (`tau`, Polyak) | 0.99, 0.005 |
| | Train every (`train_freq`), Gradient steps (`gradient_steps`), Target every (`target_update_interval`) | 1, 1, 1 |
| Exploration (entropy) | Entropy weight: Learned (`ent_coef="auto"`, starting at Weight) or Fixed | Learned, 1.0 |
| | Target entropy: Minus the actions (`"auto"`) or Typed | Minus the actions |
| Normalise | Observations (VecNormalize's `norm_obs`) | off |

Each environment step adds one step per copy to the buffer; after the random
steps, every Train every steps SAC draws Batch size steps from the buffer and
updates the entropy weight, then the twin Q networks, then the policy on the
updated Q networks, then moves the targets by Target update (SB3's order). One copy (the
Environment's Copies) is SB3's setting and the tuned one.

## TD3

```
Environment ─Observation─▶ Dense ▶ ReLU ▶ Dense ▶ ReLU ▶ Policy Head ─▶┐
            ─Observation─▶ Dense ▶ ReLU ▶ Dense ▶ ReLU ▶ Q Head      ─▶ TD3
            ─Environment─────────────────────────────────────────────▶┘
```

The Pattern Browser has **TD3 (MLP 400-300)** under Reinforcement Learning
(SB3's and RL Zoo's layers of 400 and 300). TD3 learns continuous actions
only; on a choice of actions Compile says to train it with PPO.

| Node | What it does |
|---|---|
| **Policy Head** | Feeding TD3, it adds one output per action through tanh: a deterministic action in the action's range (no log standard deviation; Log std at start is hidden). TD3 keeps a target copy of the policy for the Q targets. |
| **Q Head** | As under SAC: TD3 builds two Q networks and a target copy of each; the policy learns from the first Q network. |
| **TD3** | The training settings (below). **Tuned for HalfCheetah-v5** loads RL Zoo's values; for InvertedPendulum the defaults are the tested ones. Properties shows the **Replay buffer** on the training device and the **Exploration**. |

The networks start as SB3's TD3 does (PyTorch's default initialisation).

| Group | Setting (SB3 name) | Default |
|---|---|---|
| Run | Total steps (`total_timesteps`) | 1000000 |
| | Stop at a mean return / Target return | off / 4000 |
| | Seed (`seed`) | 1 |
| Replay buffer | Buffer size (`buffer_size`) | 1000000 (Preferences > Simulation > Replay buffer size sets a new node's) |
| | Random steps first (`learning_starts`) | 100 |
| Updates | Batch size (`batch_size`), Learning rate (`learning_rate`, Adam) | 256, 0.001 |
| | Discount (`gamma`), Target update (`tau`, Polyak) | 0.99, 0.005 |
| | Train every (`train_freq`), Gradient steps (`gradient_steps`) | 1, 1 |
| | Policy every (`policy_delay`): Q network updates for each policy update; the targets move with the policy | 2 |
| | Actor warm-up (`actor_warmup_updates`) in policy updates | 0 (constant learning rate) |
| Exploration (noise) | Action noise: Gaussian (`NormalActionNoise`) or None; Noise std on the actions scaled to [-1, 1] | Gaussian, 0.1 |
| Target smoothing | Noise (`target_policy_noise`), Clipped at (`target_noise_clip`): noise on the target policy's actions for the Q targets | 0.2, 0.5 |
| Normalise | Observations (VecNormalize's `norm_obs`) | off |

The noise is the one default that is not SB3's: SB3's TD3 adds none unless
told, and then barely explores after the random steps; RL Zoo trains every
MuJoCo task with Gaussian noise of 0.1, so the node starts there. As SB3
does, the noise is added to the random steps' actions too.

Every step TD3 draws Batch size steps from the buffer and updates both Q
networks toward the smaller target Q of the target policy's smoothed
actions; every Policy every steps it updates the policy from the first Q
network and moves all three targets by Target update (SB3's order).

If TD3 repeatedly chooses one extreme early in training, try **Updates >
Actor warm-up** on a fresh run. A value of `128` starts the actor at 1/128
of the configured learning rate and increases it linearly to the full rate
on its 128th update. Both critics keep the full rate. With **Policy every**
set to `2`, that takes 256 critic updates after random exploration. Compare
returns across several seeds. Keep the same setting when resuming a checkpoint.
Set it to `0` for the original schedule.

## DQN

```
Environment ─Observation─▶ Dense ▶ ReLU ▶ Dense ▶ ReLU ▶ Q Head ─▶┐
            ─Environment───────────────────────────────────────▶ DQN
```

The Pattern Browser has **DQN (MLP 64-64)** under Reinforcement Learning
(SB3's DQN MlpPolicy). DQN chooses among actions only (CartPole-v1, built
in); on continuous actions Compile says to train it with SAC, TD3 or PPO.
There is no Policy Head: the policy is the choice with the highest Q value.

| Node | What it does |
|---|---|
| **Q Head** | Feeding DQN, it adds one output per choice of action, from the observation alone (the action does not join the first layer, unlike under SAC and TD3), so its layers may start with any allowed layer. DQN keeps a target copy of the network. |
| **DQN** | The training settings (below). **Tuned for CartPole-v1** loads RL Zoo's values (its Q layers of 256 and 256 are noted, not set). Properties shows the **Replay buffer** on the training device and the **Exploration**: "random 100 % of the time at first, down to 4 % after 8,000 steps (16 %)". |

The network starts as SB3's DQN does (PyTorch's default initialisation).

| Group | Setting (SB3 name) | Default |
|---|---|---|
| Run | Total steps (`total_timesteps`) | 1000000 |
| | Stop at a mean return / Target return | off / 475 |
| | Seed (`seed`) | 1 |
| Replay buffer | Buffer size (`buffer_size`) | 1000000 (Preferences > Simulation > Replay buffer size sets a new node's) |
| | Random steps first (`learning_starts`) | 100 |
| Updates | Batch size (`batch_size`), Learning rate (`learning_rate`, Adam) | 32, 0.0001 |
| | Discount (`gamma`) | 0.99 |
| | Train every (`train_freq`), Gradient steps (`gradient_steps`) | 4, 1 |
| | Target every (`target_update_interval`, environment steps), Target update (`tau`: 1 copies the network) | 10000, 1.0 |
| | Max gradient norm (`max_grad_norm`): the gradients' overall norm is clipped to it | 10 |
| Exploration (epsilon) | Start (`exploration_initial_eps`), End (`exploration_final_eps`), Over (`exploration_fraction`, a share of the run) | 1.0, 0.05, 0.1 |
| Normalise | Observations (VecNormalize's `norm_obs`) | off |

Every Train every steps DQN draws Batch size steps from the buffer and moves
the Q network toward the reward plus the discounted best Q of the next state
under the target network (Huber loss, the gradients' norm clipped, Adam);
every Target every steps the target moves to it. While training it picks at
random with the share epsilon (one draw for all the copies, as SB3's
predict), which falls linearly from Start to End over the first Over of the
run.

## Compile and Train

The compile (F7, and the live check while you edit) says what is wrong, on
the node it concerns:

- an environment whose plugin is not loaded (load it in Plugin Manager) or does
  not offer it, such as a task that was never saved;
- a head nothing reaches from the Environment's Observation, or a broken chain;
- a minibatch larger than one rollout (Copies x Steps per copy); for SAC, a
  batch larger than the replay buffer;
- SAC or TD3 on an environment with a choice of actions or on actions without
  finite bounds, or Q layers that do not start with a Dense; TD3's noise std
  of 0 with Gaussian noise; DQN on continuous actions, or an exploration
  start, end or share outside 0 to 1;
- a layer the networks cannot use yet (only Dense, activations, Layer Norm, Dropout);
- data, loss or optimizer nodes in the same graph (a graph trains either a
  model on data or a policy on an environment);
- a warning for a Softmax right before the Policy Head.

**Train** (F5) then runs PPO, SAC, TD3 or DQN on a worker: the toolbar shows the update and
the steps with **Stop**, and the **RL Training Dashboard** opens. Local
Debug does not apply to an RL graph (it runs one supervised batch).

On the canvas, lights run from the Environment through the networks to the
learner, then the gradients come back in amber; SAC, TD3 and DQN show them
only from their first gradient step. The links carry the copies and
observation size, the actions and the values, and the learner shows the mean
return. See [The canvas while a graph trains](../user-guide/graph-editor/canvas-while-training.md).

A PPO run whose gradient becomes NaN or infinite (a learning rate too high,
or NaN or infinite rewards or observations) ends there, as a supervised run
ends on a NaN loss: the log and the dashboard say *The gradient became
NaN/inf at update N*, and the networks stay as they were after the last good
update, with their optimizer state and the observation and reward
statistics. That policy is kept, so you can play or save it. The check is
made once per update, so update N is not reported. To put them back, each
update keeps a copy of both networks' parameters and the Adam state (about
three times the parameters' memory on the training device) and of the
statistics until the update ends.

A SAC, TD3 or DQN run ends on such numbers too, and says whose they were:

- **A number the environment gave**: an observation, a reward or the
  observation a copy ended on that is NaN or infinite, as a simulation that
  is not stable gives. The log and the dashboard say which copy got it and
  when, as in *Lane: copy 0's reward is infinite after 104 steps*. That step
  is not counted: nothing of it reaches the replay buffer, the observation
  statistics or the networks. The policy as it was before that step is kept,
  so you can play or save it, and the run's last checkpoint holds it. A run
  that goes on from that checkpoint starts new episodes, also in an
  environment that saves its copies: with the saved ones it would come to
  the same number again.
- **A number of the networks' own**: a weight that became NaN or infinite,
  from a learning rate too high, or from rewards or observations too large
  for the networks. The message is *The networks became NaN/inf after
  report N*, with where it showed. The weights are read once per report,
  before the report is given, and the learner's actions are looked at
  before the environment gets them, so the environment never steps with an
  action that is not a number. The run ends without another report, and
  nothing after report N is kept: it leaves no policy of its own, and
  its checkpoints and the best policy saved in them are from report N or
  before.

A run whose environment fails a step, as when its plugin stops with an error,
ends there with the environment's words. Its policy is kept, so you can play
or save it, and the run's last checkpoint holds it: a PPO run keeps the
networks and statistics of its last update, and a SAC, TD3 or DQN run reports
where it is first, as at a Stop. A run that goes on from that checkpoint
starts new episodes.

## Where it trains

PPO, SAC, TD3 and DQN train on the device chosen in **Preferences > Devices**, the same choice
and the same policy as any other training run (the replay buffer lives
there too: on the CPU, in the computer's memory):

- **Strict**: the chosen device must start, or the run stops with the reason.
- **Strict + path**: Strict, and the run is refused before its first
  step when its networks, its Adam step or one of PPO's steps would not run on
  the provider expected on the device (on CUDA: the NVIDIA provider). The
  message names the parts, where they should run, where they would run, why
  and what to do, in one sentence for the parts that share a cause: "The run
  was refused before it started (policy Strict + path): The networks, the Adam
  step, PPO's sampling, PPO's loss and PPO's advantages (GAE) should run on the
  NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA provider not
  installed. Install the CUDA GPU pack." On the CPU it asks nothing more than
  Strict. Networks that are not a
  chain of Dense layers and activations (with a Layer Norm or a Dropout), and
  networks above the size limit on CUDA (below), run on ArrayFire by design
  and are not refused.
- **Compatibility**: if the chosen device fails its check, the run trains on
  the CPU and says so (the dashboard's "Runs on" line turns to the caution
  colour and names the device that failed; the note under it gives the reason).

Before its first step a run plans where each of its parts computes (its
placement plan, as a model graph's run has one) and compares the plan with
the path expected on the device. **Run details > Expected path** on the RL
Training Dashboard shows the result in one line, and follows the run: what
was expected, what was planned and what ran (or, when the run moved off
the device you chose, why it moved and what to do). See
[The expected compute path and Strict + path](../concepts/expected-compute-path.md).

The policy also decides what happens when a GPU provider's kernel fails
during the run (the fused networks, the joint Adam step, PPO's sampling, loss
and advantage kernels): under Strict and Strict + path the run
stops and names the provider,
the operation and the part that failed; under Compatibility that part goes on
with ArrayFire operations on the same device and the run's trace records the
failure (for the networks, **Run details** also says how they now compute).
Every provider call is counted in the run's trace (Studio Debugger, Runtime:
provider groups), as in [Strict and the providers](../concepts/gpu-providers.md#strict-and-the-providers).
Playing a trained policy and its stress test follow the same policy: under
Strict a provider failure stops them with the same message.

Where the run actually trains is shown on every surface:

- the dashboard's line under the progress bar, for example
  "Runs on the CPU (Intel, ArrayFire CPU) · compatibility policy"; **Run
  details** gives the full route and how the networks compute;
- the toolbar line, for example `PPO update 22 · 5,632 steps · CPU` (hover:
  the same route);
- the Viewport's **Active Compute Runtime** (`ACTIVE RUN CPU`);
- Policy Playback's source line (`policy from this session's run (67,584 steps) · on CPU`):
  a trained policy acts on the device it trained on.

On an NVIDIA GPU with the CUDA GPU pack, and on an OpenCL GPU with the OpenCL
provider (experimental, in builds that have it), PPO, SAC, TD3 and DQN run
their networks as
fused kernels (SAC and TD3: the actor, both Q networks and their targets, with
the Q networks' input gradient for the actor's loss; DQN: the Q network and its
target), which trains several times
faster than layer by layer, when the networks fit them: Dense layers (at most 8, each at most 512 units) with ReLU, Leaky
ReLU, ELU, SELU, GELU, Swish, Tanh or Sigmoid between them. On OpenCL the
calls must also be at most 5,000,000 rows x weights, where the provider was
measured faster than ArrayFire: CartPole-sized PPO runs fused, standard SAC
and TD3 sizes (256-wide networks at a batch of 256) run on ArrayFire (see
[Sizes a provider leaves to ArrayFire](../concepts/gpu-providers.md#sizes-a-provider-leaves-to-arrayfire)).
On CUDA each network's calls must be at most the size the fused kernels
are faster for on your GPU (the rows times the inputs x units of its
layers). Verify measures it; until it has, the figure is 20,000,000, where
on a GTX 1050 Ti the fused kernels were measured at least as fast as
ArrayFire over a whole update.
Standard SAC and TD3 sizes (256-wide networks at a batch of 256, about
18,700,000) stay fused; TD3's 400-300 networks at a batch of 256 (33,152,000
for each critic) run on ArrayFire by design, where an update took 3.8-4.0 ms in
place of 6.7-6.9 ms on a GTX 1050 Ti.
The run decides this once, when it starts, from every call it will send.
Otherwise (other
layers such as Dropout or LayerNorm, oneAPI, OpenCL or CUDA without their
provider) it runs layer by layer.

On a GPU, Compile adds a note saying how the networks will compute and why,
and the dashboard says it again under the header once the run reports how it
computes. The note names the actual cause:

- **The provider runs them**: "The networks run as fused small-network
  kernels on cyxwiz.nvidia-cublas-cell."
- **The provider is missing** (CUDA without the CUDA GPU pack): "The networks
  run as ArrayFire operations on CUDA, not as fused kernels: NVIDIA provider
  not installed. Install the CUDA GPU pack." See
  [When a provider is missing](../concepts/gpu-providers.md#when-a-provider-is-missing).
- **The provider declines these networks, or none is offered for them on the
  device** (oneAPI, OpenCL without its provider): the reason, and for small networks (every hidden
  layer at most 256 units, such as the 64-64 pattern) the advice that they
  usually train faster on the CPU: each environment step runs many small GPU
  operations, and some graphics drivers struggle under that load.

The Engine never switches devices for you.
See [Why small networks are slow on a GPU](../concepts/gpu-providers.md#why-small-networks-are-slow-on-a-gpu). While a PPO
run is active, the device choices in Preferences are disabled until it ends,
and a second training run (Train on a model graph) is refused. A run on a GPU
that another training run (another Engine, a tool) is using waits for it:
the toolbar says "PPO waiting for the GPU" and the dashboard says why;
Stop ends the wait. See [What runs where on a GPU](../concepts/gpu-providers.md).

## The RL Training Dashboard

It opens with **Train** on an RL graph, and from **Train > RL Training
Dashboard** at any time (with no run it says how to start one). It uses the
same parts and words as the [Training Dashboard](../main-window/training-dashboard.md).

The dashboard has four tabs. **Task rules** says what the task is. **Train**
has the run, its figures and its charts, and is selected whenever a run starts.
**Python SDK** has the scripts for the open graph. **Evaluate** plays trained
policies on conditions you choose.

### The Task rules tab

What the policy is asked to do, before and during training. Open it from the
dashboard, or with **Task rules** in the Environment node's Properties.

- **Whose rules.** While a run trains, its environment's, as they were when it
  started. Otherwise, and whenever you open the tab from an Environment node,
  those of the graph's node with its settings: the node you opened it from, else
  the one the learner trains on. Without an Environment node, a line says to add one.
- **At the top**: the environment, what simulates it and the time of one
  action, then how many observations go to the policy, how many actions come
  back, and the reward and the new state that follow.
- **Check task** runs the task for a moment before you train; see
  [Check a task before training](#check-a-task-before-training).
- **What the environment controls**: how an episode starts, each observation
  and action with its unit and bounds, what else happens during an episode
  (pushes, sensor noise), what is rewarded, and what ends an episode, with the
  step limit. An observation marked "only a value network sees it" is not
  given to the policy. A task's Python terms are marked as terms the
  Engine runs.
- **What the Engine learns**: what the graph's learner (PPO, SAC, TD3 or DQN)
  does with them. A terminal state ends the return; an episode that is only cut
  by a step limit could have gone on, so its return is estimated on.
- **Where the rules come from**: the environment's key and where its plugin
  says the rules are written.
- **Review training plan** goes to the **Train** tab.

The words come from the environment's plugin. "Not described by the plugin"
means it does not tell; the Engine does not guess. If a plugin's rules cannot
be read or do not fit its environment, the tab says why.

#### Check a task before training

**Check task** steps the graph's task with a short, fixed series of actions and
says whether it keeps its rules. It makes four copies of its own: two runs of
two copies, from the same seed. It takes at most 1,100 steps or about 20 s, and
often far less. It is optional: training never waits for it.

| It checks | That |
|---|---|
| **Starts**, **Steps** | The copies can be made, reset and stepped |
| **Finite numbers** | Every observation and reward is a number, not missing or infinite |
| **Same seed, same run** | Both runs give the same values; else results will not repeat |
| **Range of actions** | The middle, the low and the high bound of each action, or each choice, were tried |
| **Episode ends** | Episodes end by a reason the task names or at its step limit, with a final observation |
| **Reward terms** | The named terms add up to the reward |

- **Task checked**: no problems. It also says which copy ended first, at which
  step and why. Open **What was checked** for each result.
- **Problem found**: the list opens with the problem first, with the step, the
  copy and the numbers. You can still train.
- **No problem found, but not everything was checked**: a slow simulator ran out
  of time, or no episode ended in the steps it took.
- After you change a setting, the plugin or a Python term, the old result is no
  longer shown as this task's: use **Check again**.

**Cancel** stops it between two steps; a simulator that is slow to answer is
waited for. The check is also listed in the background tasks. While anything
trains it is not available. An RL run that starts stops it, and so does
unloading the environment's plugin.

### The Train tab

**Header.** A pill says what is happening: **Starting**, **Training**,
**Paused**, **Waiting for the GPU**, and after the run **Reached its target**
(the mean return of the last 100 episodes reached the target return, so it
stopped early), **Ran all its steps**, **Stopped** or **Failed**. Beside it
the update and the steps ("Update 121 · 30,976 of 200,000 steps"; a SAC, TD3
or DQN run: the steps, its updates and its random steps, "212,480 of 1,000,000
steps · 202,480 updates · learning started at 10,000 (random steps
before)", and for TD3 its policy updates, "the policy every 2nd (101,240)"),
after the run the steps and the time it took. Then the progress bar, a line
for the run and its target ("PPO on CartPole-v1 × 8 · stops early at a mean return of
475 over the last 100 episodes"), a line for where it runs, and when it ends
a sentence saying how ("Reached its target: mean return 477.4 ... at update
254"). **Run details** folds out the device route, how the run computes
(**Computes as**: the networks as fused kernels or ArrayFire operations with
the reason, then the Adam step and, for PPO, its sampling, loss and
advantages, each with the provider that runs it or ArrayFire), the steps per
update (SAC, TD3, DQN: the steps between reports and the updates so far) and
the reference.

Under these lines the header says what the run has kept on disk: when it
was last saved, its best policy so far, and **Save now**. At the end of a run
a card compares its best policy with its last one, and a run that was cut off
is offered again. See
[Checkpoints](#checkpoints-go-on-with-a-run-and-keep-its-best-policy).

Buttons: **Pause** / **Resume** and **Stop** while it runs (no **Pause**
while it waits for the GPU); **Play policy**
and **Save policy...** after it; **More** has **Export updates (CSV)...**
(every update's steps, mean return and length, losses, entropy, approximate
KL, clip fraction, explained variance, action spread and speed; it asks where
to save and says where it saved; a SAC, TD3 or DQN run's reports have its
gradient steps, critic and actor loss, mean Q, entropy weight or exploration
rate and replay buffer instead; an environment that names its reward terms
adds a column per term, `reward_<name>`) and **Clear all...**, which asks first: the
run's Play and Save buttons go with it, so save the policy before. While a run
compares its best policy with its last one, **Clear all...** is greyed out:
skip the comparison, or wait for its end, first.

**Stop** saves a checkpoint where the run stops, so that **Train > Resume a
run...** can go on with it later (not when **Keep resume checkpoints** is 0 on
the learner node; the button's hover text says which). The graph toolbar's
**Pause**, **Resume** and **Stop** act on the run too, as do **Pause
Training**, **Resume Training**, **Stop Training** and **Stop and keep a
checkpoint** in the **Train** menu.

**Cards.**
- **Mean return**: of the last 100 episodes, its change over the last 10
  updates, the best so far, the target, and the SB3 reference at this step.
- **Episode length**: of the last 100 episodes.
- **Time** (after the run **Total time**): the time the updates took (time
  paused or waiting for the GPU is left out), the speed now and on average,
  and at most how long the remaining steps take (less if the run reaches its
  target).
- **Updates**: how many, with the last policy and value loss, approximate KL
  and clip fraction (hover for entropy, explained variance and action spread).
- A SAC run shows, after the mean return, **Critic loss** (both Q networks,
  and how many updates it averages; before learning starts, how many random
  steps remain), **Actor loss** (with the mean Q), **Entropy weight** (learned
  or fixed, and its target) and the **Replay buffer** (steps held of its
  size, and where it lives), then episode length, **Speed** (environment
  steps a second and the updates each) and time. A TD3 run shows the same
  cards with **Exploration** (the noise std and the target smoothing) in
  place of the entropy weight. A DQN run shows **Loss** (Huber, and how many
  updates it averages), **Exploration** (the share of random choices now and
  how it falls), **Mean Q** of the chosen actions and the replay buffer.
- On TD3 and SAC, **Actor loss** shows how often actions in the latest policy
  batch came within 0.01 of either normalized limit. **Check action bias**
  means at least 95% of 16 or more rows favored the same limit on one control.
  Check replay and return before changing settings. Some tasks reward extreme
  actions. **Critic loss** shows the mean absolute difference between the
  critics on stored actions. Hover over each loss for details. The CSV includes
  these readings when available. Python training reports expose them under
  `policy_health` when the actor updated.
- An environment's own figures (a curriculum's Difficulty) on a row of their own.

**Where the return comes from.** For an environment that names the parts of
its reward (a plugin's choice; the built-in CartPole names none), a card under
the tiles lists each reward term: its name, the environment's note beside it,
a bar, its part of an episode's return and its share among the parts. Gains
grow to the right of the zero line and costs to its left. The parts are means
over the same last 100 episodes as the mean return, so the row under them,
**Mean return**, is their sum; reward that no term names appears as a row
called *other*. **How episodes ended** gives the share of those episodes cut
at the step limit (*time limit*) and the share each of the environment's own
endings stopped. The card appears once the first episode has finished.

**Charts.** **Episodes** and **Policy diagnostics**, side by side when the
window is wide, and **Reward terms** for an environment that names them. Every update is drawn; each chart has Fit, Log Y, Legend,
Export and its own window. The mouse wheel scrolls the dashboard; **Ctrl +
wheel** zooms a chart (in a chart's own window the wheel zooms).
- **Episodes**: mean return and episode length by environment step. The
  target return is a dashed line. Under the return, the **SB3 reference**:
  the mean of Stable-Baselines3's recorded runs on the same environment with
  the same copies and settings
  (`cyxwiz-engine/resources/rl_reference/ppo_sb3_curves.json`, made by
  `generate_ppo_sb3_curves.py`; SAC's `sac_sb3_curves.json` from
  `generate_sac_sb3_curves.py`, and TD3's `td3_sb3_curves.json` from
  `generate_td3_sb3_curves.py`: InvertedPendulum at the defaults and
  HalfCheetah at its tuned settings; DQN's `dqn_sb3_curves.json` from
  `generate_dqn_sb3_curves.py`: CartPole at its tuned settings with Q layers
  of 256 and 256). The dashboard hides the reference when settings, layer
  widths or copy counts differ. For DQN on CartPole, keep the planned run
  at 50,000 steps to match the recording. At 16% exploration, epsilon reaches
  4% after 8,000 steps. Doubling the run moves that point to 16,000 steps. The
  chart's "exact · all N values" counts the run's own updates.
- **Policy diagnostics**: the learner's main loss first (PPO's policy loss,
  SAC's and TD3's critic loss, DQN's loss), then policy loss, value loss,
  explained variance, entropy, approximate KL, clip fraction, and the action standard deviation
  (continuous actions). SAC: critic loss, actor loss, entropy weight and
  mean Q. TD3: critic loss, actor loss and mean Q. DQN: loss, exploration
  rate and mean Q.
- **Reward terms**: **Return by term**, one line per reward term by
  environment step in the card's colours, beside the mean return they add up
  to. A term that falls while the return rises shows what the policy trades
  away.

A script can report to the same window with `pycyxwiz.rl_update_metric`
(see [Plotting](../user-guide/evaluation/plots-from-python.md#report-reinforcement-learning-metrics-from-a-script)): the pill reads
**Reporting** while values arrive, then **From a script**; the cards show the
last episode reward (best, mean), episode length and policy loss.

### The Python SDK tab

- **Train this graph** is a script that [trains the graph from
  Python](#train-from-python): it loads the environment's plugin, reads the
  saved graph file, prints each update and saves the policy. The tab says when
  the graph has never been saved or holds unsaved changes, and when a task has
  Python terms, which run in the Engine only.
- **Step the environment** is a script that makes one copy of the environment
  with the graph's settings and sends it one random action.
- **Copy** puts a script on the clipboard. Paste it into a `.py` file and run
  it with a Python of its own, outside the Engine.
- The topics under the scripts say what a script needs and how to pause,
  change values and step many copies.

### The Evaluate tab

A high return in training says little about ground, wind or starts the policy
has not met. **Evaluate** plays a trained policy on conditions you choose, with
its best actions, and shows how it did on each.

1. Under **Policies**, check the policy. It is the last run's, or the one
   loaded for the graph; **Load...** takes another saved `.cyxmodel`.
2. Optional: under **Compare with**, load a second policy of the same
   environment. Tick **No action** or **Random actions** to see what a policy
   that learned nothing would get.
3. Under **Conditions**, add what to test. **Suggested by the task** offers
   conditions from the environment's plugin; **Add** makes your own from a
   name, the settings that differ from the policy's own, and its use. Choose a
   name to edit or remove it.
4. Set **Episodes each** and **First seed**, then choose **Evaluate**.

**Use** says whether training met the condition. The Engine refuses to call one
**Held out** when one of the policies was trained with its settings, or when the
environment's plugin says the training of one covered it: a Cart Pole policy
trained for 500 steps has already met every shorter episode. When a plugin
cannot tell, the tab says so and you decide. A first seed that a policy was
trained with is refused too.

Start 1 of a condition is the same start for every policy, so a difference
comes from the policies and not from luck. The exception is two policies trained
with different settings: where a condition does not set them, each plays its
own, and their starts can differ. The tab names those settings; set them in the
condition to compare like with like.

Compare evaluations with the same number of episodes. The episodes of a
condition are played together, and up to 8 at a time the network's results are
rounded a little differently from 9 or more. In a task with contacts, such as a
walking robot, that is enough for one start to end in another way: with
5 episodes and with 10, start 3 can have a different return. **Watch** plays as
many copies as the evaluation did, so it shows the episode in the table.

- **While it runs**, finished conditions appear in the table. **Stop** keeps
  them. Starting a reinforcement learning run stops an evaluation.
- **Results** gives the mean return of the seen and the held-out conditions,
  how many episodes ended early or reached the goal, and a row for each
  condition with a bar of how its episodes ended. Read the return and the bar
  together: a policy that hardly moves also falls less.
- **Choose a condition** to see every start. **Watch** plays that exact start
  in the Policy Playback panel, again and again, with the second policy as a
  ghost. The one that ends first waits at a start for the other, then both
  start again.
- **Export report...** writes the policies (with their files' SHA-256), the
  settings, the seeds and every episode: JSON for the whole record, CSV with a
  row for each episode. Each JSON episode includes
  `initial_observation_sha256`, the SHA-256 of the environment's float32 reset
  observation before policy preprocessing. This identifies the observation
  seen by the policy. Different hidden world states can have the same observation.

To compare with CyxSim Studio, select one saved policy, one condition
with the original settings, 100 episodes, and no baselines. Choose a seed
different from the training seed. Export the completed JSON and open it
with **Test 100 episodes** in Studio. Keep the original model file and
world with the report. Re-saving a policy may change its file digest.

An evaluation stops with an error when an episode passes 100,000 steps: give
the environment a step limit.

## Checkpoints: go on with a run and keep its best policy

A run keeps itself on disk while it trains. A run that was stopped, that
failed, or that was cut off by a crash or a power cut can go on later, and
its best policy is not lost when later updates do worse.

### The Checkpoints settings

The learner node (PPO, SAC, TD3 or DQN) has them under **Checkpoints** in
Properties:

| Setting | Default | What it does |
|---|---|---|
| **Save every (minutes)** | 5 | Minutes between two checkpoints, 0 to 1440. A checkpoint is written between two updates and the training is not held up. 0 writes one only at **Stop** and at the run's end. |
| **Keep resume checkpoints** | 2 | The newest this many stay in the run's folder, 0 to 100. 0 writes none: a run that is cut off then cannot go on. |
| **Compare best and last** | on | When a run ends by itself and its best policy is not its last one, both play the same starts and the better one is kept. |
| **Compared on (starts)** | 100 | Starts each of the two policies plays in that comparison, 10 to 1000. |

A new node starts with the values of **Preferences > Training**, in the rows
under *A new PPO, SAC, TD3 or DQN*.

Each run makes a folder of its own, named after its learner and the time it
started (`ppo-1766759000000`), in the project's `checkpoints` folder, or in
the Engine's folder for runs without a project. A checkpoint in it
(`steps-0000557056`, named after the run's steps) holds the policy, the
optimizers, the statistics, where the run is, the best policy so far and the
graph, and for SAC, TD3 and DQN the replay buffer.

A new checkpoint is sent to the disk before an older one is removed, so a
power cut leaves a whole one. The kept checkpoints of a SAC, TD3 or DQN run
share the files of the replay buffer's older steps (they are on disk once, as
hard links): a file of them that the disk damages is missing from each of
those checkpoints.

### While the run trains

Under the run's lines, the header of the **Train** tab says what the run has
kept: *Saved 2 minutes ago, at update 136. Best so far: 4812.0 at update
131.* Point at the saved part for the checkpoint's folder.

- **Save now** writes a checkpoint at the next update (a SAC, TD3 or DQN run:
  at its next report), whatever the interval. The link reads *Saves at the
  next update*, then *Saving...* while the checkpoint is written. A paused
  run writes nothing: its next update comes once you resume it, and the link
  says so.
- **Best so far** is the update whose mean return over the last 100 episodes
  is the highest of the run. The run keeps that policy beside its last one.
- When a checkpoint cannot be written, as on a full disk, the line says so in
  red with the reason and names the newest checkpoint on disk. The training
  goes on, and the line stays after the run has ended. The run's last
  checkpoint is tried a second time, whole, when the first try fails.
- A run whose **Keep resume checkpoints** is 0 says that it writes none.

### At the end: the best policy or the last one

When a run ends by itself (it ran all its steps or reached its target) and
its best policy is not its last one, the card **Which policy to keep**
appears. The run plays both policies on the same starts, without exploration,
and the card counts the episodes. **Skip, keep the last** ends the comparison;
so does **Stop** on the toolbar. Until it ends, no other training can start.

The card then says which policy the run kept, and why:

- the best one, when it did better on those starts by more than chance
  explains;
- the last one, when it did better, or when the difference is within chance:
  the last one has trained longer.

The rows **Best** and **Last** give each policy's update and steps, its mean
return on those starts, and a bar on one scale for both: the grey line holds
the middle half of its episodes, the mark their median. Under the rows, the
difference start by start, and how much chance alone explains (two standard
errors of the paired differences).

Choose the other row to take that policy instead. **Play policy**, **Save
policy...** and **Evaluate** use the chosen one, a playback that is open
starts again with it, and the run's folder remembers the choice.

When you load another policy afterwards (**Load policy...**, or **Play its
policy** of a run that was cut off), that policy is the one in use. The card
says so and marks neither row; choose **Best** or **Last** to use this run's
policy again.

A run that was stopped or that failed, and a run whose **Compare best and
last** is off, keeps its last policy without a comparison. The card then gives
the two mean returns from training, where the best one is the luckiest of
many averages. You can still choose it.

### A run that was cut off

When you open a graph whose newest run did not end, because the Engine closed
or crashed while it trained, the RL Training Dashboard opens with the card
**Cut off**: *The last run of this graph did not end*, with the run's
learner, environment and copies, when it was saved and where it was.

| Button | What it does |
|---|---|
| **Resume** | Goes on with the run from its last checkpoint, after Train's own checks. Greyed out, with the reason, while another training, a test or a search runs. |
| **Play its policy** | Loads the policy that checkpoint holds and plays it. |
| **Other runs...** | Opens **Resume a run** with every run the folder holds. |
| **Not now** | Hides the card until the graph is opened again. The run stays on disk. |

The card is offered for a run trained with the graph as it is on the canvas.
After a change to the graph, **Resume a run** lists the run and says what
differs.

### Resume a run

**Train > Resume a run...** lists the runs of an RL graph in the same window
as a supervised graph's runs: the run (its environment, its learner and when
it started), where it continues, when it was saved, and whether it can go on.

| Status | Meaning |
|---|---|
| **New episodes** | The run can go on. The networks, optimizers, statistics, random numbers and replay buffer go on as they were; the environment's copies start new episodes, so each loses at most the episode it was in. |
| **Exact** | The run can go on as if it had never stopped: the checkpoint also holds the state of the environment's copies. Only an environment that saves that state gives it. |
| **Raise Total steps** | The run trained all its steps. Raise **Total steps** on the learner node to train it further. |
| **Can't resume** | The graph on the canvas is not the one the run was trained with; the line under the table names the first difference. **Open the run's graph** opens the graph the checkpoint holds, as a copy. |
| **Training now** | The run is training, in this Engine or another one. |

A run goes on exactly when its environment saves its copies in the middle of
their episodes:

- The built-in CartPole-v1 does.
- The Simulation (MuJoCo) plugin's environments do, with any of their
  robustness settings. The exception is a model that turns on MuJoCo's
  sleeping bodies or its IPC flex contacts, or that uses MuJoCo plugins.
- Another plugin's environment does when its author wrote it
  ([Saving the copies](../sdk/plugin-api-reference.md#saving-the-copies-so-that-a-run-goes-on-exactly-api-19)).
- A task with terms written in Python does not: its run starts new episodes.

A run that ended on a failure shows **New episodes** although its checkpoint
holds the copies: with the saved ones it would come to the same step again.
When an environment does not take its saved copies back, as after an update
of its plugin, the run goes on with new episodes, and the hover text of the
header's *Resumed at* line says why.

**Details** lists the checkpoint, its folder, the steps, the mean return, the
best so far, the training time, how the run ended and its policy file.

A run that goes on may train for more steps (**Total steps**) and stop at
another mean return (**Stop at a mean return**, **Target return**); its
**Checkpoints** settings may change too. Any other difference is refused.
**Train** always starts a new run.

After a resume the header says where the run went on (*Resumed at update 137,
with new episodes.* or *in the same episodes.*). The charts hold the updates
the checkpoint had, then the
new ones; the updates the first part made after its last checkpoint are not
in the record. The **Time** card counts both parts together.

## Play, save and load the trained policy

When a run finishes, or you stop it after at least one update, the Engine
keeps its trained policy until the next Train.

- **Play policy** (on the dashboard after the run, or **Play** under
  **Trained policy** in the PPO, SAC, TD3 or DQN node's Properties) opens the **Policy
  Playback** panel and plays one copy of the environment with the policy:
  - **Actions:** *Best* takes the policy's most likely action (the most
    likely choice, or the Gaussian mean; SAC: the squashed mean; TD3: its
    own action; DQN: the highest Q value); *Sampled* draws them as training
    does (TD3: with its noise; DQN: a random choice at its last epsilon).
  - **Speed:** *Real time* steps at the environment's own step time, *x4*
    four times faster, or *As fast as possible*.
  - The panel shows the episode, its step and return, the last returns and
    the action, with Pause / Resume, New episode and Stop.
  - **View > Panels > Policy Playback** (or its sidebar icon) shows or hides
    the panel. Closing it stops the playback; it starts closed at each launch
    (nothing plays yet).
- **Where you see it:**
  - **MuJoCo task:** the **MuJoCo Viewport** opens and shows the copy being
    played. Its own Run / Step / Reset are off while it does ("Policy playback
    is showing this scene"); Stop gives it back the model it had.
  - **The built-in CartPole:** the panel draws the cart and pole.
  - **An environment without a picture:** the panel shows the numbers and a
    return-per-episode line.
- **Save policy...** (dashboard, or **Save...** in Properties) writes one
  `.cyxmodel`. By default it goes in `<project>/exports/<graph name>.cyxmodel`.
  It holds:
  - the RL graph;
  - the policy and value networks with the log standard deviation;
  - the three Adam states;
  - `rl/policy.json`: the environment and its settings, the observation
    normalisation statistics and the PPO updates.
  - The task interface and an acting description for deterministic playback
    in CyxSim Studio. Open the matching MuJoCo world and choose **Load a policy…**
    under the robot's properties, or use **Run with a policy…** in the native
    Godot training scene. Save older policies again to include this description.
  - A SAC policy holds the actor, both Q networks and their targets, the
    learned entropy weight and their Adam states instead (the replay buffer
    is not saved). A TD3 policy holds the actor and its target, both Q
    networks and their targets, and their Adam states. A DQN policy holds
    the Q network, its target and its Adam state.
- **Load policy...** in the PPO, SAC, TD3 or DQN node's Properties loads a saved policy for
  this graph. It is refused, saying what differs, when it was trained on
  another environment or other layer widths.
- **File > Open Model File...** on a policy file shows "PPO on
  <environment>" (or "SAC on ...", "TD3 on ...", "DQN on ...") and offers **Play policy**, which plays it without
  changing the open graph, and **Open its graph**.
- **Loading needs the environment:** the saved graph is compiled as Train
  compiles it, so a MuJoCo task needs the MuJoCo plugin loaded.

Preferences > Simulation > Policy playback sets how the panel starts:
- Actions (default Best).
- Speed (default Real time).
- Whether to play the policy as soon as a run finishes (default off).

Preferences > Simulation > Replay buffer size sets the buffer a new SAC, TD3
or DQN node starts with (Tuned for sets the task's own).

## Train from Python

A script trains the same `.cyxgraph` file with the Engine's own learners. The
compiler, the training run, the choice of device and the saved policy are the
Engine's, so the same graph and seed on the same device give the same numbers
as **Train**.

```python
from pycyxwiz import rl

# rl.load_plugin("plugins/simulation/mujoco")   # when the environment is a plugin's

graph = rl.load_graph("ppo_cartpole.cyxgraph", {"PPO": {"seed": 3}})
print(graph.valid, graph.problems)                # what Compile says

run = graph.train()
for update in run:                                # each update's numbers, as they come
    print(update["steps"], update["mean_return"])

policy = run.policy()
policy.save("cartpole.cyxmodel")                  # opens in Policy Playback
```

Before the first run, verify this computer's devices once in the Engine
(**Preferences > Devices**). The script trains on the device chosen there.

**The graph.** `load_graph(file, changes)` reads a saved graph or one of the
example patterns. `changes` is `{node name: {parameter: value}}`, with the
names the graph file uses. An environment's own setting is
`setting.<name>`, for example `{"Environment": {"setting.max_episode_steps": 200}}`.
A node, parameter or setting that does not exist is an error. The file stays
as it is, and the policy keeps the changed graph. `graph.problems` lists each
message with its `level` (`error`, `warning` or `info`) and `node`.

**The run.** Training goes on in the background, and one run trains at a time.

| `run.` | What it does |
|---|---|
| `for update in run` | gives each update's numbers and ends with the run; raises the reason when the run fails |
| `wait()` | returns `"finished"` or `"stopped"` when the run has ended; raises the reason when it failed |
| `pause()`, `resume()`, `stop()` | as on the dashboard; `stop()` ends after the current update and keeps the policy |
| `state`, `message` | `running`, `paused`, `finished`, `stopped` or `failed`, and why |
| `device` | the device it trains on, and why another than the chosen one when it had to change (`fallback_reason`) |
| `policy()` | the trained policy, once the run has ended |

An update holds `update`, `steps`, `episodes`, `mean_return` and `mean_length`
(of the last 100 episodes, `None` before one ends), `steps_per_second`,
`reward_terms`, `endings`, `environment` (such as a curriculum's difficulty),
`compute_path` and the learner's own numbers: `policy_loss`, `value_loss`,
`approx_kl` and others for PPO; `critic_loss`, `mean_q`, `buffer_size` and
others for SAC, TD3 and DQN.

**Checkpoints.** `graph.train(checkpoints="runs")` keeps the run on disk. The
run makes a folder of its own in `runs` and writes a checkpoint there as the
learner node's **Checkpoints** settings say: every 5 minutes, at a stop and at
the end, and the newest 2 are kept. A checkpoint holds the policy, the
optimizers, the statistics, the replay buffer of SAC, TD3 and DQN, and the
graph. A run that was stopped, cut off or failed goes on from its folder:

```python
from pycyxwiz import rl

graph = rl.load_graph("ppo_cartpole.cyxgraph")
run = graph.train(checkpoints="runs")
run.wait()
print(run.folder, run.saved["steps"])

# Later, also in another process: the runs the folder holds, the newest first
for found in rl.runs("runs"):
    print(found["folder"], found["steps"], found["ended"])

# Go on with the newest for more steps; the graph is the one its checkpoint holds
run = rl.resume(rl.runs("runs")[0]["folder"], {"PPO": {"total_timesteps": 400000}})
print(run.resumed["steps"], run.resumed["same_copies"])
```

| `run.` | What it does |
|---|---|
| `folder` | the run's own folder, for `rl.resume`; `None` when it writes no checkpoints |
| `saved` | the last checkpoint: `checkpoint` (its folder, `None` before the first), `update`, `steps`, `saved_utc`, and `error` when the last one could not be written |
| `save_now()` | writes a checkpoint at the next update, whatever the interval; raises when the run writes none, or trains no more |
| `best` | the update with the highest mean return over 100 episodes so far: `update`, `steps`, `mean_return`; `None` before 100 episodes ended |
| `resumed` | where a run that goes on started: `update`, `steps`, `same_copies`, `copies_note` and `note`; `None` for a new run |
| `compared` | the end of a run whose best policy is not its last one: `state`, `keeps` (`best` or `last`) and, when done, `best`, `last`, `starts`, `difference` and `within_chance` |
| `skip_comparison()` | ends that comparison; the last policy is kept |
| `keep("best")`, `keep("last")` | which policy `policy()` gives, after the run |

`rl.resume(folder, changes)` takes a run's folder or one checkpoint in it. A
run's folder gives its newest checkpoint whose files are whole, and
`resumed["note"]` names a newer one that could not be used.
`changes` may raise the total steps, which is how a run is made longer, and
change the return to stop at and the report interval. A run that would differ
in anything else is refused, and the message names what differs.
`graph.train(resume=folder)` does the same with a graph you loaded. The run
goes on with the same networks, optimizers, statistics, replay buffer and
random numbers. Its copies go on in their episodes when the environment saves
them, as CartPole-v1 and the MuJoCo plugin's environments do; otherwise they
start new episodes. `resumed["same_copies"]` says which, and
`resumed["copies_note"]` says why when the checkpoint held the copies and they
started new episodes all the same. Iterating a run that goes
on gives the updates its checkpoint held first, then the new ones: the record
of the run as it is now, without the updates that were lost after its last
checkpoint.

When a run ends by itself and its best policy is not its last one, both play
the same starts without exploration, and the run keeps the better one. A
difference within chance keeps the last one, which has trained longer.
`run.compared` holds both results, and `policy()` gives the one kept. The run's
folder remembers the choice: `rl.runs(folder)` gives `kept` (`best` or `last`)
and `policy`, the file of the kept policy for `rl.load_policy`.

**The policy.** `rl.load_policy(file)` loads a saved one. `policy.act(observations)`
takes one observation or a row for each copy and gives the best actions;
`best=False, seed=1` samples them. `rl.Env(policy.environment, policy.settings)`
makes the environment it was trained in.

**Comparing policies.** `rl.evaluate(policies, conditions)` does what the
[Evaluate tab](#the-evaluate-tab) does and returns the record the tab exports,
as a dict:

```python
from pycyxwiz import rl

policy = rl.load_policy("cartpole.cyxmodel")
record = rl.evaluate(policy, rl.suggested_conditions(policy), episodes=10, baselines=["random_actions"])
for part in record["results"]:
    print(part["player"], part["condition"], part["mean_return"])
```

`policies` is a policy or a `.cyxmodel` path, a list, or `{name: policy}`. A
condition is a dict: `name`, `settings` (those that differ from the policy's
own) and, optional, `held_out`. Calling a condition held out when training
covered it raises an error.

What a script cannot do:

- Train a task that has [Python terms](rl_task_nodes.md): those run in the
  Engine only, and `graph.problems` says so.
- Run in the Engine's Script Editor or Python console. There `load_graph` and
  `load_policy` say so and stop, because the Engine would not know of the run;
  use **Train** and **Policy Playback** instead.
- Show its run on the RL Training Dashboard.
- Train a graph that learns from a dataset.

A template you open in the Engine also takes the node defaults you saved
there; the script uses the template's own values. A saved graph is the same in
both.

Runnable examples: `examples/python/train_rl_graph.py`, and
`examples/python/resume_rl_run.py` for a run that is stopped and goes on.

## Code Gen

With **Code Gen** selected, **Generate** writes the same run as a Python
script: Stable-Baselines3's PPO (or SAC, TD3 with its NormalActionNoise, or DQN) on the Engine's own environments
(`pycyxwiz.rl`, the same physics), with the graph's layer widths,
activation and settings (and VecNormalize when normalising). Layers SB3's
MlpPolicy cannot express are named in a comment. When the graph does not
compile (for example its environment comes from a plugin that is not
loaded), the script stops at its first line with the reasons.

## How well it learns

On 2026-11-09 with the tuned settings (SB3 recorded on MuJoCo 4.0.1, 2026-12-09):

| Environment | Engine (test) | SB3 2.7.1 on the same environment |
|---|---|---|
| CartPole-v1, mean return 475 | 69,376 steps (test_ppo_trainer); 88,320 from the graph (test_rl_graph_training) | 3 seeds: 59,648 / 64,256 / 72,192 |
| InvertedPendulum-v5, mean return 950 | 122,880 steps | 10 seeds: 9 reach it, from 116,736 to 196,608 steps (median 120,832) |
| HalfCheetah-v5, final mean return after 1,000,000 steps (2026-12-26, seeds 1-3, CUDA, MuJoCo 4.0.1) | 4,828.5 / 5,045.5 / 5,215.7 | 3 seeds: 5,115.6 / 4,834.9 / 4,812.0 |

The gate passes HalfCheetah: every seed must reach 3,936.7 (80 % of the mean of
SB3's three, 4,920.8) and the mean of the Engine's seeds, 5,029.9, must reach
SB3's lowest, 4,812.0. A run took 10 to 16 minutes on a GTX 1050 Ti.

On MuJoCo 3.17.0 (2026-11-11) the Engine gave 4,675.9 / 5,087.8 / 3,787.0 and
SB3 2,973.2 / 4,651.1 / 4,660.6. MuJoCo 4.0.1 changes this robot's motion, so
runs of the two versions cannot be compared.

SAC, 2026-11-18/19, seeds 1-3 on CUDA (a GTX 1050 Ti, `cyxwiz-rl-stability-gate --sac`):

| Environment | Engine | SB3 2.7.1 on the same environment, 3 seeds |
|---|---|---|
| InvertedPendulum-v5, mean return 950 (defaults, 1 copy) | 105,000 / 105,000 / 102,000 steps (12-16 minutes each) | 105,625 / 107,585 / 108,679 |
| HalfCheetah-v5, final mean return after 1,000,000 steps (RL Zoo's settings) | 9,663 / 8,348 / 11,099 (about 2-3 hours each, 100-160 steps a second) | 9,779 / 10,747 / 7,845 |

On the CPU SAC runs layer by layer and is much slower; HalfCheetah's
1,000,000 steps are a GPU run.

TD3, 2026-11-23, seeds 1-3 on CUDA (`cyxwiz-rl-stability-gate --td3`, layers of 400 and 300):

| Environment | Engine | SB3 2.7.1 on the same environment |
|---|---|---|
| InvertedPendulum-v5, mean return 950 (defaults with Gaussian noise 0.1, 1 copy) | 121,000 / 105,000 / 101,000 steps (13-18 minutes each) | 114,373 / 123,105 / 109,016 |
| HalfCheetah-v5, final mean return after 1,000,000 steps (RL Zoo's settings) | 9,789 / 9,772 / 8,906 (about 2 hours 20 minutes each) | 6 seeds: 10,275 / 10,355 / 10,325 / 9,999 / 7,734 / 8,973 |

On HalfCheetah the Engine's mean (9,489) is 98.7 % of SB3's six seeds'
(9,610). SB3's first three seeds happen to lie close together; seeds 4-6
show its usual spread.

DQN, 2026-11-24, CartPole-v1 at RL Zoo's settings (50,000 steps, Q layers of
256 and 256), 8 seeds each (`cyxwiz-rl-stability-gate --dqn`): the mean
return of the last 100 episodes over the second half of the run (25,000 to
50,000 steps), averaged over the seeds, is 154.4 on CUDA (about 1-2 minutes
a run) and 165.5 on the CPU, against SB3's 154.6 (its seeds range from 80.9
to 217.4). At these settings neither reaches a mean of 475 in 50,000 steps:
the training episodes still explore 4 % of the time, and DQN on CartPole
can lose what it learned late in a run (one SB3 seed fell from 252 to 42 in
its last 5,000 steps).

### The PPO stability gate

Contributors check PPO against Stable-Baselines3 with two tools from a build
tree: `cyxwiz-rl-stability-gate` trains one task and seed the way Train does
and writes a report, and `cyxwiz-engine/tests/judge_rl_stability_gate.py`
judges a set of reports against SB3's recorded runs in
`ppo_sb3_curves.json`:

```bash
# InvertedPendulum needs the Simulation (MuJoCo) add-on's folder; CartPole does not
cyxwiz-rl-stability-gate InvertedPendulum-v5 1 reports/ip_s1.json plugins/simulation/mujoco
# ... seeds 2 to 10 the same way, then:
python cyxwiz-engine/tests/judge_rl_stability_gate.py reports
```

The judge prints one line per task and device and exits with 1 when a
group fails:

- **CartPole-v1 and InvertedPendulum-v5** (the run stops at its target
  return) pass when the share of seeds that reach the target is not below
  SB3's, and the median step at which those seeds reach it lies inside SB3's
  range (its earliest to its latest reach). A single seed outside that range
  is printed as a report and does not fail the gate: at ten seeds, which seed
  is slow is chance. Run InvertedPendulum on ten seeds, as SB3's ten
  recorded seeds are.
- **HalfCheetah-v5** (the run goes its whole 1,000,000 steps) passes when
  every seed's final mean return is at least 80 % of SB3's mean final return
  and the seeds' mean is at least SB3's lowest seed.
- A group with fewer finished seeds than SB3 recorded fails, and so does a
  run that left its expected compute path, failed or was stopped, or ran a
  smaller step budget than SB3's. Two reports for one seed are refused.

The judge takes PPO reports only. The SAC and TD3 gates are judged by hand
from their reports: on InvertedPendulum the share of seeds reaching 950 is
not below SB3's and no seed reaches it later than SB3's latest; on
HalfCheetah the final-return rule above. The DQN gate compares the mean
return over the second half of the run, as described above.

## Not yet

- Exporting the policy to ONNX, and starting a new run from a saved policy
  file (its optimizer states are in the file). A run goes on from its own
  checkpoints: see
  [Checkpoints](#checkpoints-go-on-with-a-run-and-keep-its-best-policy).
- Algorithms other than PPO, SAC, TD3 and DQN (DQN's variants, Double and
  dueling DQN and prioritised replay, are not offered);
  learning-rate schedules (RL Zoo's CartPole settings use linear ones, the
  preset uses them as constants).
- Training a model that has no task. The Engine trains CartPole-v1 (built
  in), Inverted Pendulum and Half Cheetah (the Simulation (MuJoCo) add-on).
  Cart-Pole Swing-Up (the MuJoCo model, not CartPole-v1), Hopper, Walker 2D,
  Reacher 2D, Pusher and every Menagerie robot (the Google Robot, the Unitree
  humanoids, ...) load and run in the [MuJoCo Viewport](mujoco_viewport.md),
  but have no task: nothing says what the policy observes, what earns reward
  and when an episode ends.
- Building a task for the Simulation (MuJoCo) add-on's models from nodes
  (the add-on does not offer an environment that takes its task from the
  graph; see [Build a task from nodes](rl_task_nodes.md) for plugins that
  do), from the MuJoCo Plant, Observation Filter and Reward Function nodes,
  or writing one in Python, for these learners. Meanwhile you
  can train such a model from a script: see
  [Your own task in Python](rl_environments.md#your-own-task-in-python).
