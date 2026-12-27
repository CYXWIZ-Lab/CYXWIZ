# Environments for reinforcement learning

A plugin can offer environments a policy learns in. The Engine is the
learner: it asks for many copies of one environment, sends an action to each
copy and reads back what each copy observed and earned. The plugin only
simulates. Plugin authors: see `IEnvironmentProvider` in the
[plugin API reference](../sdk/plugin-api-reference.md).

Training a policy from the graph: see [Training a policy](rl_training.md)
(Environment, Policy Head, Value Head and PPO nodes). This page covers the
environments themselves and how to use them from Python.

A plugin can also offer an environment whose task is put together in the
graph, from Observations, Rewards, Ends, Start and Actions nodes: see
[Build a task from nodes](rl_task_nodes.md). Plugin authors: `ITaskProvider`
in the plugin API reference.

## Built in: CartPole-v1

The Engine itself offers Gymnasium's classic-control **CartPole-v1**, with no
plugin installed (key `cyxwiz.builtin:CartPole-v1`): observes 4 values (cart
position and speed, pole angle and speed), takes one of 2 actions (0 pushes
left, 1 pushes right), +1 each step, ends when the pole leans past 12 degrees
or the cart leaves [-2.4, 2.4], cut at 500 steps; one step is 0.02 s. Its one
setting is `max_episode_steps` (0 keeps 500). The **Task rules** tab of the
[RL Training Dashboard](rl_training.md#the-task-rules-tab) says the same in
words, as it does for a plugin's environments. Each step replayed in Gymnasium
gives the same observation, reward and ending to 1e-5. It saves its copies, so
a run on it that is resumed goes on in the same episodes
([Resume a run](rl_training.md#resume-a-run)).

## The MuJoCo plugin's environments

| Environment | Observes | Actions | Episode | One step |
|---|---|---|---|---|
| `InvertedPendulum-v5` | 4 (cart and pole position and speed) | 1, force in [-3, 3] | 1000 steps; ends when the pole leans past 0.2 rad | 0.04 s |
| `HalfCheetah-v5` | 17 (joint positions without x, and speeds) | 6, torques in [-1, 1] | 1000 steps | 0.05 s |

They are Gymnasium's MuJoCo tasks (version 5): the same model files
(Gymnasium's, MIT licence, in the plugin's `assets` folder), observations,
rewards, endings and start-state noise, so returns compare with Gymnasium's.
Replayed in Gymnasium from the same start state with the same actions they
give the same observations and rewards to 1e-5.

They save their copies in the middle of their episodes: MuJoCo's state of
each copy, its random numbers, its ground, thrown objects and factors, and the
curriculum. A run that is resumed takes them back and steps to the same
numbers as a run that was never stopped
([Resume a run](rl_training.md#resume-a-run)). Copies saved by another
version of MuJoCo, by a version of the plugin that keeps them in another
layout, with other settings, or in a model file of another size are not taken
back: the run then starts new episodes and says why. A model that turns on MuJoCo's sleeping bodies or its IPC flex contacts,
or that uses MuJoCo plugins, does not save its copies.

Settings (every one is checked: a word where a number belongs, a value under
its minimum, a fraction where a whole number belongs, or a name the
environment does not have is an error, never a silent default):

| Setting | Environments | Default |
|---|---|---|
| `frame_skip` | both | 2 (pendulum), 5 (cheetah): model steps per environment step |
| `reset_noise_scale` | both | 0.01 (pendulum), 0.1 (cheetah) |
| `forward_reward_weight`, `ctrl_cost_weight` | `HalfCheetah-v5` | 1.0, 0.1 |
| `max_episode_steps` | both | 0 = the environment's own limit |
| `threads` | both | 0 = one per core, up to the number of copies |

One seed gives the same runs on any number of threads: copy `i` draws its
randomness from the seed and `i` only. A copy whose episode ends starts its
next episode in the same step. On this development PC (12 threads) a batch
steps about 185,000 pendulum or 44,000 to 62,000 cheetah environment steps a
second with 64 copies, and 64,000 or 21,000 with one copy.

## From Python (`pycyxwiz.rl`)

Without the Engine running, in any Python that has numpy and gymnasium 1.1 or
newer (its same-step autoreset), with
the folder holding `pycyxwiz` and `_cyxwiz_envs` (the Engine's `bin` folder)
on `sys.path`:

```python
from pycyxwiz import rl

rl.load_plugin("plugins/simulation/mujoco")   # the folder holding plugin.json
print([e["id"] for e in rl.environments()])

env = rl.Env("InvertedPendulum-v5")             # a gymnasium.Env
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

envs = rl.VectorEnv("HalfCheetah-v5", 16, ctrl_cost_weight=0.05)  # a gymnasium VectorEnv
```

- The plugin cuts an episode at its step limit itself: add no `TimeLimit`
  wrapper.
- `rl.Env`: after an episode ends, `reset()` without a seed gives the episode
  the plugin already started; `reset(seed=...)` starts every copy again.
- `rl.VectorEnv` resets an ended copy in the same step (Gymnasium's
  same-step autoreset): its last observation is in `info["final_obs"]`,
  marked in `info["_final_obs"]`.
- A step says where the reward came from: `info["reward_terms"]` has each
  named part of it (a number for `Env`, one per copy for `VectorEnv`). When an
  ending of the task ended the episode, `info["ended_by"]` is its name; for
  `VectorEnv` a name for each copy, marked in `info["_ended_by"]`.
- An action that is one choice is a `Discrete` space, several choices are a
  `MultiDiscrete` one, and numbers are a `Box`. An environment that takes
  numbers and choices in one action is refused.
- Numbers only a value network may see (a plugin marks them, such as the
  friction of the ground) are not in the observation. They are in
  `info["value_only"]` at a reset and a step. `VectorEnv` has those of an ended
  copy's last observation in `info["final_value_only"]`, marked in
  `info["_final_value_only"]`.
- `env.environment_info` describes the environment with its settings:
  `"observation"` (its groups of numbers with name, size and unit), `"actions"`
  (name, unit and range, or the choices), `"reward_terms"`, `"endings"` and `"quantities"` (what it can measure, with
  each size and unit) beside the sizes and the settings.
- Terms written in Python for a task are the Engine's: this module runs the
  plugin's own.
- A plugin permission the Engine would ask you about is refused in this
  process, which cannot ask.

When it does not load, the error says which file is at fault:

| The error says | Do this |
|---|---|
| `API version mismatch: plugin requires ..., engine provides ...` | The plugin is newer than the `_cyxwiz_envs` file named at the end of the message. Use the one of an Engine at least as new as the plugin, and take older Engine folders off `sys.path`. |
| `... is built for another Python` | Run the Python version the Engine was built with: 3.12 for the released packages. |
| `... did not load` | A library is missing. Keep the module in the Engine's folder. If ArrayFire is installed elsewhere, call `os.add_dll_directory` with its `lib` folder before the import (Windows). |

To train with the Engine's own learners from a graph file, see
[Train from Python](rl_training.md#train-from-python).

Stable-Baselines3 trains on it as on any Gymnasium environment:

```python
from stable_baselines3 import PPO
model = PPO("MlpPolicy", rl.Env("InvertedPendulum-v5"), seed=0)
model.learn(total_timesteps=100_000)
```

## Your own task in Python

An environment the Engine trains needs a task: what the policy observes, the
reward, when an episode ends and how it starts. Only the environments above
have one. For any other MuJoCo model (a Menagerie robot you downloaded, your
own MJCF file) you can write the task yourself as a Gymnasium environment with
the `mujoco` Python package and train it with Stable-Baselines3 in the Script
Editor. Install `mujoco`, `gymnasium` and `stable-baselines3` in the Python the
Script Editor uses first.

```python
import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import SAC


class Reach(gym.Env):
    """Move a site of the robot (its gripper, say) to a fixed target."""

    def __init__(self, model_path, tip_site, target):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.tip_site = tip_site
        self.target = np.asarray(target, dtype=np.float64)
        low, high = self.model.actuator_ctrlrange.T
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        size = self.model.nq + self.model.nv
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float64)

    def _observe(self):
        return np.concatenate([self.data.qpos, self.data.qvel])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self._observe(), {}

    def step(self, action):
        self.data.ctrl[:] = action
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        distance = np.linalg.norm(self.data.site(self.tip_site).xpos - self.target)
        reward = -distance - 0.01 * float(np.square(action).sum())
        return self._observe(), reward, bool(distance < 0.02), False, {}


env = gym.wrappers.TimeLimit(Reach("path/to/scene.xml", "your_tip_site", [0.5, 0.0, 0.8]), 500)
SAC("MlpPolicy", env, seed=0).learn(total_timesteps=200_000)
```

Name a site your model has (turn on **Labels > sites** in the MuJoCo Viewport
to see them) and a target it can reach. Every actuator needs a `ctrlrange`: one
without gets the range 0 to 0 and never moves. This runs in Python, outside the Engine's
own learners: no RL Training Dashboard, viewport playback or `.cyxmodel`
policy. For the Engine's learners, a plugin that offers an environment which
takes its task from the graph lets you build the task from nodes: see
[Build a task from nodes](rl_task_nodes.md).

## Checks

- `cyxwiz-plugin-check <plugin folder>` steps each environment a plugin offers
  and holds it against
  [the environment rules](../sdk/plugin-api-reference.md#what-the-check-asks-of-an-environment).
- `test_mujoco_environments` (settings, autoreset, the same runs on 1, 3 and
  4 threads, steps a second); `plugins/simulation/mujoco/tests/mujoco_gymnasium_parity.py`
  replays its trajectories in Gymnasium; `test_mujoco_python_envs.py` checks
  `pycyxwiz.rl` with Gymnasium's environment checker and runs SB3 PPO.
  `cyxwiz-engine/tests/test_classic_control_gymnasium.py` replays CartPole
  steps in Gymnasium. Configure with
  `-DCYXWIZ_RL_ORACLE_PYTHON=<python with gymnasium>` to register the Python
  checks in ctest.
