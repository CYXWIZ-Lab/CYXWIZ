"""Plugin environments for reinforcement learning as Gymnasium environments: load_plugin(folder), environments(), Env(id, **settings) (a gymnasium.Env) and VectorEnv(id, num_envs, **settings) (a gymnasium VectorEnv with same-step autoreset). Stable-Baselines3, CleanRL or your own code then train on exactly the physics the Engine trains on. load_graph(file) trains a graph with the Engine's own learners (train(checkpoints=folder) keeps the run on disk, resume(folder) goes on with it and runs(folder) lists what a folder holds), load_policy(file) plays what one learned, and evaluate(policies, conditions) compares policies on the same starts. Needs numpy, gymnasium 1.1 or newer (same-step autoreset) and the _cyxwiz_envs module built with the Engine; see docs/usage/rl_environments.md."""

# Compiled into pycyxwiz and installed as the submodule pycyxwiz.rl when
# pycyxwiz is imported.

import importlib as _importlib

__all__ = ["load_plugin", "environments", "Env", "VectorEnv", "load_graph", "load_policy",
           "suggested_conditions", "evaluate", "resume", "runs"]

_classes = {}


def _native():
    try:
        return _importlib.import_module("_cyxwiz_envs")
    except ImportError as error:
        raise ImportError(_why_no_host(error)) from error


def _why_no_host(error):
    """Why _cyxwiz_envs did not import: not there, built for another Python, or a library it needs is missing."""
    import glob
    import os
    import sys
    found = [path for folder in sys.path
             for path in sorted(glob.glob(os.path.join(glob.escape(folder or "."), "_cyxwiz_envs*")))
             if path.endswith((".pyd", ".so"))]
    if not found:
        return ("pycyxwiz.rl needs the _cyxwiz_envs module, which is built with the Engine and sits next to "
                "pycyxwiz. Add that folder to sys.path.")
    if isinstance(error, ModuleNotFoundError) and error.name == "_cyxwiz_envs":
        return "%s is built for another Python; this is Python %d.%d." % (found[0], *sys.version_info[:2])
    return ("%s did not load (%s). A library it needs may be missing: keep it in the Engine's folder, and make "
            "ArrayFire's folder known with os.add_dll_directory when it is installed elsewhere." % (found[0], error))


def load_plugin(folder):
    """Loads and starts the plugin in `folder` (the one holding plugin.json); returns its id."""
    native = _native()
    try:
        return native.load_plugin(str(folder))
    except RuntimeError as error:
        # Two builds on one path: say which module spoke, and its plugin API
        raise RuntimeError("%s (loaded with %s, plugin API %s)" % (
            error, native.__file__, getattr(native, "plugin_api", "unknown"))) from None


def environments():
    """The environments the loaded plugins offer: one dict each.

    key, id, name, sizes, action range and settings; observation (its groups of
    numbers: name, size, unit, and policy_sees: False for what only a value
    network may see) and actions (name, unit, low and high, or how many choices
    and their names); reward_terms (the parts of its reward: name, note) and
    endings (the names of what ends an episode before its step limit). The environment_info of an Env or VectorEnv has
    the same, worked out with its settings, and quantities: what it can
    measure (name, label, group, description, size, unit); here that list is
    empty.
    """
    return _native().environments()


def load_graph(file, changes=None):
    """Reads a reinforcement learning graph (.cyxgraph) and compiles it as the Engine does.

    changes: {node name: {parameter: value}}, used for this graph object and
    kept in the policy it trains; the file is not changed. The result has
    valid, problems, learner, environment, settings and observation_size.
    train() starts the run on the device chosen in the Engine's Preferences >
    Devices: iterate it for each update's numbers, or wait() for its end;
    pause(), resume(), stop(), state, message, device and, after its end,
    policy(). Load the plugin of the graph's environment first. Not for a
    script inside the Engine, which trains with Train.

    train(checkpoints=folder) keeps the run on disk: it makes a folder of its
    own in `folder` (run.folder) and writes a checkpoint there as the learner
    node's Checkpoints settings say (every 5 minutes, at a stop and at the
    end; the newest 2 are kept), and save_now() asks for one at the next
    update. run.saved says what the last one holds, run.best which update had
    the highest mean return over 100 episodes. A run whose best policy is not
    its last plays both on the same starts when it ends (run.compared);
    policy() then gives the one it kept, and keep("best") or keep("last")
    chooses. train(resume=run_folder) goes on with a run with this graph;
    see resume().
    """
    return _native().Graph(file, changes or {})


def resume(folder, changes=None):
    """Goes on with a training run from its checkpoints and returns the Run.

    folder: the run's own folder (run.folder, or "folder" of an entry of
    runs()), or one checkpoint in it; a run's folder gives its newest
    checkpoint that can be used. The graph is the one the checkpoint holds.
    changes ({node name: {parameter: value}}) may raise the total steps, which
    is how a run is made longer, and change the return it stops at and the
    report interval; a run that would differ in anything else is refused with
    what differs. run.resumed says where it started; its copies start new
    episodes unless the environment saves its copies, as CartPole-v1 and
    the MuJoCo plugin's environments do (resumed["same_copies"]; when the
    checkpoint held them and they started anew all the same,
    resumed["copies_note"] says why). Iterating the run gives the updates its
    checkpoint held first, then the new ones. Load the environment's plugin
    first.
    """
    return _native().resume(folder, changes or {})


def runs(folder):
    """The training runs a checkpoints folder holds, the one saved last first.

    Each is a dict by the run's newest checkpoint: folder (the run's own, for
    resume()), checkpoint, learner, environment, copies, update, steps,
    total_steps, mean_return, best_update, best_mean_return, saved_utc,
    seconds, same_copies, ended ("finished", "stopped" or "failed"; None when
    it was cut off or trains now), kept ("best" or "last" when the ended run
    had a best policy apart from its last one, else None), policy (the file of
    the policy it kept, for load_policy()) and training (a process trains it
    now).
    """
    return _native().runs(folder)


def load_policy(file):
    """Loads a saved policy (.cyxmodel): act(observations), save(file), environment, settings, steps, mean_return.

    The plugin of its environment must be loaded.
    """
    return _native().load_policy(file)


def suggested_conditions(policy):
    """The conditions the policy's environment suggests for testing it: a list for evaluate().

    Each is a dict with name, text (what it tests), settings (those that differ
    from the policy's own) and held_out: True only when the environment's plugin
    says training could not have met it.
    """
    return _native().suggested_conditions(policy)


def evaluate(policies, conditions, episodes=10, seed=2000000, baselines=()):
    """Plays trained policies on conditions, each on the same starts; returns the record as a dict.

    policies: a policy or a .cyxmodel's path, a list of them, or {name: policy
    or path}, all of one environment. conditions: dicts with name, settings
    (those that differ from each policy's own) and, optional, held_out: True or
    False, which says whether training met it. One called held out that the
    training of any of the policies covered is an error; so is, where held_out
    is given, a seed a policy was trained with. Every name is used once.
    episodes is for each condition; seed gives the first one's starts.
    baselines: "no_action" and "random_actions".

    The record is what the Engine's Evaluate tab exports: players, conditions,
    goals and results, one for each player and condition, with mean_return and
    every episode's return, steps and how it ended. Ctrl+C stops it. Not for a
    script inside the Engine.
    """
    import json
    import os
    native = _native()
    if isinstance(policies, (str, os.PathLike)) or hasattr(policies, "act"):
        policies = [policies]
    named = hasattr(policies, "items")
    players, names = [], set()
    for name, policy in policies.items() if named else ((None, policy) for policy in policies):
        path = "" if hasattr(policy, "act") else os.fspath(policy)
        if name is None:
            name = base = os.path.splitext(os.path.basename(path))[0] or "policy"
            count = 2
            while name in names:
                name, count = "%s (%d)" % (base, count), count + 1
        names.add(name)
        players.append((str(name), "", native.load_policy(path) if path else policy, path))
    if isinstance(baselines, str):
        baselines = [baselines]
    players += [({"no_action": "No action", "random_actions": "Random actions"}.get(kind, kind), kind, None, "")
                for kind in baselines]
    listed = []
    for condition in conditions:
        unknown = set(condition) - {"name", "text", "settings", "held_out"}
        if "name" not in condition or unknown:
            raise ValueError("A condition is a dict with name, settings and held_out%s." % (
                ", not " + ", ".join(sorted(map(str, unknown))) if unknown else ": this one has no name"))
        listed.append((str(condition["name"]), _settings(condition.get("settings"), {}), condition.get("held_out")))
    return json.loads(native.evaluate(players, listed, int(episodes), int(seed)))


def _settings(settings, extra):
    merged = dict(settings or {})
    merged.update(extra)
    return {str(key): str(value) for key, value in merged.items()}


def _term_names(info):
    """The reward terms' names, a repeated one numbered, so that the parts still add up to the reward."""
    names = []
    for term in info["reward_terms"]:
        name, count = term["name"], 2
        while name in names:
            name, count = "%s (%d)" % (term["name"], count), count + 1
        names.append(name)
    return names


def _policy_sees(info, rows, out, name):
    """The numbers of the rows a policy may see. Those only a value network may see go into `out`."""
    seen = info["policy_observation_size"]
    if seen < info["observation_size"]:
        out[name] = rows[..., seen:]
        return rows[..., :seen]
    return rows


def _spaces(info):
    import numpy as np
    from gymnasium import spaces
    observation = spaces.Box(-np.inf, np.inf, shape=(info["policy_observation_size"],), dtype=np.float32)
    choices = [action["choices"] for action in info["actions"]]
    if info["discrete_actions"]:
        action = spaces.Discrete(info["action_count"])
    elif all(choices):
        action = spaces.MultiDiscrete(choices)
    elif any(choices):
        raise ValueError("%s takes numbers and choices in one action: pycyxwiz.rl has no action space for both "
                         "together." % info["name"])
    else:
        action = spaces.Box(np.array(info["action_low"], dtype=np.float32),
                            np.array(info["action_high"], dtype=np.float32), dtype=np.float32)
    return observation, action


def _make_classes():
    import gymnasium as gym
    import numpy as np
    from gymnasium.vector import AutoresetMode, VectorEnv as _GymVectorEnv
    from gymnasium.vector.utils import batch_space

    class Env(gym.Env):
        """One copy of a plugin environment as a gymnasium.Env.

        A step's info holds reward_terms ({name: its part of the reward}) for an
        environment that names them, and ended_by (a name of its endings) when
        one of them ended the episode. The info of a step and a reset holds
        value_only (the numbers only a value network may see) for an environment
        that has some."""

        metadata = {"render_modes": []}

        def __init__(self, environment, settings=None, **kwargs):
            native = _native()
            self._batch = native.Batch(environment, 1, _settings(settings, kwargs))
            self.environment_info = self._batch.info
            self.observation_space, self.action_space = _spaces(self.environment_info)
            self._discrete = self.environment_info["discrete_actions"]
            self._terms = _term_names(self.environment_info)
            self._next_obs = None  # the episode the plugin started when the last one ended

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs, self._next_obs, info = self._next_obs, None, {}
            if seed is not None or obs is None:
                obs = self._batch.reset(int(self.np_random.integers(0, 2**63 - 1)) if seed is None else seed)[0]
            return _policy_sees(self.environment_info, obs, info, "value_only"), info

        def step(self, action):
            actions = np.asarray(action, dtype=np.float32).reshape(1, -1)
            obs, rewards, terminated, truncated, final_obs, parts, by = self._batch.step(actions)
            info = {}
            if self._terms:
                info["reward_terms"] = {name: float(part) for name, part in zip(self._terms, parts[0])}
            if by[0] >= 0:
                info["ended_by"] = self.environment_info["endings"][by[0]]
            ended = bool(terminated[0] or truncated[0])
            if ended:
                self._next_obs = obs[0]
            seen = _policy_sees(self.environment_info, final_obs[0] if ended else obs[0], info, "value_only")
            return seen, float(rewards[0]), bool(terminated[0]), bool(truncated[0]), info

        def close(self):
            self._batch.close()

    class VectorEnv(_GymVectorEnv):
        """`num_envs` copies of a plugin environment stepped together (same-step autoreset:
        an ended copy's last observation is info["final_obs"], masked by info["_final_obs"]).

        info["reward_terms"] is {name: each copy's part of its reward}; info["ended_by"] holds for
        each copy the name of the ending that ended it, masked by info["_ended_by"]. The numbers
        only a value network may see are in info["value_only"], those of an ended copy's last
        observation in info["final_value_only"], for an environment that has some."""

        metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}

        def __init__(self, environment, num_envs, settings=None, **kwargs):
            native = _native()
            self._batch = native.Batch(environment, int(num_envs), _settings(settings, kwargs))
            self.environment_info = self._batch.info
            self.num_envs = int(num_envs)
            self.single_observation_space, self.single_action_space = _spaces(self.environment_info)
            self.observation_space = batch_space(self.single_observation_space, self.num_envs)
            self.action_space = batch_space(self.single_action_space, self.num_envs)
            self._terms = _term_names(self.environment_info)
            self._endings = np.array(self.environment_info["endings"] + [""], dtype=object)  # -1: none
            self._every = np.ones(self.num_envs, dtype=bool)
            self._np_random_seed = None

        def reset(self, *, seed=None, options=None):
            if seed is None:
                seed = int(np.random.default_rng().integers(0, 2**63 - 1))
            if isinstance(seed, (list, tuple)):
                seed = seed[0]
            self._np_random_seed = seed
            info = {}
            return self._see(self._batch.reset(int(seed)), info, "value_only", self._every), info

        def _see(self, rows, info, name, which):
            seen = _policy_sees(self.environment_info, rows, info, name)
            if name in info:
                info["_" + name] = which  # as Gymnasium marks the copies an entry is about
            return seen

        def step(self, actions):
            batch = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, -1)
            obs, rewards, terminated, truncated, final_obs, parts, by = self._batch.step(batch)
            ended, info = terminated | truncated, {}
            obs = self._see(obs, info, "value_only", self._every)
            if ended.any():
                info["final_obs"], info["_final_obs"] = self._see(final_obs, info, "final_value_only", ended), ended
            if self._terms:
                info["reward_terms"] = {name: parts[:, at] for at, name in enumerate(self._terms)}
                info["_reward_terms"] = self._every
            if (by >= 0).any():
                info["ended_by"], info["_ended_by"] = self._endings[by], by >= 0
            return obs, rewards, terminated, truncated, info

        def close_extras(self, **kwargs):
            self._batch.close()

    return {"Env": Env, "VectorEnv": VectorEnv}


def __getattr__(name):
    # Env and VectorEnv need gymnasium: made on first use, so importing
    # pycyxwiz does not need it.
    if name in ("Env", "VectorEnv"):
        if not _classes:
            _classes.update(_make_classes())
        return _classes[name]
    raise AttributeError(f"module 'pycyxwiz.rl' has no attribute '{name}'")
