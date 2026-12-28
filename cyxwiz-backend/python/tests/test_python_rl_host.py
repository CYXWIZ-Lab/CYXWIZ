# SPDX-License-Identifier: Apache-2.0
"""pycyxwiz.rl's plugin host, _cyxwiz_envs: it loads, and says what does not fit.

The module built with this Engine imports beside pycyxwiz and offers the
Engine's own environment; a plugin made for a newer plugin API is refused with
the module and the API it has; a module that is missing, made for another
Python or broken each say so. A plugin of only environments describes groups of
observations and several choices. Needs no numpy or gymnasium; with both it
also checks the spaces and what a step gives. Run with the Python pycyxwiz was
built for:

    python test_python_rl_host.py <folder holding pycyxwiz> <folder holding _cyxwiz_envs> <environment_plugin_cpp library>

Exit code 0 when every check passes.
"""
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

# The plugin loader caches the test library. Set its user folders before importing the host.
user = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["LOCALAPPDATA"] = os.path.join(user.name, "AppData", "Local")
os.environ["APPDATA"] = os.path.join(user.name, "AppData", "Roaming")
os.environ["HOME"] = user.name
os.environ["XDG_CACHE_HOME"] = os.path.join(user.name, ".cache")
os.environ["XDG_STATE_HOME"] = os.path.join(user.name, ".local", "state")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
check = Checks()
host_folder = os.path.abspath(sys.argv[2])
sys.path.append(host_folder)
rl = cyx.rl


def refusal(call):
    try:
        call()
    except (ImportError, RuntimeError, ValueError) as error:
        return str(error)
    return ""


# ---- The module of this build
keys = [e["key"] for e in rl.environments()]
check("cyxwiz.builtin:CartPole-v1" in keys, "the Engine's own CartPole is offered: %s" % keys)
import _cyxwiz_envs  # noqa: E402
check(os.path.dirname(os.path.abspath(_cyxwiz_envs.__file__)).lower() == host_folder.lower(),
      "the module of the asked folder loads: " + _cyxwiz_envs.__file__)

# ---- A plugin made for a newer plugin API
api = _cyxwiz_envs.plugin_api
major, minor = api.split(".")[:2]
with tempfile.TemporaryDirectory() as folder:
    newer = "%s.%d.0" % (major, int(minor) + 1)
    with open(os.path.join(folder, "plugin.json"), "w", encoding="utf-8") as f:
        json.dump({"id": "test.newer", "name": "Newer", "version": "1.0.0", "api_version": newer,
                   "platforms": {p: {"library": "none"} for p in ("windows", "linux", "macos")}}, f)
    said = refusal(lambda: rl.load_plugin(folder))
    check(newer in said and "plugin API " + api in said and _cyxwiz_envs.__file__ in said,
          "a newer plugin's refusal names both versions and the module: " + said)

# ---- A plugin that is only environments (cyxwiz-engine/tests/environment_plugin_cpp.cpp)
lights = tempfile.mkdtemp()  # this process holds the library in it until it ends
library = os.path.basename(sys.argv[3])
shutil.copy(sys.argv[3], lights)
with open(os.path.join(lights, "lights.txt"), "w", encoding="utf-8") as f:
    f.write("3")
with open(os.path.join(lights, "plugin.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "test.lights", "name": "Lights", "version": "1.0.0", "api_version": api, "permissions": ["Training"],
               "platforms": {p: {"library": library} for p in ("windows", "linux", "macos")}}, f)
said = refusal(lambda: rl.load_plugin(lights))
check(not said, "a plugin of only environments loads: " + said)
offered = {e["id"]: e for e in rl.environments() if e["plugin_id"] == "test.lights"}
check(sorted(offered) == ["Dimmer-v0", "Lights-v0", "Signals-v0"], "its environments are offered: %s" % sorted(offered))
signals = offered["Signals-v0"]
check([(g["name"], g["size"], g["policy_sees"]) for g in signals["observation"]] == [("Light", 1, True), ("Answer", 1, False)]
      and signals["observation_size"] == 2 and signals["policy_observation_size"] == 1,
      "groups of numbers, the last for a value network only: %s" % signals["observation"])
check([(a["name"], a["choices"], a["choice_names"]) for a in signals["actions"]]
      == [("Side", 2, ["left", "right"]), ("Colour", 3, [])] and not signals["discrete_actions"]
      and signals["action_low"] == [0, 0] and signals["action_high"] == [1, 2], "two choices: %s" % signals["actions"])
try:
    import numpy as np
    from gymnasium import spaces
except ImportError:
    np = None
    print("no gymnasium here: the spaces and the steps are not checked")
if np:
    env = rl.Env("Signals-v0")
    check(env.action_space == spaces.MultiDiscrete([2, 3]) and env.observation_space.shape == (1,),
          "a space for two choices, and for what a policy sees: %s %s" % (env.action_space, env.observation_space))
    obs, info = env.reset(seed=4)
    total, ended, right = 0.0, False, obs.shape == (1,)
    while not ended:
        right = right and obs.shape == (1,) and info["value_only"][0] == (obs[0] > 0)
        obs, reward, terminated, ended, info = env.step([int(info["value_only"][0]), 2])
        total += reward
    check(right and total == 3 and obs.shape == (1,) and info["value_only"][0] == (obs[0] > 0),
          "the answer is beside the observation, to the last step: %s" % total)
    obs, info = env.reset()
    check(obs.shape == (1,) and info["value_only"][0] == (obs[0] > 0), "and at the next episode's start")
    many = rl.VectorEnv("Signals-v0", 4)
    obs, info = many.reset(seed=4)
    for _ in range(3):
        right = right and obs.shape == (4, 1) and (info["value_only"][:, 0] == (obs[:, 0] > 0)).all() and info["_value_only"].all()
        obs, reward, terminated, truncated, info = many.step(np.stack([info["value_only"][:, 0], np.zeros(4)], axis=1))
        right = right and (reward == 1).all()
    check(right and truncated.all() and info["final_obs"].shape == (4, 1) and info["_final_value_only"].all()
          and (info["final_value_only"][:, 0] == (info["final_obs"][:, 0] > 0)).all(),
          "copies together too, and in the observation they ended on")
    said = refusal(lambda: rl.Env("Dimmer-v0"))
    check("Dimmer takes numbers and choices in one action" in said, "a number beside a choice is refused: " + said)

# ---- A module that cannot be imported, each in a process of its own (an extension module loads once)
CHILD = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("rl", sys.argv[1])
rl = importlib.util.module_from_spec(spec); spec.loader.exec_module(rl)
sys.path[:] = [p for p in sys.path if "site-packages" not in p] + sys.argv[2:]
try:
    rl.environments()
except ImportError as error:
    print(error)
"""
source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pycyxwiz_rl.py")
this_python = "Python %d.%d" % sys.version_info[:2]


def child(folder):
    return subprocess.run([sys.executable, "-I", "-c", CHILD, source, folder], capture_output=True, text=True).stdout


with tempfile.TemporaryDirectory() as folder:
    said = child(folder)
    check("needs the _cyxwiz_envs module" in said, "a missing module: " + said)
    other = os.path.join(folder, "_cyxwiz_envs.cp39-other.pyd")
    open(other, "wb").close()
    said = child(folder)
    check(other in said and this_python in said, "a module for another Python: " + said)
with tempfile.TemporaryDirectory() as folder:
    broken = os.path.join(folder, "_cyxwiz_envs" + sysconfig.get_config_var("EXT_SUFFIX"))
    with open(broken, "wb") as f:
        f.write(b"not a library")
    said = child(folder)
    check(broken in said and "did not load" in said, "a module that does not load: " + said)

sys.exit(check.finish("pycyxwiz.rl's plugin host loads and says what does not fit"))
