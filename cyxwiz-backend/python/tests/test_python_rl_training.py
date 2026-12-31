# SPDX-License-Identifier: Apache-2.0
"""pycyxwiz.rl trains a graph with the Engine's own learners.

A CartPole graph trains from Python to the very numbers the Engine's run gives
(tool_rl_run_reference); its policy saves, loads and acts the same; a run kept
on disk is listed and goes on; a run is paused, resumed and stopped; and what
cannot train says why. Trains on the CPU
with an empty user folder of its own. What the policy does needs numpy: without
it those checks are left out, and that is said. Run with the Python pycyxwiz
was built for:

    python test_python_rl_training.py <folder holding pycyxwiz> <folder holding _cyxwiz_envs> <tool_rl_run_reference> <examples/cyxgraph/rl>

Exit code 0 when every check passes.
"""
import json
import os
import subprocess
import sys
import tempfile

user = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["LOCALAPPDATA"] = os.path.join(user.name, "AppData", "Local")  # this machine's own choices are neither read nor changed
os.environ["HOME"] = user.name
os.environ.pop("XDG_STATE_HOME", None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
check = Checks()
sys.path.append(os.path.abspath(sys.argv[2]))
reference_tool, examples = sys.argv[3], sys.argv[4]
rl = cyx.rl

try:
    import numpy as np
except ImportError:
    np = None


def refusal(call):
    try:
        call()
    except (RuntimeError, ValueError) as error:
        return str(error)
    return ""


# ---- The same graph, in the Engine's run and in Python
with open(os.path.join(examples, "ppo_cartpole.cyxgraph"), encoding="utf-8") as f:
    pattern = json.load(f)
for node in pattern["template"]["nodes"]:
    if node["type"] == "PPO":
        node["params"].update(total_timesteps="4096", stop_at_return="false", learning_rate="0.001")
short = os.path.join(user.name, "short.cyxgraph")
with open(short, "w", encoding="utf-8") as f:
    json.dump(pattern, f)
told = subprocess.run([reference_tool, short, user.name], capture_output=True, text=True)
lines = [json.loads(line) for line in told.stdout.splitlines() if line.startswith("{")]
check(told.returncode == 0 and len(lines) > 2, "the Engine's run trains the graph: " + told.stderr[-400:])

sys.cyxwiz_engine = True  # as the Engine marks its own Python
check("outside the Engine" in refusal(lambda: rl.load_graph(short)), "no training inside the Engine")
del sys.cyxwiz_engine

graph = rl.load_graph(short)
check(graph.valid and graph.learner == "PPO" and graph.environment == "cyxwiz.builtin:CartPole-v1" and
      graph.observation_size == 4, "the graph compiles: %s" % graph.problems)
run = graph.train()
updates = list(run)
check(run.state == "finished" and run.wait() == "finished", "the run finishes: %s %s" % (run.state, run.message))
check(run.device["backend"].endswith("cpu"), "it trained on the device the user chose: %s" % run.device)
same = len(updates) == len(lines) - 1 and all(
    abs((ours[key] or 0) - (theirs[key] or 0)) <= 1e-6 * max(1.0, abs(theirs[key] or 0))
    for ours, theirs in zip(updates, lines) for key in theirs)
check(same, "every update has the Engine's numbers: %s, %s" % (updates[-1:], lines[-2:]))

# ---- The next run starts as soon as one has ended
for turn in range(5):
    following = graph.train()
    ended = following.wait() if turn % 2 else [update["steps"] for update in following][-1]
check(ended == updates[-1]["steps"], "runs follow one another at once: %s" % ended)

# ---- The changes argument is the same as changing the file
changed = rl.load_graph(os.path.join(examples, "ppo_cartpole.cyxgraph"),
                        {"PPO": {"total_timesteps": 4096, "stop_at_return": False}})
again = list(changed.train())
check([u["policy_loss"] for u in again] == [u["policy_loss"] for u in updates], "changes train as the changed file does")
FLAG = {"PPO": {"total_timesteps": 4096, "stop_at_return": "False", "normalize_observations": "True"}}
worded = list(rl.load_graph(os.path.join(examples, "ppo_cartpole.cyxgraph"), FLAG).train())
FLAG["PPO"].update(stop_at_return=False, normalize_observations=True)
flagged = list(rl.load_graph(os.path.join(examples, "ppo_cartpole.cyxgraph"), FLAG).train())
check([u["policy_loss"] for u in worded] == [u["policy_loss"] for u in flagged], "the words True and False are the values")
check("True or False" in refusal(lambda: rl.load_graph(short, {"PPO": {"normalize_observations": 3}})), "a flag takes no number")
check("None" in refusal(lambda: rl.load_graph(short, {"PPO": {"seed": None}})), "None is no value")
with_setting = os.path.join(user.name, "donn\u00e9es.cyxgraph")
for node in pattern["template"]["nodes"]:
    if node["type"] == "RLEnvironment":
        node["params"]["setting.max_episode_steps"] = "50"
with open(with_setting, "w", encoding="utf-8") as f:
    json.dump(pattern, f)
kept = rl.load_graph(with_setting)
check(kept.valid and kept.settings.get("max_episode_steps") == "50", "a file of any name is read: %s" % kept.settings)
for node in pattern["template"]["nodes"]:
    if node["type"] == "RLEnvironment":
        node["params"].update({"environment": "gone.plugin:Task", "setting.grounds": "rough"})
with open(with_setting, "w", encoding="utf-8") as f:
    json.dump(pattern, f)
moved = rl.load_graph(with_setting, {"Environment": {"environment": graph.environment}})
check(moved.valid and "grounds" not in moved.settings, "another environment drops the old one's settings: %s" % moved.problems)

# ---- The policy
policy = run.policy()
saved = os.path.join(user.name, "cartpole.cyxmodel")
policy.save(saved)
loaded = rl.load_policy(saved)
check(loaded.steps == policy.steps == updates[-1]["steps"] and loaded.mean_return == policy.mean_return and
      loaded.learner == "PPO" and loaded.environment == graph.environment, "a saved policy loads with its record")
check(refusal(lambda: rl.load_policy(short)) != "", "a file that is no policy is refused")


def check_actions():
    rows = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float32)
    actions = policy.act(rows)
    check(actions.shape == (64,) and set(np.unique(actions)) <= {0, 1}, "an action for each row: %s" % actions[:8])
    check(policy.act(rows[0]) == actions[0], "one observation gives one action")
    check((policy.act(rows, best=False, seed=3) == policy.act(rows, best=False, seed=3)).all(), "a seed samples the same")
    check("4 numbers" in refusal(lambda: policy.act(np.zeros(3))), "an observation of another size is refused")
    check((loaded.act(rows) == actions).all(), "a saved policy acts the same")


if np is None:
    print("NOT CHECKED: the policy's actions (this Python has no numpy)")
else:
    check_actions()

# ---- Evaluated on conditions
suggested = rl.suggested_conditions(policy)
check([c["held_out"] for c in suggested] == [False, True, True] and suggested[1]["settings"] == {"max_episode_steps": "1000"},
      "CartPole suggests its own length and longer ones: %s" % suggested)
short_and_own = [{"name": "Short", "settings": {"max_episode_steps": 20}, "held_out": False}, {"name": "Own"}]
record = rl.evaluate({"trained": policy, "saved": saved}, short_and_own, episodes=4, baselines="random_actions")
results = {(r["player"], r["condition"]): r for r in record["results"]}
check(len(results) == 6 and record["complete"] and record["format"] == "cyxwiz.rl_evaluation",
      "every player on every condition: %s" % sorted(results))
check(results["trained", "Own"]["episodes"] == results["saved", "Own"]["episodes"], "a saved policy plays the same episodes")
check(all(e["steps"] <= 20 for e in results["trained", "Short"]["episodes"]) and len(results["trained", "Own"]["episodes"]) == 4,
      "the condition's settings hold")
check(len(record["players"][1]["sha256"]) == 64 and record["players"][1]["file"] == "cartpole.cyxmodel" and
      "file" not in record["players"][0], "a file's bytes are named: %s" % record["players"][1])
check([c["use"] for c in record["conditions"]] == ["seen_in_training", "not_said"], "what training met, as it was said")
check(rl.evaluate(saved, short_and_own, episodes=4)["results"][0]["episodes"] == results["saved", "Short"]["episodes"],
      "a path alone, with the same starts")
one = short_and_own[:1]
check("cannot be held out" in refusal(lambda: rl.evaluate(policy, [dict(one[0], held_out=True)])), "covered by training")
check("no setting" in refusal(lambda: rl.evaluate(policy, [{"name": "x", "settings": {"wind": 1}}])), "an unknown setting")
check("no policy" in refusal(lambda: rl.evaluate([], one, baselines=["random_actions"])), "baselines alone")
check("no baseline" in refusal(lambda: rl.evaluate(policy, one, baselines=["nothing"])), "an unknown baseline")
check("has no name" in refusal(lambda: rl.evaluate(policy, [{}])), "a condition without a name")
check("not setings" in refusal(lambda: rl.evaluate(policy, [{"name": "x", "setings": {}}])), "a misspelt part of a condition")
check("Two conditions" in refusal(lambda: rl.evaluate(policy, one + one)), "a condition's name used twice")
check("Two players" in refusal(lambda: rl.evaluate({"Random actions": policy}, one, baselines="random_actions")), "a player's name used twice")

# ---- Checkpoints: a run kept on disk is listed, and goes on for more steps with the graph it holds
runs_in = os.path.join(user.name, "runs \u00e9t\u00e9")
part = rl.load_graph(short, {"PPO": {"total_timesteps": 2048}}).train(checkpoints=runs_in)
first_half = list(part)
check(part.state == "finished" and part.folder is not None and part.saved["steps"] == 2048 and part.saved["error"] == "" and
      os.path.isdir(part.saved["checkpoint"]) and part.resumed is None and part.compared is None,
      "a run with a checkpoints folder keeps its end there: %s" % ascii(part.saved))
listed = rl.runs(runs_in)
check(len(listed) == 1 and listed[0]["folder"] == part.folder and listed[0]["checkpoint"] == part.saved["checkpoint"] and
      listed[0]["steps"] == 2048 and listed[0]["total_steps"] == 2048 and listed[0]["ended"] == "finished" and
      not listed[0]["training"] and listed[0]["learner"] == "PPO" and listed[0]["environment"] == graph.environment and
      listed[0]["copies"] >= 1 and listed[0]["kept"] in (None, "best", "last") and os.path.isfile(listed[0]["policy"]),
      "the folder lists the run: %s" % ascii(listed))
kept = rl.load_policy(listed[0]["policy"])
check(kept.environment == graph.environment and kept.steps <= 2048, "and the policy it kept loads from its file")
check(run.folder is None and run.saved is None and "no checkpoints" in refusal(run.save_now),
      "a run without a checkpoints folder writes none")
check("trained all its steps" in refusal(lambda: rl.resume(part.folder)), "a run at its end goes on only for more steps")
said = refusal(lambda: rl.resume(part.folder, {"PPO": {"total_timesteps": 4096, "learning_rate": 0.002}}))
check("not the one this run was trained with" in said and "PPO learning_rate" in said,
      "another learning rate is refused by name: " + said)
check("no checkpoint" in refusal(lambda: rl.resume(user.name)), "a folder that holds no run is refused")
check(rl.runs(os.path.join(user.name, "none")) == [], "a folder that is not there lists nothing")
whole = rl.resume(part.folder, {"PPO": {"total_timesteps": 4096}})
second_half = list(whole)
check(whole.state == "finished" and whole.resumed["steps"] == 2048 and whole.folder == part.folder and
      whole.policy().steps == 4096 and rl.runs(runs_in)[0]["steps"] == 4096,
      "it goes on from its folder to the new end: %s %s" % (ascii(whole.resumed), second_half[-1:]))
# Cart Pole saves its copies, so the run went on in the middle of their episodes
check(listed[0]["same_copies"] and whole.resumed["same_copies"] and whole.resumed["copies_note"] == "",
      "and in the same episodes: %s" % ascii(whole.resumed))
# What it gives is the run as it is now: the updates its checkpoint held, then the new ones
check([u["steps"] for u in second_half[:len(first_half)]] == [u["steps"] for u in first_half] and
      [u["update"] for u in second_half] == list(range(1, len(second_half) + 1)) and second_half[-1]["steps"] == 4096 and
      len(second_half) > len(first_half), "a run that goes on gives its earlier updates first: %s" % [u["steps"] for u in second_half])
longer = rl.load_graph(short, {"PPO": {"total_timesteps": 6144}}).train(resume=part.folder)
check(longer.wait() == "finished" and longer.resumed["steps"] == 4096 and longer.policy().steps == 6144 and
      len(rl.runs(runs_in)) == 1, "a loaded graph goes on with the run too: %s" % ascii(longer.resumed))
check("takes a folder" in refusal(lambda: graph.train(checkpoints=3)), "a checkpoints folder is a path")
check("best" in refusal(lambda: longer.keep("first")), "keep takes best or last")
longer.keep("last")
check("trains no more" in refusal(longer.save_now), "no checkpoint is asked of a run that ended: " + refusal(longer.save_now))
# The newest checkpoint's graph file is damaged: the run goes on from the checkpoint before it
with open(os.path.join(rl.runs(runs_in)[0]["checkpoint"], "graph.cyxgraph"), "w") as damaged:
    damaged.write("{")
earlier = rl.resume(part.folder, {"PPO": {"total_timesteps": 8192}})
check(earlier.wait() == "finished" and earlier.resumed["steps"] == 4096 and earlier.policy().steps == 8192 and
      "could not be used" in earlier.resumed["note"] and len(rl.runs(runs_in)) == 1,
      "a run goes on from the checkpoint before a damaged one: %s" % ascii(earlier.resumed))

# ---- Pause, resume and stop; one run at a time
long = rl.load_graph(short, {"PPO": {"total_timesteps": 50_000_000}}).train(checkpoints=runs_in)
first = next(long)
check(first["update"] == 1 and first["steps"] > 0, "a run is read while it trains")
long.save_now()
for _ in range(400):  # written at the next update, on a thread of its own
    if long.saved["checkpoint"] or long.saved["error"]:
        break
    next(long)
now = [r for r in rl.runs(runs_in) if r["folder"] == long.folder]
check(long.saved["checkpoint"] and long.saved["steps"] > 0 and len(now) == 1 and now[0]["training"] and now[0]["ended"] is None,
      "save_now writes at the next update, and the run is listed as training: %s %s" % (ascii(long.saved), ascii(now)))
check("training now" in refusal(lambda: rl.resume(long.folder)), "a run that trains is not gone on with")
check("training" in refusal(long.policy), "no policy while it trains")
check("active" in refusal(graph.train), "a second run at the same time is refused: " + refusal(graph.train))
long.pause()
check(long.state == "paused" and "paused" in refusal(long.wait), "a paused run is not waited for")
long.resume()
long.stop()
check(long.wait() == "stopped" and long.policy().steps > 0, "a stopped run keeps its policy")
stopped = [r for r in rl.runs(runs_in) if r["folder"] == long.folder]
check(len(stopped) == 1 and stopped[0]["ended"] == "stopped" and not stopped[0]["training"] and
      stopped[0]["steps"] == long.policy().steps, "and its folder holds where it stopped: %s" % ascii(stopped))

# ---- What cannot train, or be changed, says why
check("no node named 'SAC'" in refusal(lambda: rl.load_graph(short, {"SAC": {}})), "an unknown node")
said = refusal(lambda: rl.load_graph(short, {"PPO": {"learning_rat": 1}}))
check("no parameter 'learning_rat'" in said and "learning_rate" in said, "an unknown parameter: " + said)
said = refusal(lambda: rl.load_graph(short, {"Environment": {"setting.grounds": "rough"}}))
check("no setting 'setting.grounds'" in said, "an unknown environment setting: " + said)
missing = rl.load_graph(short, {"Environment": {"environment": "gone.plugin:Task"}})
check(not missing.valid and any(p["level"] == "error" and "gone.plugin" in p["message"] for p in missing.problems) and
      "gone.plugin" in refusal(missing.train), "an environment that is not loaded: %s" % missing.problems)
check("cannot be opened" in refusal(lambda: rl.load_graph(os.path.join(user.name, "none.cyxgraph"))), "a missing file")
said = refusal(lambda: rl.load_graph(os.path.join(user.name, "absent\u00e9.cyxgraph")))
check("absent\u00e9" in said and "cannot be opened" in said, "a missing file of any name: " + ascii(said))

# A run still training when the interpreter ends is stopped, not left hanging
left = rl.load_graph(short, {"PPO": {"total_timesteps": 50_000_000}}).train()
check(left.state == "running", "a run is left training at exit")

sys.exit(check.finish("pycyxwiz.rl trains as the Engine does"))
