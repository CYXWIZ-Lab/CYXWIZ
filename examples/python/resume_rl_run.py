"""pycyxwiz.rl: a training run that keeps itself on disk, is stopped and goes on later.

Nothing to download: CartPole is built into the Engine. The run writes
checkpoints into a folder of its own. The script stops it after 20 updates,
lists what the folder holds and goes on with the run to its end, as another
process could after a crash or a power cut.

    python resume_rl_run.py <folder holding pycyxwiz> [<folder for the runs>]

Needs numpy and gymnasium. Verify this computer's devices once in the Engine
(Preferences > Devices) before the first run.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "cyxwiz-backend", "python", "tests"))
from pycyxwiz_test_env import import_pycyxwiz  # noqa: E402

runs_folder = sys.argv.pop(2) if len(sys.argv) > 2 else "rl_runs"
rl = import_pycyxwiz().rl
sys.path.append(os.path.abspath(sys.argv[1]))  # _cyxwiz_envs is beside pycyxwiz

graph = rl.load_graph(os.path.join(HERE, "..", "cyxgraph", "rl", "ppo_cartpole.cyxgraph"),
                      {"PPO": {"seed": 3, "total_timesteps": 60000, "stop_at_return": False}})

# The first part of the run, stopped after 20 updates. A stop writes a checkpoint.
run = graph.train(checkpoints=runs_folder)
for update in run:
    if update["update"] == 20:
        run.stop()
print(run.state, "at", run.saved["steps"], "steps, kept in", run.folder)

# Later: what the folder holds, the run saved last first
for found in rl.runs(runs_folder):
    print(found["learner"], found["environment"], found["steps"], "of", found["total_steps"], "steps:",
          found["ended"] or "cut off")

# Go on with the newest run to its end. The graph is the one its checkpoint holds.
run = rl.resume(rl.runs(runs_folder)[0]["folder"])
print("goes on after update", run.resumed["update"], "with",
      "the same episodes" if run.resumed["same_copies"] else "new episodes")
for update in run:  # the updates the checkpoint held come first, then the new ones
    if update["update"] % 10 == 0:
        print("%7d steps  mean return %s" % (update["steps"], update["mean_return"]))
print(run.state, "- best so far:", run.best)

policy = run.policy()
print("the policy has", policy.steps, "steps and a mean return of", policy.mean_return)
