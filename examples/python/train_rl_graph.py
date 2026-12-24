"""pycyxwiz.rl: train a graph with the Engine's own learner, save its policy and play it.

Nothing to download: CartPole is built into the Engine. The graph is the one
you open in Studio (examples/cyxgraph/rl/ppo_cartpole.cyxgraph); training
stops when the mean return of the last 100 episodes reaches 475.

    python train_rl_graph.py <folder holding pycyxwiz> [<policy file to write>]

Needs numpy and gymnasium. Verify this computer's devices once in the Engine
(Preferences > Devices) before the first run.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "cyxwiz-backend", "python", "tests"))
from pycyxwiz_test_env import import_pycyxwiz  # noqa: E402

policy_file = sys.argv.pop(2) if len(sys.argv) > 2 else "cartpole.cyxmodel"
rl = import_pycyxwiz().rl
sys.path.append(os.path.abspath(sys.argv[1]))  # _cyxwiz_envs is beside pycyxwiz

graph = rl.load_graph(os.path.join(HERE, "..", "cyxgraph", "rl", "ppo_cartpole.cyxgraph"), {"PPO": {"seed": 3}})
for problem in graph.problems:
    print(problem["level"], problem["node"], problem["message"])

run = graph.train()
for update in run:
    if update["update"] % 20 == 0:
        print("%7d steps  mean return %s" % (update["steps"], update["mean_return"]))
print(run.state, "on", run.device["name"])

policy = run.policy()
policy.save(policy_file)
print("saved", policy_file)

# The saved policy plays one episode in the environment it was trained in
policy = rl.load_policy(policy_file)
env = rl.Env(policy.environment, policy.settings)
observation, info = env.reset(seed=0)
total, ended = 0.0, False
while not ended:
    observation, reward, terminated, truncated, info = env.step(policy.act(observation))
    total += reward
    ended = terminated or truncated
print("one episode: return", total)
