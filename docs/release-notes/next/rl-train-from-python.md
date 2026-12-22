kind: added
area: training
page: usage/rl_training.md

A Python script can train a reinforcement learning graph with the Engine's own learners. `pycyxwiz.rl.load_graph(file)` compiles the graph and lists its problems, `train()` runs it with pause, resume and stop, and each update's numbers can be read as they come. The policy it trains acts, saves and loads as a `.cyxmodel` that Policy Playback opens. The same graph and seed on the same device give the same numbers as **Train**.
