kind: added
area: training
page: usage/rl_training.md

A reinforcement learning run keeps itself on disk and can go on later. The PPO, SAC, TD3 and DQN nodes have Checkpoints settings: a checkpoint every 5 minutes, at Stop and at the end, with the newest 2 kept. The RL Training Dashboard says when the run was last saved and its best policy so far, and Save now writes one at the next update. When a run ends by itself and its best policy is not its last one, both play the same starts and the better one is kept; the dashboard shows both results and lets you choose the other. A run that was cut off by a crash is offered again when its graph is opened, and Train > Resume a run... lists an RL graph's runs and continues the one you pick, for more steps when Total steps is raised.
