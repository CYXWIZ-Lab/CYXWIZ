kind: added
area: training
page: usage/rl_training.md

**The RL Training Dashboard says what the task is.** Its new **Task rules** tab shows, before and during training, how an episode starts, what the policy sees and does (with units and bounds), what is rewarded, what ends an episode, and what the graph's learner (PPO, SAC, TD3 or DQN) makes of it. The words come from the environment's plugin, and what a plugin does not describe is said to be not described. **Task rules** in the Environment node's Properties opens it. Everything the dashboard showed before is on its **Train** tab, which is selected when a run starts. The built-in CartPole-v1 describes its rules, and its step limit now follows its **Episode steps** setting wherever it is shown.
