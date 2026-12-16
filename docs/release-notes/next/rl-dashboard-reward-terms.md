kind: added
area: training
page: usage/rl_training.md

The RL Training Dashboard shows where the return comes from. For an environment that names the parts of its reward, a card lists each reward term with its part of an episode's return and its share, over the same last 100 episodes as the mean return, and how those episodes ended (the step limit, or one of the environment's own endings). A **Reward terms** chart tab draws each term over the run, and **Export updates (CSV)...** gains a column per term. Environment plugins name their terms through the plugin API 1.7 fields described in the plugin API reference.
