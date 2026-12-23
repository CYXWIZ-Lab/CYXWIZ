kind: added
area: training
page: usage/rl_training.md

The RL Training Dashboard has an **Evaluate** tab. It plays one or two trained policies, and simple baselines, on conditions you choose, each on the same starts. It shows the return and how episodes ended, keeps conditions seen in training apart from held-out ones, refuses to call a condition held out when training covered it, plays any start again and exports the whole record as JSON or CSV.
