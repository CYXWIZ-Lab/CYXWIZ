kind: added
area: training
page: usage/rl_environments.md

`pycyxwiz.rl` makes a `MultiDiscrete` space for an environment that takes several choices, and gives the numbers only a value network may see in `info["value_only"]`, apart from what the policy observes. `environment_info` lists the groups of the observation and each action with its name, unit and range.
