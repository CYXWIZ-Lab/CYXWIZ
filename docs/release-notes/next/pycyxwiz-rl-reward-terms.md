kind: added
area: python
page: usage/rl_environments.md

**`pycyxwiz.rl` says where a reward comes from.** A step's `info` has `reward_terms`, each named part of the reward, and `ended_by`, the name of the ending that ended the episode. `environment_info` lists an environment's reward terms, its endings and the quantities it can measure, and `rl.environments()` the first two.
