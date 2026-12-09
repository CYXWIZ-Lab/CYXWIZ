kind: changed
area: training
page: usage/rl_training.md

A PPO run whose gradient becomes NaN or infinite now ends with *The gradient became NaN/inf at update N* in the log and on the RL Training Dashboard, as a supervised run ends on a NaN loss. Before, it went on training with NaN weights to the end. The networks, their optimizer state and the observation and reward statistics stay as they were after the last good update, and that policy is kept for playback and Save.
