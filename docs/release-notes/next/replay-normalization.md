kind: changed
area: training
page: usage/rl_training.md

DQN, SAC and TD3 reuse the current observation statistics on the device
when several replay batches are sampled after one environment step.
The statistics refresh before the next group of updates.
