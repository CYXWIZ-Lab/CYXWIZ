kind: changed
area: training
page: usage/rl_training.md

A SAC, TD3 or DQN run whose numbers become NaN or infinite now ends there with the reason. Before, it went on to its end with NaN weights, and its checkpoints and its best policy could hold them. When the environment gave the number (an observation, a reward or the observation a copy ended on), the message says which copy got it and when, as in *Lane: copy 0's reward is infinite after 104 steps*; that step is not counted, and the policy as it was before it is kept to play, to save and in the run's last checkpoint. When the networks' own weights became NaN or infinite, the message is *The networks became NaN/inf after report N*; the weights are read once per report and the actions before each step, the environment never steps with an action that is not a number, and nothing after report N is kept.
