kind: added
area: training
page: usage/rl_training.md

A reinforcement learning run that is resumed goes on in the same episodes when its environment saves its copies, and then trains on as if it had never stopped. The built-in CartPole-v1 and the Simulation (MuJoCo) plugin's environments save them, with any robustness settings. **Resume a run** shows such a run as **Exact**, and the dashboard's header says *in the same episodes*. A run that ended on a failure, and copies its environment does not take back, start new episodes, and the header's hover text says why.
