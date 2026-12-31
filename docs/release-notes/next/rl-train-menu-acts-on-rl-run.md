kind: fixed
area: training
page: usage/rl_training.md

**The Train menu acts on a reinforcement learning run.** While a PPO, SAC, TD3 or DQN run trained, Train > Pause Training, Stop Training and Stop and keep a checkpoint were unavailable and said that no training was running, and Start Training looked available. They now pause, resume and stop the run, as the buttons of the RL Training Dashboard and of the graph toolbar do, and Start Training gives the run's reason. Stop's hover text says that the run saves a checkpoint where it stops and that Train > Resume a run... goes on with it.
