kind: added
area: training
page: usage/rl_training.md

A reinforcement learning run started from Python can keep itself on disk and go on later. `graph.train(checkpoints="runs")` writes checkpoints as the learner node's Checkpoints settings say, `rl.runs("runs")` lists the runs a folder holds, and `rl.resume(folder)` goes on with one, for more steps when asked. The run also reports its best policy so far (`run.best`), compares it with the last one when it ends (`run.compared`) and gives the one it kept from `policy()`. The run's folder remembers which one that was, so a later session finds the kept policy's file in `rl.runs`.
