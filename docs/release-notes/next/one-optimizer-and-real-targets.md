kind: fixed
area: training
page: user-guide/training/losses-and-optimizers.md

Compile refuses a second optimizer that a loss reaches, naming the one the run steps: before, the graph compiled and the second optimizer was left out without a word. On recordings with their texts it also refuses a loss whose **Targets** come from another node of the model, such as a second encoder's output: before, such a graph compiled, though a run has no such target to give the loss.
