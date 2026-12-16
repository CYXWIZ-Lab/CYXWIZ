kind: added
area: training
page: user-guide/training/losses-and-optimizers.md

A graph can train on several losses: link every loss's **Loss** output to the optimizer, which takes any number of links. It trains on the sum of each loss times its **Weight**, with one backward pass and one optimizer step a batch, and each loss keeps its own reduction. The training, validation and test loss is that total; early stopping and the best checkpoint follow it, and accuracy, MAE and RMSE are the first loss's. Run Test shows the total and each loss with its weight. A loss that becomes NaN or infinite stops the run and is named. A resume checkpoint keeps every loss and its sums, so a run resumed inside an epoch ends as the run that was never stopped, and a resume names a changed loss or weight (also in Train > Resume a run). Local Debug, Smoke Run, Explain and the code export run one loss and refuse such a graph, naming its losses.
