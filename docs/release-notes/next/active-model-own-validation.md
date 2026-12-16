kind: fixed
area: training
page: main-window/training-dashboard.md

**The Training Dashboard's active model shows its own validation figures.** After a run that kept an earlier epoch as its best (early stopping, or a later epoch that did worse), "Active model: the best validation checkpoint, epoch 22" now gives that checkpoint's validation loss and accuracy. Before, it gave the last epoch's beside the best epoch's number (for example epoch 22 with epoch 32's validation loss 1.0258 instead of its own 0.9582). The model itself was the right one; only the figures beside it were wrong.
