kind: fixed
area: training
page: main-window/training-dashboard.md

**The Training Dashboard's active model names the measure that chose it.** A time-to-event run picks its best epoch by the validation C-index, but the line under the run gave only the loss: "(validation loss 4.3125)". It now reads "(validation C-index 0.721, loss 4.3125)", and the same goes for every run judged by a measure of its own (the SI-SDR gain of noise removal, the equal error rate). A checkpoint loaded for testing says it too, from its own run: before, it showed "accuracy 0.00%" for a time-to-event checkpoint, or followed the run trained before it.
