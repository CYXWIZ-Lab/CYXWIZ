kind: fixed
area: training
page: concepts/model-formats.md

**An exported model's training history names the epoch the run chose.** The `history.json` in a `.cyxmodel` gave the epoch of the lowest training loss as the best one, for every run. It now gives the epoch the run judged best and what judged it: the validation loss, the run's own measure (a time-to-event run's C-index, the SI-SDR gain, the equal error rate), or the training loss when the run had no validation. That measure's value for every epoch is in the history too. Epochs count from 1, as on the Training Dashboard; they counted from 0. The same holds for a checkpoint you load and then export. A model saved after training on another computer says that its best epoch is not known.
