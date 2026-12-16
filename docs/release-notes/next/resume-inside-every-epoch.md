kind: fixed
area: training
page: reference/user-files.md

A run stopped with a checkpoint inside an epoch now continues from the batch it stopped on for every kind of data: tables in memory or on disk, text, series, images, audio and sparse features, as token windows already did. Before, only token windows kept a checkpoint inside an epoch; any other run lost the epoch's batches so far (a server node whose reservation ran out mid-epoch kept only the last epoch's end). The resumed epoch's running loss, accuracy, MAE and RMSE go on from the exact sums at the stop, and the run trains as if it had never stopped, bit for bit on the CPU. A stop after an epoch's last batch, while the epoch is being validated, now keeps the trained epoch; the resumed run validates it. Before, that epoch was lost, and a validation cut short by a stop could be counted as the epoch's.
