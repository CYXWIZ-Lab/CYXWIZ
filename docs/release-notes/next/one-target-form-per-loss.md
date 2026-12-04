kind: changed
area: training
page: usage/node_dialogs.md

Every kind of data now gives the loss the same targets. Cross Entropy, NLL and Focal train on class numbers for a table in memory or on disk, a sparse set, images and audio, whether or not the graph has a One-Hot node (the One-Hot node only states the class count; with mixup or cutmix Cross Entropy still trains on the mixed class shares). NLL and Focal graphs, which stopped at the first batch because they were given one-hot rows or decimal class numbers, now train. **Results change** for a Cross Entropy graph with class weights (manual or balanced) and a One-Hot node, which every image and audio classifier has: the weighted loss is now divided by the sum of the weights of the batch's classes, as PyTorch's `CrossEntropyLoss(weight=w)` does with class numbers, instead of by the number of rows. Unweighted runs give the same loss as before.

A regression loss (MSE, L1, Smooth L1, Huber) on images or audio now trains on the numbers of the labels CSV (ages 7, 21 and 35 are the targets 7, 21 and 35). Before, it trained on the class numbers 0, 1 and 2 without a word. Class folders named by numbers (`7`, `21`, `35`) are read the same way, as those numbers. Folders named by words, or a CSV of names, with a regression loss do not start: the message names the loss and the data.

**Stratified** on the Data Split with a regression target now keeps the share of each quantile bin of the target in every part (up to 10 bins of equal rows), and a table in memory and the same table on disk give the same parts. Before, a table in memory was grouped by the target's whole-number part and a table on disk was not stratified.

A supplied Validation or Test input that the Training branch's steps do not transform now gets the Train target's fitted scaling on its targets, with a warning in the run log naming the input; before, its targets were read unscaled while its metrics were scaled back. The Smoke Run now reads the Train part of its prepared table, as training does: regression targets keep their decimals, the columns the Data Input keeps out of the features are no inputs, and balanced class weights come from the Train rows.
