kind: changed
area: training
page: reference/user-files.md

Resume checkpoints have a new layout that holds everything a run needs to continue exactly: besides the weights and the optimizer, the learning rate schedule (`scheduler.json`), the run's plan and position (`runtime.json`), and how the run read its data (`preparation.json`: the classes and their numbering, the class weights, the target transform, Normalize and the Data Split), with the tokenizer of a text run. Every file is listed with its SHA-256 in `manifest.json`, which now says what is true: the checkpoint's kind, the Engine and ArrayFire versions, the Data Split's fingerprint, and whether early stopping is on. A scheduled run's checkpoint is now declared complete for an exact resume. Resuming from a checkpoint written by an older Engine is refused with the reason (it did not record everything a run needs to continue exactly); a server node that finds one starts the job fresh and keeps the folder as `older-<name>`.
