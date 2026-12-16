kind: changed
area: training
page: user-guide/evaluation/test-a-trained-model.md

Every place that opens a checkpoint now reads it the same way: **Load Checkpoint for Testing**, Start from a checkpoint (warm start), the LM Generation panel's runs, the Data Loader's **Try now** and the generation previews of the best weights. They open both kinds a run keeps (best and resume checkpoints) and checkpoints from an older Engine (read only). A loaded checkpoint brings the run's classes and class weights: Run Test uses them instead of working them out again from the training data, and refuses a graph whose targets, Normalize or excluded columns changed since. The LM Generation panel lists each run's best and newest resume checkpoint. A checkpoint from an older Engine whose BatchNorm layers did not save their running statistics is now refused with that reason; before, the statistics were filled with the layer's defaults, which are not the trained model's.
