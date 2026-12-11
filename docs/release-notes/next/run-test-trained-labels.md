kind: changed
area: training
page: user-guide/evaluation/test-a-trained-model.md

Run Test now tests a model trained in this session with its run's classes and class weights. On a Cross Entropy graph with `class_weight = balanced`, Run Test's loss now uses the weights the run worked out from its Train rows, so it equals the test loss the Training Dashboard showed; before, Run Test's loss was unweighted. A supplied Test table and a sparse feature set now show their class names in the results (text classes, renumbered numbers, a sparse set's label names) instead of class numbers. Run Test now refuses a graph whose loss, loss settings, output width, batch mix, Normalize settings or Data Input column roles changed since the model trained, and training data whose Train rows now give other classes, with a message that names the change. A model loaded from a checkpoint gets its classes and class weights worked out again from the training data's Train rows, and the log says so.
