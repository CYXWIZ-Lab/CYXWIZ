kind: added
area: extending
page: sdk/cpp-api/cyxwiz/sequential.md

The backend has the layers and the loss of a speaker model, on the device and checked against PyTorch: `AttentivePoolModule` (attentive statistics pooling: each channel's mean and std over a row's own steps, weighted by a small attention layer of its own), `CosineDenseModule` (scale times the cosine between a row and each class's weight, no bias), `SequenceSqueezeExcitationModule` (squeeze-excitation over time that reads a padded batch's lengths; the image module does not change) and `AngularMarginLoss` in `cyxwiz/losses/classification.h` (additive angular margin softmax; `SetMargin` lets the margin grow during training, margin 0 is cross entropy). Additive: the plugin API version does not change.
