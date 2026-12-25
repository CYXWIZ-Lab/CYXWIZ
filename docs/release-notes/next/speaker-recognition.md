kind: added
area: training
page: user-guide/training/tell-people-apart-by-voice.md

**Tell people apart by voice.** A graph can now train, test and export a model that turns a recording into a voice embedding, and is judged on people it never heard.

- **Attentive Pool**: each channel's mean and spread over time, weighted by the moments the model finds count. Padded steps get no weight.
- **Cosine Dense**: how well the direction of the embedding fits each class. **One for each Train class** counts the classes from the data when the graph compiles.
- **Angular Margin Loss**: the right class has to win by an angle, which grows over the first epochs. Checked against PyTorch, with the layers, over 20 training steps.
- **Data Split > Parts are made of > Whole classes**: a class is in one part only, for audio, images and tables. Compile says how many classes and rows each part got.
- **Pair Metrics > Pairs > Every pair of the part**: the equal error rate, its threshold and the detection cost, with no threshold to type. The rate picks the best epoch and stops the run early; Run Test shows it with a picture of the pairs' scores.
- The PyTorch code export writes the new layers, the loss and Squeeze-Excitation.
