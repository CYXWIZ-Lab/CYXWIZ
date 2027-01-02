kind: fixed
area: training
page: reference/nodes/preprocessing/normalize.md

**Normalize finds the right mean and std of large picture sets on the CPU.** With **Statistics: From the training rows**, and under **Use in Normalize** in Data Studio, the pixels were added one after another as decimal numbers, which stops counting after some 16 million: 2,000 pictures of 224 x 224 gave a mean far too small. Values are now counted in whole numbers, and the measurement holds at most 64 MB of pictures at a time. A model that was trained with such values keeps them.
