kind: fixed
area: graph-editor
page: concepts/model-formats.md

The PyTorch code export writes a **Reshape** of a picture, or of a picture's **Flatten**, in the Engine's order: height, width, channel. Torch holds the channels first, so a script whose layers read such rows step by step (an LSTM over the lines of a picture, for example) read other numbers in each step than the Engine. A shape written with brackets, such as `[64, 3]`, which the Engine reads too, no longer stops the script with an error.
