kind: fixed
area: training
page: user-guide/training/losses-and-optimizers.md

Code export now writes the model the Engine trains. A Softmax right before Cross Entropy (or a Sigmoid right before BCE with Logits) is left out of the PyTorch, TensorFlow, Keras and pycyxwiz exports, as the Engine leaves it out of training; before, the exported script applied it and trained a double softmax, another model from the same graph. The TensorFlow and Keras exports write the cross-entropy with `from_logits=True` (it took the Softmax's probabilities before). The Keras export writes no layer for an Output node, which is a marker as in the other exports; before, it wrote `Dense(10, activation='softmax')` for it, an extra layer the Engine does not train. Compiling an image graph whose first layer is a Dense is refused unless a Flatten comes before it on the training path; before, a Flatten anywhere in the graph, even unconnected to the model, let it through.
