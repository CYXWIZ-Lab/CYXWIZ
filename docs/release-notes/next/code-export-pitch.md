kind: added
area: engine
page: user-guide/training/speech-data.md

**The PyTorch code export writes a graph that reads the recordings' pitch.** The model's `forward` takes `pitch` and `voiced` beside the audio's features, a Duration Average is written as a small module with the Engine's arithmetic and no gradient, and the example loop trains the pitch head on the averages it returns. The script does not measure the pitch: it reads the values the Engine's Pitch node gives, and a comment in the code says what they are. TensorFlow, Keras and PyCyxWiz refuse a Pitch and a Duration Average by name.
