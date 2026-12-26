kind: added
area: engine
page: user-guide/training/remove-noise.md

**The PyTorch code export writes a noise removal graph.** Apply Mask, the SI-SDR Loss and the Multi-Resolution STFT Loss are written as small modules on `torch.stft` and `torch.istft`, each clip over its own samples. The model's `forward` takes the features and the noisy `sound`, and the example loop compares the result with the `clean` clips. TensorFlow, Keras and PyCyxWiz refuse these nodes by name.
