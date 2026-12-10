kind: fixed
area: training
page: user-guide/training/where-the-model-looks.md

**t-SNE in the Debugger's layer Embedding and the Model window's Projector uses the automatic learning rate.** Both ran t-SNE with a fixed learning rate of 200, which overshoots on a few hundred items: the layout could change a lot between devices and runs, and one class could come out as a cloud thousands of units wide around the others. They now use scikit-learn's automatic learning rate (the rows / 48, at least 50), as the t-SNE node, Explore > Projection and the word map already did; clouds come out tight and repeat across devices.
