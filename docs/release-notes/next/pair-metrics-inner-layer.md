kind: changed
area: training
page: user-guide/training/measure-and-export-embeddings.md

**Pair Metrics, Retrieval Metrics and Embedding Output can read a layer inside the model.** Link them from the Dense before the class outputs of a classifier, not only from a metric-learning model's output. All of them must read the same layer.

- Pair Metrics compares by **Cosine** or by **Distance**. A new node compares every pair of the part by cosine; a saved graph keeps what it had (within each batch, by distance).
- Such a node beside a layer no longer makes the graph count as a metric-learning model: accuracy, the decision boundary and the exported code stay those of a classifier.
- **Changed:** with every pair of the part, the equal error rate, not the validation loss, picks the best epoch.
