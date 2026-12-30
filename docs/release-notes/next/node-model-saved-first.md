kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**A finished model is safe before the job's checkpoints go.** The server node now writes the trained model to its disk first, tells the Engine, and removes the checkpoints after that. A connection that is lost while the model is being saved no longer costs the training. When it cannot write the model, for example because its disk is full, the Engine says so in plain words, and the job sent again goes on from its last checkpoint. Before, the checkpoints were gone by then and the training was lost. Saving also takes less memory: the model goes to the file one tensor at a time.
