kind: changed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**Each job on a server node trains in a program of its own.** The node starts `cyxwiz-node-job` for a training job and ends it with the job. When a training breaks off, only its job ends: the node and its other jobs go on, the Engine shows "Crashed" with the reason, and the job goes on from its last checkpoint when it is sent again. What a training says is now in a log of its own, in the folder `logs` beside the jobs' checkpoints; the node's log names the file. The new program belongs in the folder of `cyxwiz-server-daemon`: take it along when you copy a node. It loads the compute libraries for each job, so the first batch comes about two seconds later than before; the training itself is as fast as it was. On Linux and macOS it has the same rights as the node, so the advice on [running a node safely](../../server-and-cloud/security.md) has not changed.
