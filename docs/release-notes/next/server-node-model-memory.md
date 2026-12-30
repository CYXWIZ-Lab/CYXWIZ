kind: changed
area: server-and-cloud
page: server-and-cloud/server-node/serve-models.md

**Models on a server node use the threads you lend.** ONNX and GGUF models compute with the threads that you lend, at most as many as the processor has cores, in place of always four. The address that the node shows to programs is the one it listens at, and the numbers in its answers have only the digits they need. An ONNX model that takes a fixed number of rows counts with the memory of those, and shows their number.
