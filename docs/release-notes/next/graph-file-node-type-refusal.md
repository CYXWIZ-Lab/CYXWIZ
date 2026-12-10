kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/index.md

**A graph file with a node type written as a name is refused with the node's name.** When a graph sent to a Server Node (or opened by another headless runner) gave a node's type as a name, such as `"Dense"`, instead of the number the Engine saves, the job failed with an internal JSON message ("type must be number, but is string"). It is now refused with "Serialized node 'Dense' is missing an integer node type". Save the graph from the Engine to get a file the runners read.
