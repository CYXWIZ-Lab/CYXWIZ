kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**The server node's terminal interface works from the start.** `cyxwiz-server-gui --tui` never connected to the node by itself, ignored `--daemon`, and froze when you pressed `q`. It now connects when it starts, finds a node that starts later, and quits. Its settings view shows the central server the node really uses. A slow or stopped node no longer freezes the screen or leaves it saying "Connected", and its messages stay until the next key.
