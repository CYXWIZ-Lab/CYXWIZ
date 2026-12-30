kind: added
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**A job on a server node keeps a checkpoint inside a long epoch.** It follows the Data Loader's **Checkpoint every (minutes)**, as a run in the Engine does, so a power cut on the node costs minutes and not the epoch.
