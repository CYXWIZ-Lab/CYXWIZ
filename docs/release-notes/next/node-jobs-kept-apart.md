kind: security
area: server-and-cloud
page: server-and-cloud/security.md

**A server node keeps jobs, their models and the files of its computer apart.** Only the Engine that holds the reservation can follow a job and download its model. A job trains only on data the Engine sends or CyxCloud delivers: one that names a file of the node's computer is refused, and the Engine says so before it sends the graph. A node now deletes a model five minutes after its reservation and the checkpoints of an unfinished job after seven days. What jobs bring lies in `cyxwiz-node` under `CYXWIZ_NODE_DATA_DIR`, which the node cleans when it starts. Without that variable the folder is now in the user's cache folder on Linux and macOS, not in the temp folder, so a checkpoint is still there after the computer restarts. Earlier nodes left models in the system's temp folder, under `cyxwiz_models` and `cyxwiz_datasets`: delete those two folders on a machine that ran one.
