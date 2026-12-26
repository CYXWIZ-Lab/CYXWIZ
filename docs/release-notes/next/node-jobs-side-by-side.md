kind: fix
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**Jobs on a server node no longer get in each other's way.** With two jobs at once, the first one never heard that it had finished. When an Engine lost the connection and sent its job again, the node could crash, or tell the central server that the reservation was over while the new run trained; now the earlier run stops with a checkpoint and the new one goes on from it. A job whose data the node had to fetch again was refused its own checkpoint, because the new copy had another file time; it now continues. The next job of a reservation is checked like the first, so a node whose owner turned jobs off, or lends less memory than the job needs, refuses it and the Engine shows why. A node whose address changes keeps its place in the node list, and a card that is no longer lent disappears from it.
