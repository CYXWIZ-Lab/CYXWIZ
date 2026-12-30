kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**Jobs on a server node no longer get in each other's way.** With two jobs at once, the first one never heard that it had finished. When an Engine lost the connection and sent its job again, the node could crash, tell the central server that the reservation was over while the new run trained, or refuse the job because its own earlier run still held the place; now the earlier run stops with a checkpoint and the new one goes on from it, for each job of a reservation. A job whose data the node had to fetch again was refused its own checkpoint, because the new copy had another file time; it now continues.

Every job goes through one check, whether an Engine or the central server sends it: the number of jobs, the lent device and its memory, counted from the moment a job is taken. The next job of a reservation is checked like the first, and after a refused or failed job the Engine can send another without connecting again. A node that is stopped now ends at once, with a checkpoint for its jobs, instead of waiting for the reservation's end. A node whose address changes keeps its place in the node list, and a card that is no longer lent disappears from it (both need a central server of this version).
