kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**Long and busy reservations on a server node keep correct time.** A reservation whose Engine left now ends at its time also when the computer slept meanwhile. The time shown for a job counts from that job on, no longer from the first job of its reservation. Data that arrives faster than the node's disk can write it waits with its sender and no longer fills the node's memory. A training with very short epochs reports at most ten of them a second, and always the last one.
