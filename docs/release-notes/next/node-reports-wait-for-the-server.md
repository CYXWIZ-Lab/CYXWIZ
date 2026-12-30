kind: changed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**The next job no longer waits for the central server.** The server node now reports the end of a job and of a reservation beside its work. When the central server is away, the node keeps these reports and sends them once it answers again, until a day after the reservation's end; before, they were lost. A report is sent at most once, so that no job counts twice for the machine's score.
