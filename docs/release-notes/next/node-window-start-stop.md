kind: added
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**The server node's window starts and stops the node.** **Start** is at the foot of the navigation on every page while no node runs, and **Settings > Stop the node** ends it. The window says what it costs when the node leaves somebody who has the machine reserved: the job ends, and the machine's reputation score at the server goes down, which people see when they choose a machine. The same words come before a restart, another server, a sign-out, the end of lending and **Stop this job**; `cyxwiz-node stop`, `stop-job`, `sign-out` and `lend DEVICE off` want `--now` for it. A window that stays open uses less of the processor: it draws when something changed.
