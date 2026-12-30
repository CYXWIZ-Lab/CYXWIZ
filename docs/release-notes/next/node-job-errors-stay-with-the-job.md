kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**An error in one job ends that job, not the server node.** Whatever goes wrong while a job gets its data, trains or saves is now that job's error: its sender reads the reason, and the node and its other jobs go on. A node whose data folder has letters that the system's code page lacks (a user name in another script, for example) now trains and saves there as well. A job that an Engine sent and never started leaves the node after a minute by itself; before, it kept its place until another job came.
