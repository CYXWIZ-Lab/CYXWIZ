kind: changed
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**A machine's score goes down only for what the machine does.** The server node now tells the central server why a job ended. A job counts against the machine's reputation score when its owner stopped it, or when a device or the node failed. It no longer counts when the person who sent it stopped it, when their reservation ran out, or when the job could not train: an error in its graph, data that did not come, or more memory than it said. Jobs that fail on the machine count once for each reservation, however many the person sends. This needs a central server that knows the reason; an older one counts every job that did not finish.
