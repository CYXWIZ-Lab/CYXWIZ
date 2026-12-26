kind: added
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**A server node remembers its jobs, and why one did not finish.** The Jobs list showed only the job that trained at that moment; a job that failed left nothing but lines in the log. The node now keeps the last 200 jobs across restarts, with the graph's name, the device, the epochs, the curve of the loss, the times, and the reason a job was refused, stopped or failed, or that the node crashed under it. Cancel works at any point, also while a job fetches its data, keeps a checkpoint, and the Engine hears that the node's owner stopped the job.

The central server gets the real number of epochs and the last loss of each job an Engine sent, which were 0 and empty before. The node's own restart call works: jobs that train keep a checkpoint, and the daemon starts again with the same options. The separate `PauseTraining`, `ResumeTraining` and `CancelTraining` calls of a node are gone: no Engine used them, and they did not check who called. The Engine's Pause, Resume and Stop go over the training stream, as before.
