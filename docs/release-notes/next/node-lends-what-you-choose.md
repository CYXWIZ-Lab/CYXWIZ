kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/settings.md

**A server node trains only on what you lend.** Until now the **Allocation** page was sent and forgotten: jobs trained on the machine's preferred device even when you lent only the processor, and the memory you gave made no difference. Now a job takes a verified path on a device you lend, a job that needs more memory than you lend is refused before it starts, and a device that has not passed the device check cannot be lent. **Apply** can be pressed again: the central server then shows the new devices, and a node that somebody has reserved stays reserved (with a central server of this version). The node also reports the training speed of the path its jobs really take, not of the fastest path on the machine, and a job that finds no free place is refused at once instead of waiting unseen.
