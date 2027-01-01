kind: security
area: server-and-cloud
page: server-and-cloud/security.md

**A server node checks for itself what a job takes.** It counts the device memory that a job's graph needs before training it, and refuses a job that needs more than you have free to lend. It takes no data that would leave less than a tenth of its disk free (10 GB on a large one), and while the disk is that full the node says so and nobody can reserve it. It reads cloud datasets only from the CyxCloud of its own server; for one that runs elsewhere there is a new setting, `network.cloud_gateway`.
