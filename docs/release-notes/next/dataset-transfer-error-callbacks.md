kind: fixed
area: remote
page: distributed-training/data-shipping.md

Remote dataset transfers could hang if the error handler checked or removed
a job while reporting a rejected request or a failed export. The Engine now
releases the job list lock before calling the handler.
