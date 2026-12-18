kind: added
area: remote
page: distributed-training/training-in-rounds.md

Experimental: several server nodes can train one model together in rounds, joined to a group by hand (`--group-coordinator`, `--group-ticket-file`). Each node fetches its own data parts from CyxCloud or reads them from a path.
