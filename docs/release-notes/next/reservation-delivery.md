kind: fixed
area: remote

The Engine now applies reservation replies and heartbeat updates on the main
thread, even when the connection dialog is hidden. Replies from a previous
server can no longer start a heartbeat or update the reservation card after
you switch servers.
