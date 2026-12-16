kind: fixed
area: server-and-cloud

The Engine could close unexpectedly when restarting a dataset stream,
retrying a pending or failed reservation connection, or disconnecting
after a training stream ended. The Engine now waits for the previous
worker to finish before replacing it or closing the client.

Stopping a dataset stream no longer reports successful completion.
Changing servers also stops pending reservation requests and heartbeat
updates on the old connection. Disconnecting does not release a reservation
that the server has already granted.
