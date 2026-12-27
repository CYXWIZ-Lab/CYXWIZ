kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/sign-in.md

A server node whose sign-in ran out goes back online when you sign in again. Until now it kept refusing: the GUI signed you out again and the node had to be restarted. The daemon also no longer sends the expired sign-in to the central server every 10 seconds, and says once in its log that it needs a new one.
