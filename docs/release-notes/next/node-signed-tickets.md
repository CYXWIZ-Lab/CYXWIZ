kind: security
area: server-and-cloud
page: security/server-node-hardening.md

**A server node needs no shared secret any more.** The central server signs each reservation's token with a private key that never leaves it, and nodes check it with the public half, which they get when they register. Before, every node held the secret that signs the tokens. `--p2p-secret-file` and `network.p2p_secret_file` are gone: take them out of your settings and scripts and delete the secret's file. The node and the central server must both be updated: a node at an older server says that the server is too old, and is not offered there.
