kind: added
area: server-and-cloud
page: server-and-cloud/server-node/start-with-the-computer.md

**The server node starts with the computer.** `cyxwiz-node service on` writes one entry of the system, with no administrator rights: on Windows and macOS the node starts when you sign in, without a window; on Linux with systemd it starts before anybody signs in, and again after a crash. `cyxwiz-node service` says how it is and what is wrong, `service off` takes the entry away, and `cyxwiz-node status` has a line for it.
