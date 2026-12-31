kind: added
area: server-and-cloud
page: server-and-cloud/server-node/run-a-server-node.md

**The server node steps aside while you use the graphics card yourself.** When your own programs keep the card busy that you lend for 3 minutes, the node says "Busy with your own work" and nobody can reserve the machine. After 5 quiet minutes it is offered again by itself. A job that already runs is never stopped, and the node says when it is slower. Videos, the desktop and short peaks do not count, and the names of your programs stay on your computer. In the Engine's list of nodes the machine shows as busy with its owner's own work meanwhile, when the central server is up to date. Switch it off with **Settings > Jobs**, or `cyxwiz-node set offer-while-in-use yes`. Windows only for now: macOS and Linux do not tell the node which programs use the card.
