kind: added
area: server-and-cloud
page: server-and-cloud/server-node/sign-in.md

**You sign in on a server node once.** The node puts its machine on your account's **Devices** page by itself, also without the window, and gets a key that renews its sign-in: a machine that was off for weeks goes back online without you. The page shows what each machine lends now, whether others can reserve it, its version and when it was last seen. **Remove Machine** there signs the node out within a minute, and a copy of its sign-in is worth nothing any more (if somebody else has the machine, change your password too), and **Sign Out** on the node takes the machine off the page. Changing your password signs your nodes out too, and a node that was signed out says why. A sign-in service that does not answer no longer signs a node out: it goes on, and tries again by itself. After this update a machine can stand on the page twice, once from the earlier version: remove the entry that stays offline.
