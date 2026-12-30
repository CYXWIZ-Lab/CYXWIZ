kind: added
area: server-and-cloud
page: server-and-cloud/server-node/sign-in.md

**Sign in a server node without typing your password on it.** `cyxwiz-node sign-in` shows a short code. Enter it on the website, on your phone for example, look at the machine that asks, and click **Allow**: the node is signed in within seconds. The node's program never sees your password, and a code counts for ten minutes and for one machine. `sign-in --password` asks for the email and password as before, and so does `sign-in` where the service has no codes.
