kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/start-with-the-computer.md

**The server node ends cleanly when its console closes, you sign out or the computer shuts down.** It used to be cut off there: the job lost what it had trained since its last checkpoint, and the central server listed the machine until it noticed. Now the job is saved first, then the servers hear that the machine goes. Windows gives a program about 5 seconds for all of it. A node whose settings file cannot be read no longer starts with other settings: it says what is wrong, and an early failure is in the log file too.
