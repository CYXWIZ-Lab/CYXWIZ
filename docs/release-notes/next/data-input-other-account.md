kind: fixed
area: remote
page: distributed-training/cloud-datasets.md

**A Data Input forgets the last account when somebody else signs in.** Its dialog can stay open while one person signs out and another signs in. It went on showing the first account's dataset and file names, and one of them could still be applied. It now empties its CyxCloud lists with the sign-out and asks again for the new account. The dataset that the graph already names stays, because it belongs to the graph.
