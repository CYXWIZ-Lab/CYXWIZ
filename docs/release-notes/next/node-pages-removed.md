kind: removed
area: server-and-cloud
page: server-and-cloud/server-node/settings.md

**The server node's window and terminal no longer show pages that did nothing.** Models, Fine-tuning, Deploy, API Keys and Analytics are gone, with the earnings line in the terminal and the Preferences tab under Account: they were never connected, and some reported success for a thing they had not done (API Keys showed an invented key). The setting `deployment.models_directory` went with them; the node says so when a file still has it. Deploying a model from an Engine on the same machine works as before. **Hardware** and **Allocation** now list the machine's graphics cards also while the node is not running.
