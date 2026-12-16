kind: added
area: training
page: sdk/guides/ending-terms.md

**End an episode with your own Python.** A class marked `@nodes.ending_term` becomes a kind on the Ends node: it says in every step which copies' episodes are over, and the dashboard counts them by its name. Make one with **Nodes > Make a Python node...** (the kind **Ending term**) or from a script. Plugin authors: an environment whose plugin implements `RestartCopies` takes them.
