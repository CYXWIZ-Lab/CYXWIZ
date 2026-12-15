kind: added
area: training
page: sdk/guides/observation-terms.md

**Let a policy see what your own Python works out.** A class marked `@nodes.observation_term` becomes a kind on the Observations node: its numbers follow the environment's own observation in every step of training and playback, from the first one of each episode. Make one with **Nodes > Make a Python node...** (the kind **Observation term**) or from a script.
