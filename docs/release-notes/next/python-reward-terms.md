kind: added
area: training
page: sdk/guides/reward-terms.md

**Reward a policy with your own Python.** A class marked `@nodes.reward_term` becomes a kind on the Rewards node, beside the plugin's own: it measures the environment's named quantities, the action and the observation, and the Engine runs it for all copies in every step of training and playback. Make one with **Nodes > Make a Python node...** or from a script; the code runs only after you approve it, and a mistake in it names the term and the line.
