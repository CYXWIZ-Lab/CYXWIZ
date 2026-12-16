kind: added
area: training
page: reference/nodes/training/preference-loss-dpo.md

A new **Preference Loss (DPO)** node in the Training category is the loss for preference tuning of a language model. It reads the token-window pairs the Tokenizer makes from a Rejected column and scores the chosen answer against the rejected one, each relative to a frozen reference model: the loss is -log sigmoid(beta x margin), where the margin is how much more the model favours the chosen answer over the rejected one than the reference model does, summed over each answer's tokens. **beta** sets how far the model may move from the reference; **Reference checkpoint** names the reference model, and when it is empty the run's starting checkpoint is the reference. A graph with the node compiles and exports its graph plan; a training run with it stops at start with the message that this build has no preference step yet, rather than training plain cross-entropy on the chosen answers.
