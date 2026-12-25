kind: added
area: engine
page: user-guide/training/speech-data.md

**Speak runs a model that learnt the recordings' pitch.** There is no recording to measure when a model speaks, so a Duration Average gives each character the pitch its own pitch head predicts, from the checkpoint alone. A model whose Duration Average has no **Predicted**, or whose checkpoint did not keep the scale of the pitch it was trained on, is refused by name with what to add; so is one whose pitch head gives values that are not numbers. **Pitch (semitones)** under **Speed** moves such a voice up or down, from -12 to 12; it is 0 each time a model is loaded, and is not shown for other models. Models without a Pitch node speak as before.
