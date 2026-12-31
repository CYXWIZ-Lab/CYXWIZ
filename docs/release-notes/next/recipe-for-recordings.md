kind: added
area: engine
page: user-guide/data-studio/sound-recipe.md

**Data Studio: a recipe for recordings, with sound.**

- **Prepare** shows the steps between an audio graph's Data Input and its model as it does for images: each step with its wave or Mel picture on a recording of your set, a **Play** button, its settings, and what it did to the set. Drag steps to move them, add and remove them; the canvas follows. **Hear the difference** plays the recording as it is and as the model hears it.
- A **Row Filter** between the Data Input and the Data Split now chooses recordings and images, by a condition on their index: level, length, silence, exact copies, speaker, class, width and so on. What it leaves out is in no part of the split, and Compile says how many of how many.
- **Leave it out** in **Explore > Samples** takes one or several recordings or images out of training by their file names, and **Use it again** takes them back.
- **Fix in Prepare** beside a finding of **Explore > Profile** opens the recipe with the steps that help. Nothing is added until you choose one.
- Row Filter conditions can name a list: *is one of* and *is none of*, or `IN` and `NOT IN`.

The example is `examples/cyxgraph/audio/test_15_sound_recipe.cyxgraph`.
