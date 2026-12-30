kind: added
area: training
page: user-guide/training/recall-of-matching-pairs.md

**A model of two encoders is judged by what it finds.** A graph with a **Matching Pairs Loss** now has recall@1, @5 and @10 over the whole Validation or Test part, from each side to the other, and their mean, the **mean recall**.

- The best checkpoint and early stopping follow the highest validation mean recall, no longer the lowest validation loss.
- Each value comes with the number of rows it is over and what luck gives there. The Console, the Training Dashboard, Results > Test, the Studio Debugger and the exported results show it.
- The Training Dashboard and Results > Test have the six recalls in a table with the chance level, and the scale and bias that the model learned.
