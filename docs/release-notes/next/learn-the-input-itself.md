kind: added
area: training
page: user-guide/training/learn-the-input-itself.md

**A model can learn to give its own input back.** Wire one pin of the Data Loader to the model and to the loss's **Targets**: the Data of a table or a folder of pictures, or a Numbers or Picture pin with a name. No label is needed.

- The answer is what the model sees, after the steps behind the pin and after Normalize.
- MSE, L1, Smooth L1 and Huber Loss compare the rows; so do BCE and BCE with Logits when every value is between 0 and 1. Compile gives the size the last layer needs.
- Compile warns when the model can simply copy its input: no layer is narrower than a row, or a skip goes around the one that is.
- Run Test gives each row its own **Row error**. **Largest errors first** brings the odd rows to the top of Predictions, and the table `test_predictions` has the error as `row_error`.
- **Results > Test > Errors** shows how the errors are spread, the rows above a limit you type, and each row beside what the model gave back: the picture with where it differs, or its columns with the furthest off first. Save the rows above the limit as a table, or a row's pictures as a PNG file.
- A column with two pins, one with a noise step into the model and one clean to **Targets**, teaches a model to clean rows. Two Picture pins now crop and flip a row alike even when one has more steps than the other.
- **Save as Python** writes the same training loop.
- The pattern **Basic Autoencoder** is ready. A node's name, such as "Autoencoder" or "VAE", no longer stops a graph.
- A new example, `examples/cyxgraph/odd_readings/`, finds the odd readings of a pump without a label.
