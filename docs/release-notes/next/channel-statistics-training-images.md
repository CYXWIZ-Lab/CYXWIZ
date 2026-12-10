kind: changed
area: training
page: user-guide/data-studio/profile.md

**Channel statistics measure the training images only.** Data Studio's **Explore > Profile > Channel statistics** measure the Train part of the graph's Data Split, split as training splits it, so **Use in Normalize** no longer puts the validation and test images' statistics into the model's inputs. The card says what it left out (*Measured on the 20,000 training images of 25,000: the 2,500 validation and 2,500 test images of this graph's split are left out*) and what all the images give, for comparison; Properties names the training images in the values' source.
