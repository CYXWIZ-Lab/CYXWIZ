# More reliable tokenizer checkpoint files

Saving now checks tokenizer file writes through flush and close before the
Engine publishes the checkpoint. Loading reads directly into the final file
buffers and avoids building a second vocabulary when exact byte labels are
present. Older checkpoints with text labels still load.
