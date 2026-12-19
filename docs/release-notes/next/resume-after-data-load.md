kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**Train > Resume a run...** resumes a run from its unchanged graph file after the Engine restarts. Before, it refused with "the checkpoint belongs to a different graph" when the run's Data Inputs had loaded their data, because loading wrote settings into the graph (the loaded data's name, defaults, and the boundary contract). Those no longer count, and checkpoints saved before resume from the unchanged file too. **Apply** on a JSON file also keeps its **JSON Lines** setting instead of turning it off.
