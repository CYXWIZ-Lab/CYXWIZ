kind: changed
area: training
page: user-guide/training/generation-previews.md

**Generation previews explain themselves.** The Generations view opens with one sentence on how the pass was made (what the model wrote, how many times, with which decoding and seed, what stopped it) and four tiles that say what their numbers mean for this run, against the base model and the pass before. Prompts and samples are shown verbatim in a fixed-width font, with `[end]`, `[stopped at "..."]` and `[cut at N tokens]` marking how each sample ended, and every sample carries a verdict in words: how it stopped, whether it repeats a phrase and how often, whether it passed its check and why, and what that points to. **Same prompt over time** on a card shows the last three passes side by side; **Copy as Markdown** copies the whole pass.
