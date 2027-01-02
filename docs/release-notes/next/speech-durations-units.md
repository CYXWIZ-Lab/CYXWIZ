kind: added
area: training
page: user-guide/training/speech-data.md

**Data Input: durations counted in other frames, seconds or milliseconds.**

- A Number list column of durations no longer has to hold this graph's own Mel frames. **Counted in** says what its numbers are: only numbers, this Mel's frames, frames made at another hop or sample rate, seconds or milliseconds. The Engine converts them; the file is not changed.
- After Apply, the column says how many rows add up to their recording. Durations that do not add up now show here, not only when training starts.
- When one common hop and sample rate makes every row add up, a button uses it.
