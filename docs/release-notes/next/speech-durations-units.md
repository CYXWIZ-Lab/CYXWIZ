kind: added
area: training
page: user-guide/training/speech-data.md

**Data Input: durations counted in other frames, seconds or milliseconds.**

- A paired speech durations column no longer has to hold this graph's own Mel frames. **Counted in** says what its numbers are: this Mel's frames, frames made at another hop or sample rate, seconds or milliseconds. The Engine converts them; the file is not changed.
- After Apply, **Checked** counts the rows whose durations add up to their recording, the rows moved by 1 or 2 frames, and the characters left with 0 frames. Durations that do not add up now show here, not only when training starts.
- When one common hop and sample rate makes every row add up, the dialog names it with a button that uses it.
