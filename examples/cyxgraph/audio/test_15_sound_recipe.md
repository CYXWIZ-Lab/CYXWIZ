# A recipe for recordings: filter, leave out, even out, trim

`test_15_sound_recipe.cyxgraph` prepares spoken digits with four steps before the
features. **Data Studio > Prepare > Recipe** shows each one on a recording of the
set, with its wave or its Mel picture and a **Play** button.

```
Data Input (Whole clip, 8 kHz)
  -> Row Filter (silence <= 0.6)                    which recordings
  -> Row Filter (path NOT IN ('1/1_theo_2.wav'))    one left out by its name
  -> Split 80/10/10 -> Loader (batch 16, 60 epochs)
  -> Even Out the Level (-23 dB, peak limit -1 dB)  once, before training
  -> Voice Activity (Remove: silence at the ends, Hold 30 ms)
  -> Mel Spectrogram (40 bands, n_fft 256, hop 80, dB)        [frames, 40]
  -> Normalize (per bin) -> Global Avg Pool (Mean + std)      80 values a clip
  -> Dense 64 -> ReLU -> Dropout 0.2 -> Dense 10 -> Cross Entropy -> Adam (0.002) -> Output
```

## Data

`examples/datasets/spoken_digits`: the digits 0-9 spoken by four speakers,
400 clips at 8 kHz, one folder per digit (Free Spoken Digit Dataset,
CC BY-SA 4.0).

**Data Studio > Explore > Profile** says what is odd about them: the 100
recordings of the speaker theo are quiet (-44 dB on average, the others lie
between -22 and -25 dB), and 58 recordings have more than 30 % of silence at
their ends.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. Open **Data Studio > Prepare**. The steps are the graph's own nodes: a
   change here is a change on the canvas.
3. **Train**. The Data Input already names the sample. The Console says how
   many recordings each Row Filter left out of the 400.

## What each part does

- The **Row Filters** read the set's index: one row a recording, with its
  length, level and silence. What does not match is in no part of the split.
  The prepared recordings are kept whole, so changing a filter prepares nothing
  again.
- The second one names a file by its path inside the folder. **Leave it out** in
  **Explore > Samples** writes such a condition.
- **Even Out the Level** gives each recording one gain. Theo's are raised by 21 dB
  on average; a few recordings of lucas stay up to 1 dB softer, because a gain
  never lifts a sample above **Peak limit**.
- **Voice Activity** then takes the quiet off the ends. The order of these two is
  yours: drag one over the other in the recipe.

## Try

- Leave the quiet recordings out instead of raising them: set the first filter to
  `level_db >= -35` and look at the counts. All of theo's go, so the model never
  hears that voice.
- In **Explore > Samples**, pick a few recordings with Ctrl+click and choose
  **Leave these N out**. The second Row Filter then names them too.
- Turn **Peak limit** down to -20 and listen to **Even Out the Level** again: now
  the peaks decide, not the level.
