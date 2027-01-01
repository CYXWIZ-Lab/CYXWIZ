---
title: Load recordings with their text
description: Load a table of recordings and the text spoken in each, with a speaker and durations, check every row, train and test a graph on its pins, and export its code.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-27
related:
  - audio.md
  - ../../main-window/data-input-dialog.md
  - ../data-studio/split-images-and-audio.md
redirect_from: []
---

Use this when you have recordings and the text spoken in each one: a
speech-recognition or text-to-speech dataset such as LJSpeech. The Data
Input reads it as **Paired speech** and checks every row, and a graph on
its Data Loader's pins trains and is tested like any other. To train on recordings
with a class, see [Train on audio](audio.md).

## Before you start

The text is in a table file (CSV, TSV or a pipe-separated file) saved as
UTF-8. Each row names one recording and its text. The recordings are
files of the types [Train on audio](audio.md#before-you-start) lists, in
the table's folder or below it.

| Column | Found by these names when you pick none | Needed |
| --- | --- | --- |
| Audio | `filename`, `file_name`, `file`, `path`, `audio_path`, `audio_file`, `audio`, `wav`, `id`, `name`, `call_id`, `clip_id`, `utterance_id`; else the first column | Yes |
| Text | `text`, `transcript`, `transcription`, `normalized_text`, `sentence` | Yes |
| Speaker | `speaker`, `speaker_id`, `voice` | No |
| Durations | `durations` | Only with **From a column** |
| Group | only when you pick it | No |

Names are matched in any case. A recording's cell is its path relative to
the table's folder, with or without its extension. A bare name is found
anywhere below the folder when exactly one file has it.

`examples/datasets/spoken_digits/utterances.csv` is a paired speech file:
400 spoken digits with the columns `file`, `label`, `text` and `speaker`.

## Try the whole path on an example

`examples/cyxgraph/speech/tiny_tts.cyxgraph` is a small text to speech model,
from the table to the sound. Its data is made up and comes with the Engine:
360 recordings in which each character is one tone, hiss or silence, by three
speakers. It is not speech, but you can check by ear what the model says.

1. Open the graph with **File > Open**, or from the Asset Browser.
2. Double-click **Tiny speech**, the Data Input, to see the
   settings [Load the file](#load-the-file) explains: **Paired speech**, a
   **Speaker** column and **Durations** set to **From a column**.
3. Select **Train** (F5). It runs 40 epochs of 18 batches. The Training
   Dashboard shows both losses: the Mel's and the durations'.
4. Select **Run Test**. The Mel loss on the 36 held-out recordings is about
   0.32, against 0.8 or more after the first epoch.
5. Open **Tools > Speak**, type `fen so mil`, pick a **Speaker**, select
   **Generate**, then **Play**. The model never saw this text.

`tiny_tts_pitch.cyxgraph` beside it is the same model with the
[recordings' pitch](#give-the-model-the-recordings-pitch). It shows how to wire
the nodes and does not sound better: in this data each letter has one tone, so
the pitch tells the model nothing the text does not.

The examples' `README.md` lists each character's sound and what to expect. To
build such a graph on your own recordings, start at
[Make the Mel frames from the text](#make-the-mel-frames-from-the-text), or from
the graph of [Train a voice from real recordings](train-a-voice.md).

## Load the file

1. Add a **Data Input** node and double-click it.
2. On **Source**, set **File or folder** to the table file.
3. Under **2. Use the rows as**, choose **Paired speech**.
4. Under **Reading the file**, check **Delimiter** (**From the file** takes
   the most common of comma, semicolon, tab and pipe on the first line),
   **First row is the header**, and whether a cell in double quotes may
   hold the delimiter.
5. Under **Columns**, check **Audio**, **Text**, **Speaker** and **Group**.
   Each picker lists the file's own columns. Without a header they are
   *column 1*, *column 2*, ..., each with its cell from the first row. A
   column found by its name reads *(by its name)*. A saved column that the
   file no longer has is marked in red.
6. Under **Durations**, choose **Align in the Engine** or **From a
   column**. See [Durations](#durations).
7. Under **Text into tokens**, set **Lower case**. The tokenizer is
   **Characters**: each character of the text is one token.
8. Set **Sample rate**. Every recording is read whole at this rate, as
   mono.
9. Select **Apply**. The rows are read and each recording is opened in the
   background; **Stop** ends it and keeps the set loaded before. The
   dialog then reads *Checked: N of M rows usable*, and under it the usable
   rows' utterances, speakers, seconds of audio and sample rate.
   Everything the dialog shows about the loaded rows is as they were read.
   When you change a setting they were read with (the file, a column, the
   durations, the delimiter, header or quotes, **Lower case** or the sample
   rate), a line says *Settings changed since these rows were read: Apply
   reads them again.*

## What Apply checks

A row that fails a check is left out. **Audit** names the first five with
their line numbers, and the Console's Debug messages name every one. The
**Checked** table counts each reason; hover over a count to
see the first row it left out (*The first: ...*).

| Check | A row is left out when |
| --- | --- |
| **Missing or unreadable audio** | The file is not in the table's folder, does not decode, or cannot be resampled to the sample rate |
| **Empty text** | Its text cell is empty |
| **Rows that cannot be read** | It is not UTF-8 text, has more or fewer fields than the header, or names no audio file |
| **No speaker** | A speaker column is read and its cell is empty |
| **No group** | A group column is picked and its cell is empty |
| **Durations that cannot be read** | From a column: its durations are not one per character, or not numbers of 0 or more (whole numbers when they are counted in frames) |
| **Listed again** | An earlier line names the same file with the same cells |

The whole file is refused, with the reason, when it is UTF-16, has no text
column, names one recording twice with another text, speaker, group or
durations, or has a row that fits more than one audio file. A quoted field over several lines is not read: the row then has
too few fields.

## Durations

Durations say how many Mel frames each character of the text lasts.

- **Align in the Engine**: nothing is read from the file. A **Monotonic
  Alignment** node in the graph finds each character's frames while
  training (see [Find the durations while training](#find-the-durations-while-training)).
- **From a column**: the column holds one number per character, separated by
  spaces. A row's numbers must add up to its recording's Mel frames, within
  2: the frames of the feature node on the audio pin, whether the model reads
  it or not (see
  [A model that does not read the audio](#a-model-that-does-not-read-the-audio)).
  A row 1 or 2 frames off is fitted: its last character takes the
  difference.

In Align mode the Data Loader's **durations** pin gives nothing: its label
on the node is greyed, and Compile refuses the pin wired. The dialog says
*Align: a Monotonic Alignment node in the graph finds each character's frames
while training*. **Properties** names the Monotonic Alignment node in the
graph, and marks the Durations row unsupported while the pin is wired, or
while **From a column** is chosen and the graph has a Monotonic Alignment
node.

### Durations counted in something else

Durations made by another tool often count something other than this graph's
Mel frames. Under **From a column**, **Counted in** says what the numbers
are, and the Engine converts them. The file is not changed.

| Counted in | The numbers are |
| --- | --- |
| **This Mel's frames** | Whole frames of the Mel node after this input, read as they are |
| **Other frames** | Whole frames made at another hop or sample rate: type both, for example `256` samples at `22050` Hz |
| **Seconds** | Lengths in seconds, such as `0.081` |
| **Milliseconds** | Lengths in milliseconds, such as `81` |

Write seconds with 3 decimals or more. With 2, a long recording can add up
several frames off.

A character ends at the sum of the numbers up to it, rounded to a Mel frame.
The rounding does not add up over a long row. When a Mel frame is longer than
a character, the character can be left with 0 frames.

After **Apply**, with a Mel Spectrogram after the input, **Checked** shows:

| Row | What it counts |
| --- | --- |
| **Durations add up to the recording** | Rows within 2 frames of their recording |
| **Of those, moved by 1 or 2 frames to fit** | Rows whose last characters took a difference |
| **Characters left with 0 frames** | Characters the file gives a length and the converted row does not |

When a row is further off, training refuses the set. The dialog names the
first line with both numbers. When one common hop and sample rate makes every
row add up, it is named with a button, for example **Use 256 at 22050**.
Select it, then **Apply**. Nothing changes until you do. The table **First
rows, as the model reads them** shows the file's numbers beside the frames
they become.

A checkpoint of a run whose durations were counted in something else does not
resume: its graph is another one.

## Read LJSpeech

LJSpeech's `metadata.csv` has no header line, separates its cells with
`|`, and has quotes inside its texts that are ordinary text. Its first
cell is an id such as `LJ001-0001`, the second the text, the third the
normalized text. Its texts hold commas, so **From the file** can read
commas.

1. Download LJSpeech 1.1 from its site and unpack it; `metadata.csv` and
   the `wavs` folder stay side by side.
2. Set **File or folder** to `metadata.csv` and choose **Paired speech**.
3. A line names the file's shape: *This looks like LJSpeech's
   metadata.csv*. Select **Use these settings**. The delimiter becomes
   **Pipe**, the header and quotes are turned off, **Audio** is *column 1*
   and **Text** is *column 3*. Nothing changes until you select it.
4. Select **Apply**. Each id finds `wavs/<id>.wav` by its bare name.

[Train a voice from real recordings](train-a-voice.md) has a script that
fetches LJSpeech, and a graph to train on it.

## Text, speakers and parts

- **Vocabulary**: the characters the usable texts hold, plus padding,
  unknown, start and end, and the shortest and longest text. Hover to see
  the characters by count. The model's vocabulary is fitted on the Train
  rows when training starts; a character only in Validation or Test is
  read as unknown.
- **Lower case** lowers each character to one character, so the count of
  characters never changes.
- **Speakers**: a chip per speaker of the usable rows, in name order, with
  its rows and seconds. When training starts, the Train rows' speakers get
  ids in this order; a speaker only in Validation or Test has none.
- **Parts**: with a Data Split after the input, the rows and speakers each
  part gets, by the split's ratios and seed, and the speakers and
  characters of Validation and Test that the Train rows do not have. Pick
  the speaker column as **Group** to test on voices never heard in
  training.
- **Mel targets**: the Mel Spectrogram after the input, with **Show on
  canvas**, and the frames each recording gives. Without one, **Add a Mel
  Spectrogram** adds it.

**First rows** shows the file's first rows; after Apply, each recording's
length, or why it is left out. The **Preview** tab shows more of them.

## The Data Loader's pins

A paired speech set leaves by the Data Loader after its Data Input, as
every graph's batches do. Link the Data Input's **Dataset** to a Data
Split and the Split to a Data Loader, or the Data Input straight to a
Data Loader. The Data Loader then starts with a pin for each column of the
file you chose, in place of **Data** and **Labels**:

| Pin | Type of data | Carries |
| --- | --- | --- |
| **text** | Text | The transcript's character ids, one row per recording, 0 after each row's text, with each row's length |
| **speaker** | Category | The speaker's number among the Train rows' speakers |
| **audio** | Sound | The recording's features from the feature node, 0 after each row's frames, with each row's frames |
| **durations** | Number list | Mel frames per character, from the durations column; nothing in Align mode, where a Monotonic Alignment node finds them |

They are pins like any other table's: the **Pins** tab of the Data Loader's
dialog and its **Properties** rename them, order them, remove one or add
another on the same four columns (see
[Data Split and Data Loader](../../main-window/data-split-and-loader-dialogs.md)).
The names above are what the pins are called to begin with; what a pin gives
follows from its type and its column, not from its name. Every Data Loader
writes its pins' names on its card while the zoom leaves them readable.
Hover a pin for what it carries.

While **Align in the Engine** is chosen on the Data Input, the
**durations** label is greyed and its hover says *Align: a Monotonic
Alignment node in the graph finds each character's frames while training;
this pin gives nothing in this mode*. The dialog's
**Output pins** card, under **Speakers**, lists the pins a Data Loader starts
with and their types, and its last line names the Data Loader they are on
(*On the right edge of 'Loader', the Data Loader this set reaches, in this
order.*), or says that none is linked yet.

The Data Loader still sets the batch size, epochs and shuffling. The Data
Input's **Properties** has a **Parts** row that names the Data Loader and its
pins (*text, speaker, audio and durations leave by 'Loader' (#3)*), or says how
to link one.

Only the pins with a wire are read: a pin nothing is wired to costs nothing,
and its column is not looked at. While no pin is wired, linking a paired speech
Data Input to a Data Loader with **Data** and **Labels** gives it these pins.
Once a pin is wired, the pins stay when a link upstream is removed or changed,
and Compile names a pin that does not fit its source; the Data Loader's
**Properties** says the same in the warning colour. **Match to the data again**
in the Data Loader makes the pins fit again.
Switching the Data Input to another kind of data in its dialog remakes the
pins of each Data Loader it reaches and removes their links. Each removed
link is named under the data strip and in the log ("Removed the link
'Loader' text -> 'Embed' Input (link #12): 'Speech' no longer gives
recordings with their texts"), and **Undo** (Ctrl+Z) puts back the setting, the
pins and the links.

## Compile a graph on the pins

Wire each part you use from its pin on the Data Loader: the text and the
audio into the model (the audio through a Mel Spectrogram, Spectrogram or
MFCC), the speaker to the loss's **Targets**. Compile binds each pin to
what it reaches: an input of the model, the target of the loss, or nothing.
The model is built as a graph with several inputs (see
[Several inputs](../graph-editor/branched-graphs.md#several-inputs) for
joining the branches). Local Debug (F6) refuses it before it builds the model:
*Local Debug runs one input; a graph with several runs in training*. Each input
part reaches only its own pin: the text's branch reads the text and the
audio's branch the audio, never one tensor on every pin.

Before the recordings are loaded, the audio's frames are not known. Compile
says on the Data Input that its data is not loaded (*Data is not loaded -
open the node and click Apply*), and a node that joins the audio's branch
to another, such as a Concatenate, reports no shape error until it is.

### A model that does not read the audio

A durations model reads the text only, and still needs the frames its
durations are counted in. Link the audio pin to a Mel Spectrogram (or a
Spectrogram or MFCC) and leave its output unlinked. Compile reads its
settings for the frames, and says so in an Info line on the node: *The model
does not read 'Mel': its settings give each recording's frames, which
durations are counted in. Its output can stay unlinked*. The node's card in
Properties says it gives the frames. The node joins neither the model nor
its code export, and a Normalize after it is not applied. Two such nodes are
refused by name; beside a feature node the model reads, an unread one is
named in a warning as not read. The run still computes the unread node's
features with the set.

Compile refuses, each by name:

| What | What to do |
| --- | --- |
| A **Voice Activity** node, and **Durations** set to **From a column** | Choose **Align**, or remove the node: the column counts the whole recordings |
| The **speaker** pin wired, and the set has no speaker column | Pick the speaker column, or unwire the pin |
| A wired pin whose column the file has not, or holds another type of data | Choose another column for the pin, or another type |
| The **durations** pin wired in Align mode | Wire the Monotonic Alignment node's **Durations** where the pin goes, or choose **From a column** |
| A Monotonic Alignment node, and the durations **From a column** | Choose **Align in the Engine**, or remove the Monotonic Alignment node |
| The audio or durations as the target of a loss other than MSE, L1, Smooth L1 or Huber Loss (an extension loss too) | Use one of those four: they read each row's length and average over its real frames or tokens only; other losses would read the padding too |
| The text as the loss's target | Use another part: the text's token ids are classes, and a class loss that reads each row's length is not in this version. The **Same item** pin of a Matching Pairs Loss takes the text: it only compares the rows |
| A prediction with other values a step than its padded target ("'Mel out' gives 80 values a step, and the audio target has 40 bins") | Give the prediction the target's values a step (one more axis of size 1 is accepted) |
| Reduction none on a padded target | Choose mean or sum: training needs one number |
| **Targets** log(1 + target) on a target other than the durations | Set **Targets** to as they are |
| One pin into the model and into the loss's targets | Use another part as the target: a model that reads its own target learns to copy it. The **Same item** pin of a Matching Pairs Loss may read what the model reads |
| No Data Loader after the Data Input ("'Speech' is paired speech, and no Data Loader reaches it") | Link it to a Data Split and then a Data Loader, or straight to a Data Loader |
| A Data Loader that gives **Data** and **Labels** under paired speech | Choose **Match to the data again** in its Properties, then wire the pins |
| A Data Loader with a wired sound pin under a table that is not read as paired speech | Choose **Paired speech** on the Data Input, or give the pin a column of another type |
| A second Data Loader that gives the same set's pins wired | Read the pins from one Data Loader: the run batches by the first one the Data Input reaches |
| A Validation or Test Dataset wired to the Data Split | Unwire it; the Data Split's ratios give the Validation and Test rows |
| The **speaker** pin wired, and Validation or Test has speakers with no Train rows | Split by another column than the speaker, or unwire the speaker pin |
| An Embedding on the text or the speaker with fewer rows than the text's tokens or the speakers | Set **num_embeddings** to at least the number Compile names |
| No Mel Spectrogram, Spectrogram or MFCC on the audio pin | Link the Data Loader's audio pin to a Mel Spectrogram (or another feature node), whose frames count the durations; when the model does not read the audio, its output can stay unlinked. The raw waveform is not read for paired speech |
| Two feature nodes linked from the audio pin, and the model reads neither | Keep one: Compile cannot tell which one counts the frames |
| An Audio Augmentation on the path | Remove it: its gain, rooms, noise and masks would change the Mel frames a speech model learns to make |
| A layer that needs one number of frames (a Flatten on the Mel frames) | End the frames first with an LSTM, GRU or RNN (return sequences off) or a Global Avg / Max Pool: a batch is as long as its longest recording, and paired speech has no clip mode to choose |
| A layer that reads lengths reached by two padded pins ("'Mixed LSTM' is reached by the text and the audio lengths: a layer masks by one.") | Give each such layer one padded pin's rows: join the text and the audio with a Cross Attention, or after a pool |
| A Pair or Triplet Dataset Builder, or a metric-learning loss | Remove it: metric learning pairs one input's rows by their class, and the set gives its parts on named pins |
| Two Data Inputs into one model | Give several inputs from one Data Input: rows of two files are not joined |

### Each pin's lengths

The text, audio and durations pins carry each row's length; the speaker has
none. A pin's lengths reach the layers its pin feeds, and only those: an LSTM,
GRU or RNN, an attention or Transformer Encoder, or a Global Avg / Max Pool
after the text's Embedding reads each row up to its text length, and one
after the Mel Spectrogram each row up to its audio length. The
speaker added to every token (a size-1 step broadcast) passes none on, and a
Cross Attention stops them, as in any graph. A Global Avg / Max Pool on the
speaker's branch (speaker -> Embedding -> pool) pools no steps: the
Embedding of one id per row gives one vector, not steps. The Data Loader's
**Properties** has a row per pin: its type, what it is wired to and, after
Compile, the layers that read its lengths (*text: Int64 [batch, tokens] +
lengths · wired to Embedding (#12) · its lengths read by Transformer Encoder
(#14)*); an unwired pin says *not wired*. A layer's **Sequence lengths** row
names the pin (*each row up to its text length*).

## Train and test

**Train** reads each part on its pin: the Data Split's Train, Validation
and Test rows, in the Data Loader's batches. When training starts, the
character vocabulary and the speakers' numbers are fitted on the Train rows and
kept with the model under their pins' names, in every checkpoint, as Normalize's
statistics are. A
resumed run reads them from its checkpoint. If the file changed since
Compile and Validation or Test now has a speaker with no Train rows, the
run stops in Compile's words.

**Run Test** reads the Data Split's Test rows with the model's vocabulary
and speakers' numbers, never fitting new ones, and reports the test loss and
accuracy (the loss, MAE and RMSE for a padded target: see
[Train a durations model](#train-a-durations-model)). It keeps no per-row results: *Per-row results are not kept for a
graph that reads several inputs*. Cross-validation and learning curves
refuse the set by name: they fold the rows of a prepared table. A Server
Node does not train paired speech.

### Train a durations model

A durations model predicts how many Mel frames each character lasts, from
the text. Load the set with **Durations** set to **From a column**, then
wire:

1. The **text** pin into an **Embedding**, then a **Transformer Encoder**
   (it reads each row up to its text length), then a **Time Distributed**
   with 1 unit: one value per character.
2. The Time Distributed into an **MSE Loss** (or L1, Smooth L1 or Huber
   Loss), and the **durations** pin into the loss's **Targets**. Set the
   loss's **Targets** to log(1 + target): durations are counts, and the log
   keeps long ones from ruling the loss.
3. The **audio** pin into a **Mel Spectrogram** with the settings the
   durations were made with, its output unlinked (see
   [A model that does not read the audio](#a-model-that-does-not-read-the-audio)).

The loss counts each row's real characters only, and so do the
Training Dashboard's MAE and RMSE: with MSE Loss, an epoch's loss is its
RMSE squared. A resumed run keeps what the epoch counted before the stop,
so its figures are the uninterrupted run's. **Run Test** reports the test
loss, MAE and RMSE over the test rows' real characters. They are in log(1 +
frames) units when **Targets** is log(1 + target).

### Train two heads

One encoder can learn the durations and the speaker at once, each head with
its own loss (see
[Several losses](losses-and-optimizers.md#several-losses)):

1. Wire the durations model above.
2. From the **Transformer Encoder**, add a **Global Avg Pool** (it averages
   each row's real characters only) and a **Dense** with one unit per
   speaker, into a **Cross Entropy** loss; the **speaker** pin into its
   **Targets**.
3. Link both losses' **Loss** outputs to the optimizer's **Loss** input. Set
   the durations loss's **Weight** to 0.1 so the two losses count alike.

The run trains on 0.1 x the durations loss plus the speaker loss: the
durations loss over the real characters, the speaker loss over every row.
The Training Dashboard shows the total and each loss, with what each
averages over ("over real tokens only", "over every row"). The accuracy is
the first loss's (the loss node added first). A resume keeps both losses'
sums and their histories.

### Add convolutions to a voice model

Speech carries a character over several frames, so voice models put a **Conv1D**
block beside each Transformer Encoder, on the characters and on the frames:

```text
Encoder -> Conv1D (kernel 3 or 5, same) -> ReLU -> Conv1D (same) -> Add (with the encoder's output) -> Layer Norm
```

- Keep padding `same` and stride 1: the Length Regulator, the Monotonic
  Alignment and the losses need every character and every frame, and Compile
  refuses a layer that changes them.
- The last Conv1D has as many filters as the encoder's `d_model`, so that the
  **Add** gets two inputs of one shape.
- Each Conv1D reads each text's or recording's own steps, so the padding never
  changes a result. Run Test and [Speak](#hear-the-model-speak) run the same
  layers.
- **Code** exports it to PyTorch: each Conv1D reads the characters' lengths, or
  the frames' lengths the Length Regulator makes. See
  [Export the graph's code](#export-the-graphs-code).

### Make the Mel frames from the text

A **Length Regulator** turns one vector per character into Mel frames, as
FastSpeech does: each character's vector repeated by its duration, then zero
frames up to the batch's longest recording. The durations come from the
Data Loader's **durations** pin (**From a column**), or from a Monotonic
Alignment node in Align mode (see
[Find the durations while training](#find-the-durations-while-training)).

1. Wire the text into an **Embedding** (and a **Transformer Encoder**), then
   into the Length Regulator's **Encodings**.
2. Link the Data Loader's **durations** pin to its **Durations**. Training,
   Evaluate and Run Test read them, so the frames match the recordings.
3. From its **Frames**, add the layers that make the Mel bins (a
   **Transformer Encoder**, then a **Time Distributed** with one unit per
   Mel band) into an **L1 Loss**; the audio pin, through the Mel
   Spectrogram, into its **Targets**.
4. For Speak, add a duration head: a **Time Distributed** with 1 unit from
   the encoder into **Predicted durations**, and into an **MSE Loss** on the
   durations pin with **Targets** log(1 + target), **Weight** 0.1. Keep the
   regulator's **Predicted Form** at log1p, as that loss's targets.

Compile finds the frames from the loss after the regulator: as many as the
batch's longest recording. Each row's own frames are the sum of its
durations, and the layers after it read them (each row's real frames only),
so the padded frames change neither the loss nor the gradients.
[Speak](#hear-the-model-speak) reads **Predicted durations** instead: frames per character =
max(1, round((e^p - 1) x **Duration Scale**)), 0 after the text; a scale
above 1 speaks slower.

Compile refuses, each by name on the regulator:

| What | What to do |
| --- | --- |
| Nothing on **Durations** | Wire the Data Loader's durations pin (durations From a column), or a Monotonic Alignment node's **Durations** |
| No loss after it reads the audio pin, or losses after it read two parts | Lead its output, through the layers after it, into one loss whose **Targets** come from the audio pin |
| **Encodings** not one vector per character | Wire it after a layer that keeps the characters, such as a Transformer Encoder |
| **Durations** or **Encodings** not from the Data Loader's text | Both must come from the text: the text and durations pins, or a Monotonic Alignment whose **Means** come from the text |
| **Predicted durations** of more than one value per character | Use a Time Distributed head with 1 unit |
| **Predicted Form** against the duration loss's **Targets** | Set the same form on both |

An unwired **Predicted durations** is a warning: the model trains, and Speak
cannot run it. **Code** exports it to PyTorch only: see
[Export the graph's code](#export-the-graphs-code).

### Find the durations while training

A set without a durations column, such as LJSpeech, trains with a
**Monotonic Alignment** node: monotonic alignment search, as Glow-TTS and
Grad-TTS do. Every step it scores each recording frame under each
character's Mel mean and keeps the path through the characters in order
with the highest total score. Every character gets at least one frame, and
each row's durations add up to its frames. No gradient flows through it:
the means learn through a prior loss. Load the set with **Durations** set
to **Align in the Engine**, then wire:

1. The **text** pin into an **Embedding** and a **Transformer Encoder**:
   the encodings.
2. The encodings into a **Time Distributed** with as many units as the Mel
   Spectrogram has bands, into the Monotonic Alignment's **Means**: each
   character's Mel mean.
3. The **audio** pin into a **Mel Spectrogram**, and its output into the
   Monotonic Alignment's **Frames**.
4. The prior loss: a **Length Regulator** with the same means on
   **Encodings** and the Monotonic Alignment's **Durations** on
   **Durations**, into an **MSE Loss** whose **Targets** are the Mel
   Spectrogram's output. It is never spoken, so leave its **Predicted
   durations** empty: Properties shows *not needed* once the decoder in
   step 6 has them.
5. The decoder: a second **Length Regulator** with the encodings and the
   same **Durations**, then the layers that make the Mel bins, into an
   **L1 Loss** on the Mel Spectrogram's output.
6. For Speak, a duration head: a **Time Distributed** with 1 unit from the
   encodings into the decoder regulator's **Predicted durations**, and into
   an **MSE Loss** with **Targets** log(1 + target), whose **Targets** pin
   reads the Monotonic Alignment's **Durations**. Leave the Data Loader's
   durations pin unwired.

```mermaid
flowchart LR
    text[text pin] --> enc[Embedding, Transformer Encoder]
    enc --> means[Time Distributed: Mel bands]
    audio[audio pin] --> mel[Mel Spectrogram]
    means --> mas[Monotonic Alignment]
    mel -->|Frames| mas
    means --> prior[Length Regulator: prior]
    mas -->|Durations| prior
    prior --> mse[MSE Loss]
    mel -->|Targets| mse
    enc --> dec[Length Regulator: decoder]
    mas -->|Durations| dec
    dec --> bins[Mel layers] --> l1[L1 Loss]
    mel -->|Targets| l1
    enc --> head[Time Distributed: 1 unit]
    head -->|Predicted durations| dec
    head --> dur[MSE Loss: durations]
    mas -->|Targets| dur
```

The durations loss reads the durations the Monotonic Alignment found that
step, cast to numbers and taken as log(1 + frames) when its **Targets** is
log(1 + target), over each row's real characters. Training, Evaluate and
Run Test all find them the same way. The search runs on the run's device.
At the start the means are random and the path near the diagonal; it
sharpens as the prior loss falls.

Before the first step, a recording with fewer Mel frames than its text has
characters stops the run: *line 12 ('wavs/a.wav') has 40 characters and 31
Mel frames: Align gives every character at least one frame, so a recording
needs at least as many frames as characters. Use a smaller hop length on
the Mel node, or leave the row out.*

Compile refuses, each by name on the Monotonic Alignment:

| What | What to do |
| --- | --- |
| **Frames** not from the audio pin through the Mel Spectrogram | Wire **Frames** from the Data Loader's audio pin, through the Mel node |
| **Means** with another width than the Mel bands | Give the layer before **Means** as many units as the Mel node has bands |
| **Means** not one vector per character | Wire it after a layer that keeps the characters, such as a Time Distributed |
| No prior loss trains the means | Add a Length Regulator from the same means and these **Durations** into an MSE Loss whose **Targets** are the audio |
| A loss on these **Durations** whose prediction is made from them | Predict the durations with a head on the encodings, not from the Monotonic Alignment |

**Durations** that nothing reads is a warning. The Monotonic Alignment's
**Properties** has a row per pin and an **Alignment** row: *Monotonic
Alignment: the most likely path of characters over frames; no gradient flows
through it; trained by the prior loss 'Prior loss'*, or what is missing, in
Compile's words. **Code** exports it to PyTorch only: see
[Export the graph's code](#export-the-graphs-code).

### Give the model the recordings' pitch

The same sentence can be said high or low, rising or falling, and the text
does not say which. A model that is told nothing learns the average of them
all, and its Mel is blurred, most in the low bands. A **Pitch** node measures
the recordings' pitch, and a **Duration Average** node gives the model one
value per character, as FastPitch does. Add them to a graph that trains with
durations (a Monotonic Alignment, or a durations column), or start from
`examples/cyxgraph/speech/tiny_tts_pitch.cyxgraph`, which has them:

1. The **audio** pin into **Pitch**, beside the Mel Spectrogram.
2. Its **Pitch** into the Duration Average's **Values**, its **Voiced** into
   **Weights**, and the durations the decoder's Length Regulator reads into
   **Durations**.
3. The Duration Average into a **Conv1D** (kernel 3, padding `same`) with as
   many filters as the encodings are wide, and that into an **Add** with the
   encodings.
4. The Add into the **decoder's** Length Regulator only. The heads and the
   Monotonic Alignment's **Means** keep reading the encodings before it.
5. For Speak, a pitch head: a **Time Distributed** with 1 unit from the
   encodings before the Add into the Duration Average's **Predicted**, and
   into an **MSE Loss** (weight 0.1) whose **Targets** are the Duration
   Average's output.

```mermaid
flowchart LR
    audio[audio pin] --> pitch[Pitch]
    pitch -->|Pitch to Values| avg[Duration Average]
    pitch -->|Voiced to Weights| avg
    dur[durations] -->|Durations| avg
    enc[encodings] --> add[Add]
    avg --> conv[Conv1D] --> add
    add --> dec[Length Regulator: decoder]
    enc --> head[Time Distributed: 1 unit]
    head -->|Predicted| avg
    head --> mse[MSE Loss: pitch]
    avg -->|Targets| mse
```

| Setting of Pitch | Default | What it does |
| --- | --- | --- |
| **Lowest pitch (Hz)** | 65 | The lowest pitch looked for, at least 1 |
| **Highest pitch (Hz)** | 600 | The highest, at most a quarter of the recordings' sample rate |
| **Voicing threshold** | 0.3 | How regular a voiced frame must be; higher counts more frames as voiced |
| **Normalization** | Per speaker | Each speaker's pitch by their own mean and spread, or **Whole set**: one for all recordings |

The pitch is measured once, on the training device, and kept in the
project's prepared audio set; only a change of the range, the threshold, the
Mel's frames or the recordings measures it again. The model reads the
logarithm of the pitch, less the mean and divided by the spread of the
**voiced** frames of the **Train** recordings, and 0 where a frame has no
pitch. The run's log gives each speaker's usual pitch: check the range first
when one looks wrong. The means are kept with the checkpoint, and a resumed
run uses them.

Compile refuses, each by name:

| What | What to do |
| --- | --- |
| **Pitch** not wired from the audio pin, or no Mel node on that pin | Wire both from the Data Loader's audio pin |
| A second Pitch node | Keep one |
| A layer or a loss that reads the pitch frame by frame | Average it with a Duration Average first: Speak has no recording |
| **Values** or **Weights** from anything but the Pitch node | Wire Pitch to Values and Voiced to Weights: no gradient flows through the average |
| **Predicted** with more than one value per character | Use a Time Distributed with 1 unit |
| **Predicted** that no loss trains | Add the MSE Loss of step 5 |
| A pitch loss with **Targets** log(1 + target) | Set it to as they are: a normalized pitch is often negative |
| A pitch head made from the Add's output | Read the encodings before the Add: it would copy its target |

Warnings: no **Weights** (unvoiced frames count as average pitch), no
**Predicted** (the model trains, and Speak cannot run it), and several
speakers normalized each on their own while the **speaker** pin is not wired.

A graph with these two nodes trains, evaluates and resumes, and
[Speak](#hear-the-model-speak) runs it: there is no recording to measure, so
each character gets the pitch the pitch head predicts for it. **Code** exports
it to PyTorch only, and the script does not measure pitch: see
[Export the graph's code](#export-the-graphs-code).

### Name the Mel to hear

A **Mel to Audio** node names the model's output that is its Mel, and holds
the settings the Speak window starts from (see
[Hear the model speak](#hear-the-model-speak)). Compile checks the node.

Wire its one input, **Mel**, from the layer whose loss reads the audio pin
(the Time Distributed with one unit per Mel band), beside that loss. The
bins, N FFT, hop length and sample rate come from the Mel Spectrogram node.

- With one output trained against the recordings, the node is optional.
- With two, such as one before and one after a post-net, wire it from the
  one to hear.
- After an activation or another layer, wire it from that last layer: the
  values the loss compares are the Mel.

| Setting | Default | What it does |
| --- | --- | --- |
| **Griffin-Lim steps** | 32 | How often the phase is corrected; more is closer and slower |
| **Momentum** | 0.99 | How far each step carries on from the one before, 0 to below 1 |
| **Mel refinement** | 50 | Steps that fit the frequencies to the Mel bands; 0 = off |

The node takes no part in training. Results and speed are the same with and
without it, and adding it or changing its settings neither stops a run from
being resumed nor marks the trained model out of date.

Compile refuses, each by name on the node:

| What | What to do |
| --- | --- |
| Nothing on **Mel** | Wire the layer the message names, or delete the node |
| Another width than the Mel's bins, or an output no loss trains against the recordings | Wire the layer the message names |
| The recording's own Mel, or another pin of the data | Speak has only a text: wire the layer that makes the Mel |
| The prior that only trains a Monotonic Alignment | Wire the decoder's last layer |
| A second Mel to Audio node | Delete one |
| No Mel Spectrogram on the audio pin, or one with **Deltas** | Add one, or set its **Deltas** to none |
| A graph that is not paired speech | Delete the node, or load recordings with their text |

## Hear the model speak

**Tools > Speak** opens the **Speak** window: a trained model says a text
you type. It needs a graph whose Length Regulator reads **Predicted
durations**, trained on a paired speech set through a Mel Spectrogram. It
reads the checkpoint folder alone, not the recordings or the graph on the
canvas.

A model that learnt the [recordings' pitch](#give-the-model-the-recordings-pitch)
speaks with the pitch its own pitch head predicts for each character, in the
voice of the speaker you pick. Without a pitch head it is refused, by the name
of its Duration Average: wire a **Time Distributed** with 1 unit into
**Predicted** and into an **MSE Loss** on the node's output, and train again. A
checkpoint that does not hold the scale of the pitch it was trained on is
refused too.

1. Open the window. It loads the last model trained or loaded in this session,
   when that run kept a best checkpoint. For another model, choose **Change
   model...** (**Choose a model...** when none is loaded) and pick a run's
   folder, or one of its checkpoint folders. A model that cannot speak is
   refused with the reason.
2. Type the **Text to speak**. The line under the field counts its characters
   and names the ones the model never saw: they are spoken as unknown, not
   skipped. The text is trimmed, and its case lowered, as in training.
3. Pick the **Speaker**, when the model reads one. With more than six
   speakers it is a list with a search field.
4. Press **Generate**. It runs in the background with its stage on screen;
   **Cancel** stops it, and the sound before it stays.
5. **Play** the result, look at its waveform and at the Mel the model made, or
   press **Save WAV...** for a 16-bit WAV file. Nothing is saved otherwise.

| Setting | What it does |
| --- | --- |
| **Speed** | Divides the predicted durations: 2 is twice as fast, 0.5 half as fast. From 0.25 to 4 |
| **Pitch (semitones)** | Moves the voice up or down, from -12 to 12: 12 is one octave, 0 the voice as the model speaks it. Shown for a model trained with a pitch head. Far from 0 it sounds less natural, because the model never heard those pitches |
| **Iterations** | Griffin-Lim steps; more sound cleaner and take longer |
| **Griffin-Lim momentum** (**Details**) | How much of each step carries into the next, 0 to below 1 |
| **Mel refinement steps** (**Details**) | Steps that fit a full spectrum to the Mel first; 0 keeps the first estimate |

The settings start from the checkpoint's Mel to Audio node, or from that
node's defaults, and a change is for the window only. **Pitch (semitones)** is
0 each time a model is loaded. The same text, speaker
and settings give the same sound on the same device. Griffin-Lim needs no
extra model; its sound is clear but buzzy.

**Details** lists the model's Mel settings, characters, speakers and limits.
One text gives at most 60 seconds of sound, or less when the model has a
position table.

Speak takes turns with training, Run Test, Explain, Feature Importance,
Language Model Generation, Clean a Recording and Compare Voices. While one of
them runs, **Generate** is off and says why, and a model you chose loads when it
ends. Closing the window stops the job and frees the model's memory.

## Export the graph's code

**Code** with **PyTorch** writes a model whose `forward` takes one argument
per pin the model reads, named after the pin, in pin order:
`forward(self, text, speaker)`. The node a pin feeds reads that argument.
The audio argument is what the feature node gives the model, `[batch,
frames, bins]`: the Engine's batches compute the Mel Spectrogram, so the
export writes no feature step, as for a Whole clip audio graph, and names the
steps in comments at the top. Each padded
part's lengths reach only the layers its pin feeds, as in training. The
text's are counted from its pad id 0 (`text_lengths`, and `text_key_padding`
for an attention or Transformer Encoder that reads them). The audio's come
beside it, `forward(self, text, speaker, audio, audio_lengths=None)` (None:
every frame is real). The example training loop unpacks each batch in the
same order: `for batch_idx, (text, speaker, target) in
enumerate(train_loader):`, then `output = model(text, speaker)`.
TensorFlow, Keras and PyCyxWiz refuse such a graph by name, and so does
PyTorch when none of the pins reaches a model layer.

When the audio or the durations is the target of MSE, L1, Smooth L1 or Huber
Loss, the export writes a `masked_loss` helper at the top of the file and
the criterion with `reduction='none'`. The loop unpacks the target and its
lengths after the inputs, named after the part: `for batch_idx, (text,
durations, durations_lengths) in enumerate(train_loader):`. With **Targets**
log(1 + target) it takes `durations = torch.log1p(durations.float())`, then
`loss = masked_loss(criterion, output, durations, durations_lengths,
'mean')`: the loss over each row's real steps, as the Engine trains it.

With [two heads](#train-two-heads), the export writes a criterion for each
loss, named after its part (`criterion_durations`, `criterion_speaker`), a
`forward` that returns `durations_pred, speaker_pred` in the losses' order,
and the loss as each loss times its weight: `loss = 0.1 *
masked_loss(criterion_durations, durations_pred, durations,
durations_lengths, 'mean') + 1 * criterion_speaker(speaker_pred, speaker)`.

A [Length Regulator](#make-the-mel-frames-from-the-text) is written as a
`LengthRegulator` module at the top of the file, with the Engine's
arithmetic: one alignment matrix per batch and one batched matmul, and for
Speak, `floor(frames x duration scale + 0.5)` frames per character (halves
round up, as the Engine rounds them). The forward calls it with each input
from its own source and the text's lengths, `x, v10_lengths =
self.layer3(v7, durations, v8, text_lengths)`, and the layers after it read
the frames' lengths it returns (`v10_key_padding` for a Transformer
Encoder). When the audio is a forward argument, it also takes
`max_frames=audio.size(1)`, so its frames match the recordings'. A
durations part that the regulator reads and a loss compares is unpacked
once; its log goes in `durations_log`.

A [Monotonic Alignment](#find-the-durations-while-training) is written as a
`MonotonicAlignment` module: the same search, with no gradient. The forward
returns the durations it finds after the predictions, `return x, v10, v14,
v9`, and the loop trains the duration head on them, one per character:
`aligned_durations_lengths = (text != 0).sum(dim=1).clamp(min=1)`, then
`masked_loss(criterion_head3, head3_pred, aligned_durations,
aligned_durations_lengths, 'mean')`. TensorFlow, Keras and PyCyxWiz refuse
either node by name, and PyTorch refuses them in a graph that is not on a
Data Loader's named pins.

A graph that reads the
[recordings' pitch](#give-the-model-the-recordings-pitch) takes two more
arguments after the parts, `forward(self, text, audio, pitch, voiced,
audio_lengths=None)`, each `[batch, frames, 1]` on the audio's frames. The
script does not measure them, as it does not make a Mel: give it what the
Engine's Pitch node gives. That is, the logarithm of the pitch less the mean
and divided by the spread of the Train recordings' voiced frames (each
speaker's own with **Per speaker**), 0 where a frame has no pitch, and `voiced`
1 or 0. Another pitch tracker gives other values, and a model trained on them
is another model. A **Duration Average** is written as a `DurationAverage`
module with the Engine's arithmetic and no gradient: `x = self.layer6(pitch,
voiced, v9, v20, text_lengths)`. The forward returns its values last, and the
loop trains the pitch head on them by the text's lengths (`average_pitch`,
`average_pitch_lengths`). TensorFlow, Keras and PyCyxWiz refuse both nodes by
name, and PyTorch refuses a graph whose only loss is the pitch head's.

Two encoders that learn [matching pairs](losses-and-optimizers.md#matching-pairs)
are written with a `PairedEmbeddings` and a `MatchingPairsLoss` module, in the
form set on the Paired Embeddings, with the Engine's arithmetic. The text is
unpacked once: the text encoder reads it, and the loss takes it to leave out the
rows that say the same. The learned scale, and the bias of the Sigmoid form, are
in a parameter group without weight decay and outside an L1 or L2 penalty, and the
loop holds the scale at 100 after every step:

```python
# for batch_idx, (text, audio, audio_lengths) in enumerate(train_loader):
#     optimizer.zero_grad()
#     output = model(text, audio, audio_lengths)
#     loss = criterion(output, text)
#     loss.backward()
#     optimizer.step()
#     with torch.no_grad():
#         model.layer5.log_scale.clamp_(max=math.log(100))
```

TensorFlow, Keras and PyCyxWiz refuse both nodes by name.

## Where else it shows

- The data strip above the tabs counts *recordings with text*, no classes.
- The Data Input's **Properties** lists the columns, the durations, what
  they are counted in and **Lower case** (in Align mode, the Monotonic Alignment node that finds the
  durations), and the **Parts** row; the Data Loader's has a row
  per pin: its type, what it is wired to and, after Compile, which layers
  read its lengths.
- Data Studio's **Sources** shows *N recordings with text* and *paired
  speech file*, and **Explore > Samples** plays them with their text (see
  [Look at and listen to a set of recordings](../data-studio/explore-recordings.md)).

The settings are saved with the graph. A reopened project loads the file
again with them, also when Train loads it without opening the dialog.

## Related

- [Train a voice from real recordings](train-a-voice.md)
- [Train on audio](audio.md)
- [Several inputs in a branched graph](../graph-editor/branched-graphs.md#several-inputs)
- [Data Input dialog](../../main-window/data-input-dialog.md)
- [Split images and audio](../data-studio/split-images-and-audio.md)
