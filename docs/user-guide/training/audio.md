---
title: Train on audio
description: Load a folder of recordings, say where their labels are, and choose the features the model reads from every clip.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.7
owner: training
last_reviewed: 2026-12-31
related:
  - remove-noise.md
  - ../../main-window/data-input-formats.md
  - ../data-studio/split-images-and-audio.md
  - ../../tutorials/audio-classification.md
  - ../../reference/nodes/categories/audio.md
redirect_from: []
---

Use this when you have a folder of recordings, each with a class or a
number to predict. For a first run on a ready dataset, follow the lesson
[Classify audio](../../tutorials/audio-classification.md). For recordings
with the text spoken in them, see [Load recordings with their
text](speech-data.md).

## Before you start

The recordings are files of these types, in one folder:

| Type | Extensions |
| --- | --- |
| WAV | `.wav` |
| FLAC | `.flac` |
| Ogg Vorbis and Ogg Opus | `.ogg`, `.oga`, `.opus` |
| AIFF | `.aiff`, `.aif` |
| MP3 | `.mp3` |

The same list holds for class folders, a labels CSV and the dialog's scan.
M4A, AAC and WMA files are not read: convert them first. Folder, file and
class names can use any language's letters.

## Load the recordings

1. Add a **Data Input** node and double-click it.
2. On **Source**, set **File or folder** to the folder. **Detected** names
   the class folders and counts the audio files.
3. Under **Labels from**, choose where the labels are:
   - **Class folders**: each folder inside is a class, and every recording
     under it, at any depth, belongs to it.
   - **Flat folder + labels CSV**: a CSV with a column of file names and a
     column of labels. See [Name files in a labels
     CSV](#name-files-in-a-labels-csv).
   - **No labels**: every recording in the folder and the folders inside it.
     Choose it for the noise and room recordings of an **Audio Augmentation**
     (see [Add recorded noise](#add-recorded-noise)); a run's own clips need
     labels.
4. Set **Sample rate**. A clip recorded at another rate is resampled to it
   on the training device; sound above half the new rate is removed, not
   folded back into lower pitches.
5. Under **Clip length**, choose which part of each recording the model
   reads, and its **Length** in seconds. See [Cut or keep the
   clips](#cut-or-keep-the-clips). Only the part that is used is read from
   the file, so a folder of hour-long recordings costs no more memory than
   one of short clips.
6. Select **OK**. Every recording is decoded once, to find out whether it can
   be used, and the dialog says how many it loaded and how many it leaves
   out. Applying the same files again decodes none of them, only files that
   did not open, for example because another program had them.

Several channels are averaged into one. The classes are numbered in the order
of their names (`2` before `10`), the same for class folders and a labels CSV.

Listen to the set before you train on it: **Data Studio > Explore > Samples**
plays the recordings, shows what the model hears of each, and finds the quiet,
silent, clipped, copied and unreadable ones. **Explore > Profile** shows the
lengths and levels by class or speaker. See [Look at and listen to a set of
recordings](../data-studio/explore-recordings.md).

Next, add a **Mel Spectrogram**, **Spectrogram**, **MFCC**, **Kaldi
Filterbank** or **Chroma** node after the Data Loader: it turns the sound into
the features the model reads. A compile
without one is refused, and its message offers to add one.

## What the model reads

The feature node cuts each clip into frames of **n_fft** samples,
**hop_length** samples apart, and measures what every frame holds:

| Node | Values in a frame (its bins) |
| --- | --- |
| **Spectrogram** | `n_fft / 2 + 1` frequencies |
| **Mel Spectrogram** | `n_mels` mel bands, spaced as the ear hears them |
| **MFCC** | `n_mfcc` cepstral coefficients, the cosine transform of the mel bands |
| **Kaldi Filterbank** | Mel bands as the Kaldi speech toolkit computes them (see [Match a model trained with Kaldi](#match-a-model-trained-with-kaldi)) |
| **Chroma** | How much of each note of the octave sounds (see [Read the notes of music](#read-the-notes-of-music)) |

Each clip's features are computed from that clip alone: the edge of a
shorter clip is mirrored at its own end, the dB floor is below its own
loudest frame, and the frames after its own are 0. The batch carries each
clip's length in frames. Nothing scales the features: put a **Normalize**
after the feature node to centre them (see [Scale the
features](#scale-the-features)). A graph has one feature node; a second one,
in a row or on another branch, is refused.

The clips of a batch go to the training device once, as sound; resampling and
the features are computed there, on the GPU when you train on one.

A clip reaches the model as `[frames, bins]`, one frame after another, with
`1 + samples / hop_length` frames. Choose the first layer to suit:

- **Flatten**, then **Dense**: every value of the clip as one row. A Dense or
  a Batch Norm without a Flatten before it is refused.
- **LSTM**, **GRU**, **RNN** or a **Transformer Encoder**: one frame per step.
  A Transformer Encoder's `d_model` is the number of bins.
- **Conv1D**: along the frames, with a channel for each bin. **Max Pool 1D**
  and **Avg Pool 1D** shorten the frames. An **LSTM**, **GRU**, **RNN** or
  **Transformer Encoder** can read the frames they leave; a global pool or
  **Flatten** ends them before **Dense**.
- **Global Avg Pool** or **Global Max Pool**, then **Dense**: each bin's mean
  or maximum over the clip's frames, one row of `bins` values whatever the
  clip's length. With **Statistics** set to **Mean + std**, Global Avg Pool
  gives each bin's mean, then its standard deviation: `2 x bins` values
  (statistics pooling, as in x-vector speaker models).
- **Reshape** to `frames,bins,1`, then **Conv2D**: the features as a picture.

**Compile** shows the size under **input per sample** once the recordings are
loaded. With **Whole clip**, see which first layers read the clips' lengths
in [Cut or keep the clips](#cut-or-keep-the-clips).

## Train on the raw waveform

Leave the feature node out and the model reads each clip's samples
themselves: a clip reaches it as `[samples, 1]`, one value a step, at the
Data Input's sample rate. Compile says so with a note on the Data Input, and
the Data Input's clip card shows the samples each clip gives.

Open the model with a **Conv1D** with a stride: its filters learn their own
filter bank where a Spectrogram would compute a fixed one, and the stride
cuts the steps the next layers read (a kernel of 80 samples with stride 16
turns one second at 8,000 Hz into 496 steps). Then pools and more Conv1D
layers, and a global pool before **Dense**, as on features.

- A **Dense** or a **Batch Norm** first is refused with `CW-C-0205` on the
  Data Input: its quick fix adds a feature node there.
- An LSTM, GRU or RNN straight on the waveform runs one step a sample: Compile
  sizes its memory from the longest clip's samples, so open with a strided
  Conv1D instead.
- **Normalize**: **Per clip** scales each clip by its own samples' mean and
  standard deviation, and **Same for every channel** works as on any data.
  **Per bin** needs feature rows and is refused.
- **Audio Augmentation**: gain, rooms and noise run on the waveform. Its frequency and
  time masks are measured in bins and frames, so they are refused: set both
  mask probabilities to 0, or add a feature node.
- With **Whole clip**, each clip carries its length in samples, and every
  Conv1D and 1-D pool reads each clip's own samples, on every branch of a
  [graph that branches](../graph-editor/branched-graphs.md). The shortest clip
  must keep a step on each branch; Compile names the layer that leaves it none.

A **Batch Norm** after each Conv1D steadies training on the waveform. There it
normalises each channel over the batch's real steps
only (see the [BatchNorm node](../../reference/nodes/normalization/batchnorm.md)).
In one case it differs from PyTorch: a training batch with a single real
step in all gives the Batch Norm's shift (`beta`) with no gradient, where
PyTorch raises an error, so a last batch of one short clip does not end the
run.

The example `examples/cyxgraph/audio/test_11_raw_waveform_m5.cyxgraph`
trains an M5-style network this way on whole spoken digits: a Conv1D with
kernel 80 and stride 16, three more Conv1D blocks with Batch Norm and Max
Pool 1D, then **Global Avg Pool** and **Dense**. Its README says how it
differs from M5 and why.

## Cut or keep the clips

**Clip length** on the Data Input says which part of each recording the model
reads. The dialog shows what the mode does with your recordings (how many
are longer than the length) and how many frames the feature node gives.

| Mode | What the model reads |
| --- | --- |
| **Head** | Each clip from its start, cut at **Length**; a shorter one padded with silence after its end. The default. |
| **Centre** | Each longer clip around its middle, cut at **Length**; a shorter one padded after its end. |
| **Random (Train)** | Training: a window of **Length** at a random place in each longer clip, drawn again each epoch from the run's seed, the epoch and the clip's row, so a resumed run draws the same windows. Validation, Test and Run Test take the middle. |
| **Whole clip** | Every recording whole. A batch is padded to its longest clip and carries each clip's length. When the set holds recordings of more than 256 frames, that width is rounded up to a multiple of 32 frames, at most the longest recording: a GPU then reuses its memory from batch to batch. The added frames are padding like the rest. **Length** is not used. |

The mode and the length a new Data Input starts with are set in
**Preferences > Training > Audio clips**.

For Head, Centre and Random, the compiler uses the configured length
without scanning the recording list. For Whole clip, it finds the shortest
and longest usable recordings together at the target sample rate.

With **Whole clip**, the clips of a batch have different numbers of frames,
and the first layers decide what that means:

| First layer | With Whole clip |
| --- | --- |
| **LSTM**, **GRU**, **RNN** | Each clip stops at its own last frame (the lengths are given to the layer). |
| **Multi-Head Attention**, **Transformer Encoder** | The padding frames are masked out. |
| **Normalize** | Its statistics leave the padding out. |
| **Global Avg Pool**, **Global Max Pool**, **Attentive Pool** | Each clip is pooled over its own frames: the mean divides by the clip's frames, the maximum never comes from the padding, and the Attentive Pool gives the padding no weight. |
| **Time Distributed**, **Layer Norm**, **Dropout**, activations | Frame by frame: they keep the frames, and the next layer decides. |
| **Conv1D**, **Max Pool 1D**, **Avg Pool 1D** | Each reads each clip's own frames only: the padding never reaches a real output, and a clip gives the same output in any batch. The global pool that ends them pools each clip's own frames after them. A **Batch Norm** between them normalises each channel over the batch's real frames only, and writes 0 after each clip's own. An **LSTM**, **GRU**, **RNN**, attention or **Transformer Encoder** after them reads the frames they leave of each clip. |
| **Flatten**, **Reshape**, **Conv2D** | Refused: they need every clip to have the same number of frames. Use **Head**, **Centre** or **Random**. |

After a stride, a pool or `valid` padding, a clip's own frames are
`floor((frames + 2 x padding - dilation x (kernel - 1) - 1) / stride) + 1`, as
PyTorch counts them. Compile checks this for the shortest recording of the
training dataset and of each dataset wired to the Data Split as Validation or
Test: a Conv1D or pool that leaves it no frame (or sample) is refused, naming
the layer, the dataset and its part, the recording's seconds and frames, and
the length under which recordings would have to go. Training and Run Test
check a wired dataset again when they read it, since it may have been loaded
or replaced after Compile. Use a smaller kernel, stride or pool, padding
`same`, or take those recordings out of the set (a batch of only such clips
could not run). A clip shorter than the feature node needs for one frame
counts as that minimum, since the batches pad it with zeros to it.

Code export writes the model alone. What the Engine does to the recordings
before it, from **Voice Activity** to **Normalize**, is listed in comments at
the top of the code, each step with the settings that are not its defaults. The
exported model reads the features, as many values a frame as the feature node
gives, deltas and extra values included (an LSTM, GRU or RNN after it gets that
`input_size`). The exported model of a Whole
clip run takes each clip's frames as `forward(x, lengths=None)` and gives them
to the layers that read them (global pools, LSTM, GRU, RNN, Conv1D and the
1-D pools); without `lengths`, every frame is read.

The example `examples/cyxgraph/audio/test_07_mfcc_statistics_pooling.cyxgraph`
trains a Dense network on whole spoken digits this way: **MFCC**,
**Normalize** per bin, **Global Avg Pool** with **Mean + std**, then
**Dense**. Two more examples run Conv1D over the frames of whole clips:
`test_08_mel_conv1d_cnn.cyxgraph`, a CNN on mel with a dilated
depthwise-separable block and **Max Pool 1D**, and `test_09_mfcc_tdnn.cyxgraph`,
a time-delay network (the frame layers of x-vector speaker models) on MFCC.

### Put recordings of similar length together

A batch of whole clips is as long as its longest one, and the rest is filler
the model computes for nothing. Two settings of the Data Loader make less of
it:

- **Similar lengths together** (`similar_lengths`; on in a new Data Loader, off
  in a graph saved without it): recordings of about one length share a batch,
  and the batches still come in a new order every epoch. On 400 spoken digits
  of 0.2 to 1.3 seconds in batches of 32, the filler falls from 48% of the
  frames to 21%.
- **Count by**: **Length** (`batch_by`) with **Length of a batch**
  (`batch_length`) in seconds: a batch takes recordings until its padded length,
  the longest one times how many there are, would pass that. **Batch size** is
  then the most it may hold. A longer recording makes a batch of its own.

A recording's length is what the file says, or what a **Voice Activity** leaves
of it. In the other clip modes every clip is of one length and nothing changes.

## Leave the silence out

Recordings often begin and end with silence. With **Head**, a clip of one
second then holds the second before anybody speaks. Put a **Voice Activity**
node straight after the **Data Loader**, before an Audio Augmentation and the
feature node: it takes the silence out of every recording first, and the clip
is cut from what is left.

It looks at the recording every 10 ms and compares 40 mel bands with the
quietest tenth of that recording. So neither the recording's level nor a
steady noise, such as a fan, matters. It does not tell speech from other
sounds: a door or music counts as sound, and so does a noise that swings by
8 dB or more. A sound that goes on through the whole recording is its
background.

| Setting | What it does | Default |
| --- | --- | --- |
| **Remove** | **Silence at the ends**: only before the first sound and after the last. **All silence**: pauses inside the recording too; the parts are joined without a cross-fade. | Silence at the ends |
| **Threshold** | How far a moment must stand above the recording's own background. Higher: more counts as silence. | 0.4 |
| **Hold (ms)** | Sound this close to a kept part is kept too, so soft beginnings and ends stay. | 100 |
| **Shortest sound (ms)** | Anything shorter, such as a click, counts as silence. | 60 |
| **Range (dB)** | How far below the recording's loudest part the background may lie. | 60 |

Train, Validation and Test recordings are trimmed alike, once, when the
recordings are prepared. A recording with nothing above its background is kept
whole, so no part of the split loses a row; the Console says how many there
were.

After a run, Run Test or Local Debug has prepared or read the recordings, the
node's **Result** in **Properties** says what is left, as "Kept 5 h 40 min of
6 h 36 min (86 %).". Try another **Threshold** when that is far from what you
expect. After the Engine is started again, the lines come back with the next
run that reads the recordings.

With **Whole clip**, the lengths the Data Input and Compile show are those
before the silence is out. When a trimmed recording is too short for the
model's Conv1D or pool, the run says so before its first batch.

The example `examples/cyxgraph/audio/test_13_voice_activity.cyxgraph` trains
on whole spoken digits without the quiet at their ends.

A paired speech set can use the node when its durations are found by a
**Monotonic Alignment**; durations read from a column count the whole
recordings, so they refuse it.

## Even out the level

Recordings made at different distances or with other microphones differ in
level, and a Mel Spectrogram shows that as clearly as the sound. Put an **Even
Out the Level** node straight after the **Data Loader**, or straight before or
after a **Voice Activity**. It makes each recording louder or softer by one gain
of its own, so the sound keeps its shape.

| Setting | What it does | Default |
| --- | --- | --- |
| **Level (dB)** | The level each recording is brought to: the root mean square of its samples, in dB of full scale | -23 |
| **Peak limit (dB)** | No sample goes above this. A recording with loud peaks stays below the level for it. | -1 |
| **Most gain (dB)** | No recording is raised by more than this, so one that holds almost nothing does not become a loud hiss. | 40 |

The gain is the smallest of the three. Digital silence stays as it is.

After a Voice Activity, the level is that of the sound that is left. Before it,
the silence counts too, so a recording that is half silence is raised more. Data
Studio adds the node after a Voice Activity; [drag it](../data-studio/sound-recipe.md#move-a-step)
to change that.

Train, Validation and Test recordings are evened out alike, once, when the
recordings are prepared. In `examples/datasets/spoken_digits`, the recordings of
theo are at -44 dB on average and the others between -22 and -25 dB; after the
node all 400 are within about 1 dB of -23 dB.

Use the node or Normalize's **Per clip**, not both, to take the level out.
**Per clip** scales the finished features and hides how one recording differs
from another in more than its level.

The example `examples/cyxgraph/audio/test_15_sound_recipe.cyxgraph` has the node
in a whole recipe.

## Scale the features

Nothing scales audio features unless the graph says so. Add a **Normalize**
after the feature node and choose its **Statistics**. A new Normalize on an
audio graph starts at **Per bin, fitted on Train**:

- **Per bin, fitted on Train**: one mean and standard deviation for each mel
  band, frequency or coefficient, measured on the Train clips' own frames
  (the padding left out) when training starts. They are kept with the model
  and its checkpoints, so **Run Test**, a warm start and a resumed run scale
  by the same values. A Validation or Test clip never changes them. Each
  Train clip is measured as Validation and Test read it: with **Random
  (Train)**, its middle window, not the random windows training reads.
- **Per clip**: each clip by the mean and standard deviation of its own
  frames. With the feature node's **Deltas**, the values, the deltas and the
  delta-deltas each by their own mean and standard deviation, since they lie
  on other scales; each of the **Extra values per frame** by its own too. Nothing is kept. An older Engine did much the same to every audio
  graph without being asked (it counted the padding too); choose this to
  keep that.
- **Same for every channel**: the one mean and standard deviation typed on
  the node.

After any of them, the frames after a clip's own stay 0. **Per channel** and
**ImageNet** are for images and are refused here. **From the training rows**
is refused too: measuring every value would count each clip's padding. Properties shows, under the
choices, whether the active model has fitted per-bin statistics for this
node name. Renaming the node or changing the active model refreshes the
display immediately. **What it does** says what the node computes.

## Set the feature node

Select the node: its settings are in **Properties**. This section is about
**Spectrogram**, **Mel Spectrogram** and **MFCC**. They are torchaudio's
(`Spectrogram`, `MelSpectrogram`, `MFCC` and `AmplitudeToDB`), with
torchaudio's defaults and the same results. A new node gives dB, as
torchaudio's `MFCC` does; its `Spectrogram` and `MelSpectrogram` give plain
values and leave dB to `AmplitudeToDB`.

| Setting | What it does | Default |
| --- | --- | --- |
| **N FFT** | Samples an FFT covers. Larger tells closer frequencies apart, and blurs when they happen. | 400 |
| **Window length** | Samples of a frame that are used, up to N FFT. `0` uses them all. | 0 |
| **Hop length** | Samples between two frames. `0` is half the window. | 0 |
| **Window** | How a frame fades in and out: Hann, Hamming or Rectangular. | Hann |
| **Centre frames** | Frames are centred on every hop, the clip extended by half of N FFT at each end. Off, only whole frames inside the clip. | On |
| **Padding** | What the clip is extended with: its reflection, zeros or its edge sample. | Reflection |
| **Pre-emphasis** | Lifts the high frequencies of the clip before its frames are cut; speech commonly uses 0.97. `0` is off. | 0 |
| **Power** | The magnitude of a frequency, or its square, the power. | Power |
| **N Mels**, **F min**, **F max** | The number of mel bands and the frequencies they span. An F max of `0` is half the sample rate. | 128, 0, 0 |
| **Mel scale**, **Mel norm** | HTK or Slaney (librosa's) spacing; Slaney norm gives every band the same area. | HTK, none |
| **N MFCC** | The coefficients kept, at most N Mels. | 40 |
| **Scale** | dB, the natural logarithm, the plain (linear) values, or [PCEN](#even-out-the-loudness-with-pcen). On an **MFCC** it is **Mel input**, what the transform reads: dB or the natural logarithm. | dB |
| **Top dB** | The quietest value kept, below the clip's own loudest. `0` keeps all. | 80 |
| **Floor** | The smallest value a logarithm is taken of. | 1e-10 |
| **Extra values per frame** | Loudness and what the spectrum looks like, one value each, after the others: see [Add values to every frame](#add-values-to-every-frame). | None |
| **Deltas** | Each value's change over time, appended after the values: **Delta** doubles the values per frame, **Delta and delta-delta** (the deltas' own change) triples them. | None |
| **Delta window** | Frames each delta reads: odd, 3 to 99. | 5 |

To repeat a torchaudio or librosa pipeline, give the node the same numbers.
Speech at 16 kHz is often read with N FFT 400, Hop length 160 and 80 mels.

### Even out the loudness with PCEN

Set **Scale** to **PCEN** on a **Spectrogram** or **Mel Spectrogram** to read
sound recorded near and far, or over a steady hum. PCEN (per-channel energy
normalization) divides each band by its own loudness of the moment before,
then takes a root, instead of a logarithm:

| Setting | What it does | Default |
| --- | --- | --- |
| **Gain** | `1` takes the loudness out, `0` leaves it. | 0.98 |
| **Bias** | Added before the root and taken off after it. | 2 |
| **PCEN power** | The root: lower squeezes more. | 0.5 |
| **Time constant (s)** | How long the loudness is averaged over. | 0.4 |
| **Epsilon** | What counts as silence, as an energy. | 0.000001 |

They are librosa's `pcen` settings, and the numbers are librosa's but for the
start: the average starts at each clip's first frame, not at 1. A silent band
is 0, so an **Audio Augmentation**'s masks need no Normalize after it. An
**MFCC** has no PCEN, because its transform is of a logarithm.

### Add values to every frame

**Extra values per frame** adds one value a frame for each box you check, on
the node's own frames:

| Box | What it measures |
| --- | --- |
| **Loudness (RMS)** | The root of the mean square of the frame's samples |
| **Zero crossings** | The share of samples where the sound changes sign: high for hiss, low for a hum |
| **Spectral centroid** | The mean frequency of the frame's magnitude spectrum, in Hz: how bright it sounds |
| **Spectral bandwidth** | How far the frequencies spread around it, in Hz |
| **Spectral rolloff** | The frequency below which **Rolloff share** of the magnitude lies, in Hz |

They are librosa's. The line under the boxes says what the model then reads:
"The model reads 82 values per frame: 80 Mel bands and 2 extra values."

- They come last, after the values and their deltas, and have no deltas of
  their own.
- The last three are in Hz, thousands beside values of a few tens. Put a
  **Normalize** after the node: **Per bin** and **Per clip** scale each by its
  own mean and standard deviation. **Compile** warns when none follows.
- With **Pre-emphasis** they are measured on the lifted clip.
- An **Audio Augmentation**'s frequency masks leave them, since they are no
  bins; a time mask covers them with the rest of its frames.

A model that Speak runs, or a **Mel to Audio** node, needs the plain Mel:
extra values, deltas, PCEN and Pre-emphasis are refused there by name.

The example `examples/cyxgraph/audio/test_12_pcen_frame_values.cyxgraph`
trains on 40 mel bands with Pre-emphasis and PCEN and three of these values.

### Match a model trained with Kaldi

**Kaldi Filterbank** gives the log mel energies that models trained with
Kaldi, ESPnet or WeNet read (torchaudio's `compliance.kaldi.fbank` without
its random dither). No setting of a Mel Spectrogram gives the same numbers:
frames are set in milliseconds and start with the clip, each frame loses its
mean and is pre-emphasised by itself, and the mel scale and window are
Kaldi's own.

Give the node the model's numbers; its defaults are Kaldi's (25 ms frames
every 10 ms, 23 bands from 20 Hz). Set **Sample scale** to **Times 32768** for
a model that Kaldi itself trained, which reads samples as 16-bit numbers. With
**Only whole frames** off there is a frame for every shift, and the clip is
mirrored at its ends. The logarithm's silence is not 0, so use an **Audio
Augmentation**'s masks with a **Normalize** after the node.

### Read the notes of music

**Chroma** says which notes of the octave sound in a frame, the same note in
every octave counted together: 12 values from 0 to 1, C first, the loudest
note 1 (librosa's `chroma_stft`). It suits chords, keys and cover songs, and
says little about speech.

- A long **N FFT** tells low notes apart: 2048 at 22,050 Hz does so from about
  180 Hz up.
- **Tuning** says how far the music is from A = 440 Hz, in classes. librosa
  guesses it from each recording; here it is a setting, the same for all.
- A silent frame is 0.

### Deltas

Speech models often read each coefficient with its change over time: 13
MFCCs, their deltas and their delta-deltas make the classic 39 values a frame.
Set **Deltas** on the feature node rather than adding a node. They are
torchaudio's `compute_deltas`:

d(t) = sum over k = 1 .. N of k (c(t + k) - c(t - k)) / (2 sum of k^2), with
N = (window - 1) / 2. A window of 5 reads 2 frames either side.

- Each clip's deltas use its own frames only. At its first and last frame the
  frame itself is repeated past the end, as torchaudio's replicate padding
  does on a clip alone; the padding of a shorter clip in the batch is never
  read, and the frames after a clip's own are 0 in every block. With
  **Head**, **Centre** or **Random**, a recording shorter than the length has
  its own frames; with **Whole clip**, every clip does.
- The model reads `[frames, values x 2]` or `[frames, values x 3]`: the
  values first, then the deltas, then the delta-deltas.
- They are computed before **Normalize**, into the prepared audio set like
  the values. **Per bin** fits a mean and standard deviation for every one
  of them; **Per clip** scales each of the three blocks by its own.
- A gain on dB features moves the values but not their deltas: a change over
  time does not see a constant added to every frame.
- An **Audio Augmentation** frequency mask is drawn over the feature's own
  bins, as without deltas, and the same band is set to 0 in the values, the
  deltas and the delta-deltas, so the band is gone from all three. torchaudio
  has no rule for masking stacked deltas; this one is the Engine's. A time
  mask covers every value of its frames.
- An even window is refused: torchaudio would read it as one frame less.

The example `examples/cyxgraph/audio/test_10_mfcc_deltas.cyxgraph` trains on
MFCCs with deltas and delta-deltas.

**Compile** warns when some mel bands hold no frequency: with few FFT bins and
many mels, the narrow low bands fall between two frequencies and stay at the
floor. Use fewer mels or a larger N FFT.

## Augment the training clips

To show the model more kinds of sound than the recordings hold, put an
**Audio Augmentation** node between the **Data Loader** and the feature node.
It changes each Train clip of a training pass, each step with its own chance
(its **probability**, 0 to 1; 0 leaves the step out):

| Step | What it does | Settings (default) |
| --- | --- | --- |
| **Gain** | Multiplies the clip by 10^(g / 20), g drawn between the two values, in dB. Nothing is clipped. | 0.5, -6 to 6 dB |
| **Room** | Adds the echo of a room, recorded or made by the Engine. See [Put the clips in rooms](#put-the-clips-in-rooms). | 0.5; off until rooms are connected or made |
| **Recorded noise** | Adds a piece of one of your noise recordings. See [Add recorded noise](#add-recorded-noise). | 0.5, 5 to 25 dB; off until noise is connected |
| **Gaussian noise** | Adds even, made noise at a signal-to-noise ratio drawn between the two values, measured over the clip's own samples. A silent clip gets none. | 0.5, 10 to 30 dB |
| **Frequency masks** | Sets bands of up to the given bins to 0 in every frame (SpecAugment). With **Deltas**, each band at the same bins of the values, the deltas and the delta-deltas. | 0.5, 1 mask of up to 10 bins |
| **Time masks** | Sets runs of up to the given frames to 0 in every bin, inside the clip's own frames (SpecAugment). | 0.5, 1 mask of up to 20 frames |

They run in this order. They are torchaudio's `gain`, `fftconvolve`,
`add_noise` and `mask_along_axis`, and are checked against them. Each clip's draws come from the run's seed, the epoch
and the clip, so a resumed run draws the same and every epoch draws new ones.
**Validation**, **Test**, **Run Test**, **Local Debug**'s sample and the
**Per bin** statistics read every clip as it is, unless **Applies to** says
otherwise:

- **Train** (the default): only Train clips are changed. Right for a model that
  has to understand noisy sound, since its score is then on the recordings as
  they are.
- **Train, Validation and Test**: a Validation or Test clip is changed too, by
  one draw of its own that is the same in every epoch and every run, so epochs
  and models can be compared. For a model that [takes noise out of
  recordings](remove-noise.md). Every step whose probability is above 0 then
  reaches those clips, the masks too. The **Per bin** statistics are still
  fitted on the clips without the changes.

Where each step runs:

- **Gain**, **Room** and both **noises** change the waveform before the
  feature node. The prepared audio set then keeps the recordings whole and the features are
  computed for every batch on the training device, which is slower than
  reading prepared features.
- The **masks** run on the features after **Normalize**, so a masked value is
  0: the mean when a **Per clip** or **Per bin** Normalize centres the
  features. Masks alone keep the prepared features: a graph with only masks
  reads the same set as without them.

Use the masks with a **Per clip** or **Per bin** Normalize after the feature
node. Without one, 0 is not silence for dB, log or MFCC features but a loud
value (0 dB is a power of 1), so a mask adds a bright band instead of hiding
one. Compile warns when the masks are on and no such Normalize follows the
feature node; linear features are not affected (0 is silence there).

With dB features, a gain of g dB moves every value of the clip by g, the
**Top dB** floor included (it follows the clip's loudest value); only values
clamped at the **Floor** setting stay. A **Per clip** Normalize removes the
gain again, **Per bin** keeps it.

The Console says once where the augmentation ran ("Train clips augmented on
...") and what it draws. A graph can have one **Audio Augmentation** node.

### Add recorded noise

A model that will hear a street, a fan or a kitchen learns more from those
sounds than from Gaussian noise. Give it a folder of them:

1. Add a second **Data Input**, set it to the folder of noises, and set
   **Labels from** to **No labels**. Recordings in folders inside it are read
   too.
2. Connect its output straight to the **Noise** pin of the **Audio
   Augmentation**, with no Data Split and no Data Loader between: the noises
   are no rows of the run.
3. Open **Recorded noise** in **Properties**. It says how many recordings it
   reads, and sets:

| Setting | What it does | Default |
| --- | --- | --- |
| **Probability** | The chance a Train clip gets a noise. 0 = never. | 0.5 |
| **SNR min (dB)**, **SNR max (dB)** | How far the clip stands above the noise, drawn between the two. Lower: louder noise. | 5, 25 |

Each clip that gets a noise draws one of the recordings and a place in it. A
noise that ends before the clip does goes on at its beginning. The recordings
are resampled to the run's **Sample rate** and read whole: their Data Input's
own sample rate, clip length and labels are not used. The noise is added after
the **Room** step, because a noise recording holds the room it was made in.

Choose noises that are not the sounds the model has to tell apart. For real
work, the noise part of [MUSAN](https://www.openslr.org/17/) is a common
start (Creative Commons Attribution 4.0); take its speech and music parts only
when other voices and music are what the model has to ignore.

### Put the clips in rooms

Recordings made close to a microphone sound dry; in use, the model hears them
across a room. The **Room** step gives a Train clip the echo of one. **Rooms**
says which:

- **Recorded: the Rooms pin**. A second or third **Data Input** with a folder
  of room recordings, set up as for the noises and connected straight to the
  **Rooms** pin. A room recording (a room impulse response) is what a
  microphone hears of one short, sharp sound in the room.
  [RIRS_NOISES](https://www.openslr.org/28/) holds recorded and simulated ones
  (Apache 2.0).
- **Made by the Engine**. No recordings are needed: the echo is noise that
  dies away, drawn anew for each clip.

| Setting | What it does | Default |
| --- | --- | --- |
| **Probability** | The chance a Train clip gets a room's echo. 0 = never. | 0.5 |
| **Echo length min (s)**, **Echo length max (s)** | Made rooms: the time the echo takes to fall by 60 dB, drawn between the two, at most 10 s. | 0.2, 0.8 |
| **Direct sound min (dB)**, **Direct sound max (dB)** | Made rooms: how far the sound itself stands above its echo. Lower: further from the microphone. | 0, 12 |

The clip itself stays as it is and the echo is added to it, so nothing moves
in time and the loudness is not set back. An echo that would ring on past the
clip's own end is cut there. In a made room every frequency dies away at the
same rate; in a real one the high ones die faster, so recorded rooms are
closer to the truth.

Both kinds of recordings are prepared once, as the clips are (see [Prepared
once](#prepared-once-read-by-every-run)). They are read by training only, and
a run's checkpoint records which files they were.

The example `examples/cyxgraph/audio/test_14_noise_and_rooms.cyxgraph` trains
on spoken digits this way, with seven noises and four rooms that a script made.

## Name files in a labels CSV

The columns are found by name (`filename`, `file`, `path`, `id` and the like;
`label`, `class`, `category`, `target` and the like), or type them in **File
name column** and **Label column**. The separator is a comma, a semicolon, a
tab or a pipe (`|`), whichever the header line holds most of. An empty cell
at the start or end of a line is still a cell, and blank lines are skipped.

A row names its file in one of these ways, tried in this order:

1. The path inside the audio folder: `speakerA/0001.wav`.
2. The same path without its extension: `speakerA/0001`.
3. The file's name alone, with or without its extension, wherever it is in
   the folder: `0001.wav`.

A name that fits several files is refused, so a label never goes to the
wrong recording. A row whose file is not there, or without a name or a
label, is left out and counted.

A file is one clip however many rows name it, so it cannot land in both
Train and Test. A later row with the same label (and the same group, with
a group column) is left out and counted ("listed again on line 9; its first
row (line 4) is used"). A later row with another label or group is refused,
naming the cell and both lines, with up to three examples, since the file
cannot have both: give each file one row.

## Keep each speaker in one part

When the same people speak in every class, a split that mixes their
recordings tests the model on voices it trained on, and the score says
little about a new voice. On the spoken digits (four speakers), a small
model scored 89 % with the voices mixed and 49 % on a voice it never heard.
To test on new voices:

1. Give the labels CSV a column that names the speaker (or the session, the
   microphone: anything whose rows must stay together), for example
   `examples/datasets/spoken_digits/utterances.csv`'s `speaker`.
2. In the Data Input dialog, under the CSV's columns, type its name in
   **Group column** and select **OK**.
3. Compile. The Data Split's messages give the parts' counts, *each value
   of 'speaker' in one part*, and warn when the parts' shares are more than
   5 points from the ratios.

The rule is in [Split images and
audio](../data-studio/split-images-and-audio.md#keep-a-speaker-in-one-part).
A row with the group cell empty is left out and counted. The column is
never guessed from the header: left empty, there are no groups. Changing a
row's group in the CSV after **Apply** stops **Train** and **Run Test**
until you apply again, as for a label. A run records its group column, and
**Run Test** refuses a Data Input that now keeps another one (or none),
since its test part would not be the one the model was kept from.
Class folders have no group column yet: use a labels CSV.

When the speaker is the class (a model that tells people apart), set the Data
Split's **Parts are made of** to **Whole classes** instead: [Tell people apart by
voice](tell-people-apart-by-voice.md).

## See what was left out

A recording is left out of training, validation and test when it cannot be
decoded to its end, is empty, holds fewer frames than its header says, holds
values that are not numbers, is of a type that is not read (M4A, AAC, WMA),
or is at a rate that cannot be taken to the sample rate.

1. In the Data Input dialog, open **Audit**.
2. Read **unusable_audio_files**: how many recordings are left out, and the
   first five with the reason. The log lists all of them at Debug level.

They are taken out before the Data Split, so the parts and the batches keep
their sizes. A class without one usable recording is refused.

A **Row Filter** between the Data Input and the Data Split leaves out more, by a
condition or by name: see
[Prepare recordings with a recipe](../data-studio/sound-recipe.md#leave-recordings-out-by-a-condition).
Compile says how many of how many it left out.

**silent_audio_files** counts the recordings that hold only silence, or
almost (below -60 dBFS). Silence is data: they are used as they are.

## Change the recordings

Training reads the recordings as they were when you applied the Data Input.
When a file or a class folder was added, removed or changed since, or a label
in the CSV, **Train** and **Run Test** stop and name the change: open the
**Data Input** and select **Apply**.

## The features belong to the model

A model only understands the features it learned from, so a run's checkpoints
record them: the sample rate, the clip mode and length, every setting of the
feature node (its **Deltas** and window, PCEN and extra values included), the settings of a **Voice Activity** and an **Even Out the Level** and which comes first, the Normalize statistics and, for **Per bin**, the fitted
values. **Run Test**, a warm start and a resumed run compare them with
the graph and the recordings as they are now, and stop when one differs, with
its name: "the Mel Spectrogram's scale is now log; the model trained with db".
Set it back, or train again.

A resumed run also needs the files it started with: a recording added, removed
or written again in the folder refuses the resume, and so does a labels file by
which a Row Filter now leaves other recordings out. A Validation or Test
Dataset wired to the Data Split must be loaded with the training recordings'
sample rate and length.

A checkpoint of an audio run from an Engine that did not record this cannot be
used: train again. Neither can one from an Engine that scaled every clip
without a node: the message names it ("an older Engine").

## Prepared once, read by every run

When training starts, every recording is decoded once and the feature node's
features are computed from it on the run's device, in parts. The Console
counts them ("Preparing audio: 2400 of 11704 recordings") and **Stop** ends
the preparation, in a training run and in **Run Test**. The result is kept in the project's `cache/audio` as one
file, the prepared audio set. While the Engine writes it, a shorter temporary
name in the same folder avoids adding extra length to deep project paths.

The next run reads the set and decodes nothing ("Reading the 11704 prepared
recordings from ..."), as long as the recordings, the clip mode and length,
every setting of the feature node, the settings and the order of a **Voice Activity** and an **Even Out the Level**, and the device are the same. **Run Test**,
**Local Debug**, a warm start, a resumed run and the **Per bin** statistics
read the same set. Change one of these, and the next run prepares a new set.

What the set holds depends on the clip mode:

| Mode | The set holds | Each batch |
| --- | --- | --- |
| **Head**, **Centre**, **Whole clip** | Each clip's features | Takes its clips' features |
| **Random (Train)** | Every recording whole, at the sample rate | Cuts its windows and computes their features |
| Any mode with an **Audio Augmentation**'s gain, room or noise | Every recording whole, at the sample rate | Cuts, changes and computes each clip |

Either way a clip holds the same samples: a **Centre** window of a recording
at another rate is the whole recording resampled, cut there, so turning gain,
rooms or noise on changes no Validation or Test clip. Only the window and the few
samples before it that the resampling filter reads are decoded.

The recordings of an **Audio Augmentation**'s **Noise** and **Rooms** pins are
prepared sets of their own, whole and at the run's sample rate, and are kept
and read again in the same way.

On a GPU the set stays in the device's memory for the run when it fits a
quarter of it (the noises and the rooms: a quarter of that each); otherwise, and on the CPU, each batch is read from the file
(on the CPU that is the faster way). The batches are the same either way.

**Worker threads** on the Data Loader's **Advanced** tab is how many threads
decode the recordings while the set is prepared; 0 takes every CPU core. With
**Prefetch** above 0 on the **Batches** tab the training batches are made ahead
on a thread of their own, so the model waits less for clips that are cut or
changed for each batch. The batches are the same with any number of either.

If you switch projects during a recording scan or preparation, the Engine
saves results and cleans up old files in the project that started the work.

A file in `cache/audio` that is damaged or cut short is not read: the Console
says why and the set is prepared again. A set not used for 30 days goes, and
the oldest sets go when the sets pass 10 GB; the most recently used set always
stays, and so do the checks of the recordings, which are kept by a rule of
their own. To free the space, clear **Prepared audio (this project)** in
**Preferences > Storage**. The set a run is reading stays.

## If something goes wrong

**"row(s) fit more than one audio file"**: the labels CSV gives a name that
several files have. The message lists them. Write each file's path inside
the audio folder in the CSV.

**"row(s) give a file another value than its first row"**: two rows of the
labels CSV name the same file with a different label (or group). The message
names the cell and gives the lines. Keep one row for each file.

**"the file name column '...' is not in the header"**: the column typed in
the dialog is not in the CSV. The message lists the columns it has. Clear
the field to have the column found by name.

**"the recordings in '...' are not those that were loaded"**: see [Change the
recordings](#change-the-recordings).

**"none of the ... recordings can be used"**: every file failed the check. The
message gives the first one's reason.

**"no audio file"**: the folder holds none of the types in the table, or
holds its recordings directly while **Labels from** is **Class folders**.

**"a clip is ... samples long ... and n_fft ... needs more than ..."**: the
clips are no longer than half of **n_fft**, so there is nothing to mirror past
their ends. Set a longer **Length** on the Data Input, or a smaller **n_fft**
on the feature node.

**"adds frequencies in Hz to every frame"**: the feature node has a spectral
centroid, bandwidth or rolloff on and no **Normalize** brings them to the
scale of its other values. Add one with **Per bin** or **Per clip**.

**"... a frame here needs ..."**: the clips are shorter than one frame of the
**Kaldi Filterbank**. Set a longer **Length** on the Data Input, or a shorter
**Frame length** on the node.

**"both turn the clips into features"**: the graph has two feature nodes.
Keep one: an **MFCC** makes its own mel bands, so it needs no **Mel
Spectrogram** before it.

**"does not record how recordings became its features"**: see [The features
belong to the model](#the-features-belong-to-the-model).

**"needs every clip to have the same number of frames, and Whole clip..."**:
the first layer after the features cannot read clips of different lengths.
See [Cut or keep the clips](#cut-or-keep-the-clips).

**"... leaves the shortest recording of '...' (...) no step"**: with **Whole
clip**, the named Conv1D or pool gets too few frames (or samples) of the
shortest recording of the dataset the message names (the training dataset,
or one wired as validation or test) for its window. Make its kernel, stride or pool smaller, use
padding `same`, or take out the recordings shorter than the length the
message gives. See [Cut or keep the clips](#cut-or-keep-the-clips).

**"Per bin is for audio"**: the graph's data is not audio. **"Per bin scales
each feature row ..."**: the graph has no feature node, so the model reads
the raw waveform; use **Per clip** or **Same for every channel**, or add a
feature node.

**"... comes before 'Mel Spectrogram', and a run scales the features ...
after it"**: a **Normalize** stands between the Data Loader and the feature
node. A run always scales the features the feature node makes, so move the
Normalize after the feature node.

**"... comes after 'Mel Spectrogram', and a run puts its gain, echo and noise
on the waveforms before the feature node"**: an **Audio Augmentation** stands after
the feature node. A run always changes the waveforms before the features (and
masks the features after Normalize), so move it between the Data Loader and
the feature node.

**"its Noise pin reads '...', and it takes a Data Input directly"**: a Data
Split, a Data Loader or another node stands between the noise recordings and
the **Audio Augmentation**. Connect their **Data Input** to the pin itself. The
same holds for the **Rooms** pin.

**"... which gives the run its clips too"**, **"... holds the same recordings as
'...', the run's clips"**: the pin reads the recordings the model trains on, so
Train clips would hear Validation and Test clips. Add a **Data Input** for a
folder of noises or rooms.

**"... and a room recording (the echo of one short sound) has at most ... s"**:
a file in the rooms' folder is too long to be a room recording. Take it out, or
connect the folder to the **Noise** pin if it holds noises.

**"... comes after '...', and a run takes the silence out of the recordings
before anything else reads them"**, **"... reads the recordings before 'Voice
Activity'"**: a **Voice Activity** has one place, straight after the Data
Loader, and every node that read the Data Loader's recordings reads it
instead. See [Leave the silence out](#leave-the-silence-out).

The same holds for an **Even Out the Level**: these two come first, in the order
you choose.

**"... leaves the shortest recording of '...' without its silence no step"**:
with **Whole clip**, a recording is too short for the named layer once a Voice
Activity took its silence out. Make that layer's kernel, stride or pool
smaller, or lower the node's **Threshold**.

**"the model's were not kept with it: train again"**: Run Test of a **Per
bin** model whose checkpoint has no fitted statistics.

**"... is an Audio Input node, which Data Input replaced"**: the graph file is
from an older Engine. Open it in a text editor and delete that node and its
links, or build the graph again with a **Data Input**.

**"is an Audio Augmentation node from an earlier Engine"**: the node holds
the settings of an older Engine (noise level, time stretch, pitch shift),
which were removed. Open the graph file in a text editor, delete that node
and its links, open the graph and add a new **Audio Augmentation**.

**"needs a filter of ... values"**: the clip's rate and the sample rate
share only a small common divisor (44,100 and 16,001 Hz). Set a usual sample
rate, such as 16,000 Hz.

## Related

- [Remove noise from recordings](remove-noise.md)
- [Split images and audio](../data-studio/split-images-and-audio.md)
- [Data Input formats](../../main-window/data-input-formats.md)
- [Audio nodes](../../reference/nodes/categories/audio.md)
