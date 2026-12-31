---
title: Training batches and the batcher contract
description: What a training batch carries (one input, or named fields with their own lengths), how a batcher orders, ends and resumes an epoch, and where each rule is tested.
type: explanation
area: internals
audience: contributor
status: experimental
since: 1.0.8
owner: internals
last_reviewed: 2026-12-31
related:
  - overview.md
  - threading.md
  - ../parity-oracle.md
  - ../testing.md
---

Every training run reads its data through one interface, `IBatcher`
(`cyxwiz-engine/src/core/dataset_batcher.h`), and one batch type, `Batch`.
The training executor never branches on the kind of data: tabular rows,
images, audio, sparse rows, token sequences and paired speech all arrive as
a `Batch`. This page explains what a batch holds and the rules every
batcher follows, so a new batcher fits the run, the prefetch queue, the
checkpoint and the tests.

## What a batch holds

A batch has one of two forms.

**One input.** Most sources have one model input. Its values are in `data`,
its targets in `labels`, and its padding, when it has any, in `lengths`.
`fields` is empty.

**Named fields.** A source with several parts puts each part in `fields`
and leaves `data`, `labels` and `lengths` empty. A `BatchField` has a
`name`, its `values` and, when padded, its own `lengths`. Which field a
graph reads as a model input and which as a target belongs to the graph,
not to the batcher. Use `HasFields()` to tell the forms apart and
`FindField(name)` to read a field; it returns null for a name the batch
does not have.

Both forms share these members:

| Member | Meaning |
| --- | --- |
| `size` | The rows in this batch. The last batch of a pass can be smaller than the batch size. `IsValid()` is `size > 0`. |
| `row_ids` | The dataset row of each batch row, in batch order. Every training batcher fills it; a test run keeps it so results join back to the data. |
| `last` | Set by the batcher on the final batch of the pass, so a wrapper that queues batches passes it on unchanged. |

## Padding and lengths

A padded tensor is batch first, `[rows, steps, ...]`, padded at the end to
the batch's longest row. Its lengths are `Int32 [rows]`: each row's real
steps along axis 1. Padding values are `0` unless the batch kind says
otherwise (token labels use the run's ignore index). An empty `lengths`
means the tensor is not padded.

Each field carries its own lengths, because its parts are counted in
different units: a transcript in characters, a recording in frames.

## The pins of a Data Loader

A Data Loader saves its pins as a list (`pins`, `src/core/data_parts.h`): each
has a name, a type of data and the columns it reads. Compile reads the list
(`ReadSavedPins` and `CompilePins`, `src/core/pins_compile.h`) in one of two
ways:

- **Data and Labels.** One wired pin with number columns in the table's order,
  and the label's pin or none. The graph compiles as one without a list, the
  columns no pin reads join `excluded_feature_columns`, and the table batchers
  read it, which keep the columns on the device. A folder of files with its
  classes stays with its own batcher too.
- **Named pins.** Every other list. Each pin is an entry of
  `TrainingConfiguration::fields`, at the pin's position, with its type, its
  shape for one row and whether its rows are filled up; the list itself is in
  `TrainingConfiguration::loader_pins`.

What a pin is for is where its wire leads (`ReachOfPin`): into the model it is an
input, into a loss it is that loss's target. The label's pin has no type of its
own: it holds class numbers (`Int32`, the run's `LabelPolicy`) when its losses
learn classes, else numbers (`ReadsLabel`, `src/core/run_pins.h`).

`PinsBatcher` (`src/core/pins_batcher.h`) makes the batches: one `PartReader`
a wired pin (`src/core/part_reader.h`), all over the rows of one
`SplitRowOrder`. Rows of one size are stacked; rows with steps are filled up to
the batch's longest, with their lengths beside. It knows no type of data and no
use of a part, so a type a plugin registers with a reader trains without another
change. An unwired pin has no reader, and its columns are not read, not even for
empty cells.

What a pin learns from the Train rows (the values of a category, the characters
of a text) is a fitted step under the pin's name, kept with every checkpoint and
given back through `PrepareFittedSteps`.

Compile reads the rows once to know the sizes (`PinFormatsOf`), and the run
checks the same things again before its first batch: an Embedding with fewer rows
than there are ids, a target wider than the model's output, two pins read step by
step beside each other whose rows do not agree.

## The paired speech fields

Recordings with their texts are read by `SpeechBatcher`
(`src/core/speech_batcher.h`). Each batch holds, in this order:

| Field | Values | Lengths |
| --- | --- | --- |
| `text` | `Int64 [rows, longest text]`: character ids from the vocabulary fitted on the Train rows, `0` (`[PAD]`) after each row's text, `1` (`[UNK]`) for a character the vocabulary lacks | characters per row |
| `speaker` | `Int64 [rows]`: the speaker's number in the map fitted on the Train rows, `-1` for a speaker with no Train rows; only with a speaker column | none |
| `durations` | `Int32 [rows, longest text]`: Mel frames per character, fitted to the recording's frames, `0` after each row's text; only when durations come from a column | the text's lengths |
| `audio` | `Float32 [rows, longest frames, bins]`: the recording's features, scaled when Normalize is on, `0` after each row's frames | frames per row |

The fitted parts (the vocabulary, the speaker map, the per-bin statistics)
are fitted on the Train rows only. A resumed run or a later test hands them
back through `PrepareFittedSteps`, so it reads the same ids.

Compile binds each field to the pin of the same name on the Data Loader
the run batches by, the first one the paired Data Input reaches
(`TrainingConfiguration::field_node_id`; its pins are built from the saved
`batch_parts` by `BuildDataLoaderOutputs` in `graph_node_factory.cpp`).
The fields are `TrainingConfiguration::fields` and
`CompiledGraphPlan::field_pins`, in pin order (text, speaker, audio,
durations), each an input of the model, the loss's target or unwired (`CompileFieldBinding` in `graph_compiler.cpp`). A
configuration with fields always builds a `GraphExecutableModel`
(`RunsOnGraphRuntime`), and its plan has no data pin. `ResolveRun` takes
the host's media recipe for it: in the Engine the speech recipe
(`AudioTrainingRecipe` for a paired entry, `media_training_recipe.cpp`),
whose one `SpeechBatcher` (`MakeSpeechTrainingBatcher`) serves the Train,
Validation and Test parts by phase. A host without one (the headless job)
gets a recipe that names the set, never a table read in its place. The
batcher's `PrepareFittedSteps` fits the character vocabulary and the
speaker map on the Train rows (`kTextCharacters`, `kSpeakerMap`), which the
executor keeps in `TrainingConfiguration::fitted_steps` and every
checkpoint's preparation; a resume and Run Test give them back with
`may_fit` false. With the speaker pin wired it refuses Validation or Test
speakers the map lacks, in Compile's words (`UnseenSpeakersRefusal`).

With `AudioPreprocessingConfig::pitch` set the batcher adds two fields on
the audio's frames, `pitch` and `voiced`. The recordings' pitch in Hz is a
prepared audio set of its own (`PitchFeatureOf`, one value a frame, 0 where
unvoiced), so the Mel's set and its key stay as they are. Its scale, the
mean and std of ln Hz over the voiced frames of the Train rows for each
speaker or the whole set, is a fitted step like the others
(`kAudioPitchStatistics`, `pitch_statistics.h`; fitted in
`pitch_statistics_fit.h`).

A graph with several losses has a head per loss in its plan
(`CompiledGraphPlan::heads`, in node id order, one per entry of
`TrainingConfiguration::losses`). The `GraphExecutableModel` makes every
head's prediction in one forward (the forward returns the first;
`Prediction(i)` gives head `i`'s) and takes one gradient per head in one
backward (`BackwardHeads`): each seeds the pin its prediction leaves by, and
the reverse walk sums what reaches a node from its consumers, so a layer the
heads share runs its backward once. A model of one loss has one head, and
`BackwardHeads({g})` is `Backward(g)`.

## An epoch

A batcher serves one part at a time (`SetPhase`: Train, Validation or
Test). The rules for a pass:

- **`BeginEpoch(seed)`** starts a Train epoch whose order, and anything it
  draws (shuffle, class balancing, augmentation), is a function of `seed`
  alone. It returns true when that holds, so a run resumed at that epoch
  replays it. The default cannot promise this and returns false.
- **`Reset()`** starts an evaluation pass. Validation and Test rows come
  in a fixed order, so their metrics repeat from epoch to epoch.
- **`GetNextBatch()`** returns batches until the pass ends, then an
  invalid batch. `IsEpochComplete()` becomes true once the last batch has
  been served, and that batch has `last` set.
- **Drop-last** (`SetDropLast`) leaves a short final Train batch out. The
  batch before it is then the last, and `GetNumBatches()` counts one
  fewer. Validation and Test keep every row.
- **`GetNumBatches()`** is known once the pass has begun and holds until it
  ends. When batches are counted by length it can differ from epoch to epoch.
  The optimizer's learning rate schedule is laid by the run's first epoch; a
  run that takes more steps keeps its last rate.
- **`SkipBatches(n)`** passes over the next `n` batches when a run resumes
  inside an epoch. The default reads and discards them, so their draws are
  used up exactly as in the uninterrupted epoch. A batcher whose draws are
  keyed only by the epoch and the row (the audio batchers) moves its cursor
  instead and reads nothing.

## Which rows make which batch

`RowOrder` (`src/core/row_order.h`) applies the Data Loader's settings to row
numbers. It knows nothing of the data, holds no device array and reads no file.
Its owner gives it the rows of a part and, by row number, what the settings
need: classes, lengths, weights (`RowFacts`). It works in this order, each step
off unless its setting is on:

1. the rows used (a share, or one batch, which takes no row of weight 0), fixed
   by the loader's seed;
2. how often each comes: class balancing, or the weight column;
3. the shuffle;
4. rows of about one length together: pools of 50 batches (two pools in a set
   of fewer than 100) sorted by length, then the batches shuffled;
5. in place of steps 2 to 4, so many rows of each class in every batch;
6. the batches: so many rows each, or as many as fit a length. Sorted rows are
   cut by length from another place each epoch, or the short batch at the end,
   which **Drop last** leaves out, would always hold the longest or the shortest;
7. so many batches an epoch, going round the rows again in a new order when
   they run out;
8. each row's views, one beside the other.

An epoch is a function of its seed. `Batch(b)` is a view of 32-bit row numbers;
after the first epoch neither an epoch nor a batch allocates memory.

`SplitRowOrder` (`src/core/split_row_order.h`) puts it in the batchers that
serve the three parts by phase: images, audio, paired speech, named pins
and token sequences. Validation and Test are read once, in file order, in batches of
`validation_batch_size` rows (`HeldOutOrder`). `LoaderRowOrder` reads the
settings from a `TrainingConfiguration`.

A table's batchers serve one part each. The builders in
`training_batcher_setup.cpp` and `sparse_training_batcher_setup.cpp` hand each
one its settings through `SetLoader`, after its split and its role transform:
the class a row counts as is the one the run learns. `table_row_facts.h` reads
the classes and the weights out of a table's columns.

A table on disk is not read whole, so `ParquetArrowBatcher` orders its rows
itself: the row groups are shuffled, and then the rows inside a window of them.
It takes from `RowOrder` what does not need the rows' values: which rows a share
or one batch keeps (`ChooseUsedRows`), so a table uses the same rows on disk as
in memory. The kept rows stay in memory when they fit in a quarter of the data
budget. Weights are read once for their sum, a row group at a time; an epoch then
deals its draws over the row groups in proportion, and each window draws its
rows. `ParquetSequenceBatcher` works the same way on token windows, with a
`SequenceBatcher` for the rows inside a window.

A batcher that keys its random draws by the epoch and the row (audio) asks for
`DrawKey(i)`: the row's number, or, where a row can come twice in an epoch, a
number no other place in it has. `row_ids` always hold the row's own number, so
a loss can tell which rows of a batch are the same item.

## Uploads

A batcher uploads each batch tensor through `HostBatchTensor`
(`src/core/batch_uploads.h`), named after the batcher, so the training trace
counts every host-to-device upload by batcher and purpose. The parity
oracle's copy budget reads those counts.

## The prefetch queue

`PrefetchBatcher` fills a queue of batches from a source batcher on a
worker thread. It moves each batch whole, so `fields`, `row_ids`,
`lengths` and `last` arrive as the source made them. A change of phase, a new
epoch or a skip stops the worker first; the batches it had made are dropped.

A media recipe (`media_training_recipe.cpp`) puts one around each of its sets
when the run has a queue length (Prefetch above 0). The Train, Validation and
Test roles of a set share that one wrapper, since they share the batcher. An
image batcher then works a batch out when it is made (`SetReadAhead`);
otherwise its device arrays would only be computed when the model reads them.

The batches in the queue hold device memory beside the one trained on. The
memory estimate counts their inputs (`ModelMemoryEstimate::batches_ahead`), and
a try of a batch size holds the room of as many (`RepeatedBatch`).

## Where it is tested

| Rule | Test |
| --- | --- |
| Fields survive the prefetch queue; `FindField` finds by name | `test_prefetch_batcher_forwarding` |
| Which rows make which batch: every loader setting, resume, no allocation; balancing as recorded from a table | `test_row_order` |
| Tables in memory, on disk and sparse, token sequences, time series: rows as recorded before the settings, and each setting or its refusal | `test_table_loader` |
| Images, audio and speech: rows and draws as recorded before the settings, views, lengths, batches made ahead bit for bit | `test_media_loader` |
| A batch of pins: a part a pin, order, resume, refusals, a type registered by the test | `test_pins_batcher` |
| A graph's pins are what trains, resumes and is tested; a list of Data and Labels trains the same weights as none | `test_pins_training` |
| A one-input audio batch has no fields | `test_audio_training` |
| Audio skips by place and draws by epoch and row | `test_audio_clip_policy` |
| Each speech field against its rows on their own | `test_speech_batcher` |
| Every speech batch against Python reading the same file, with and without drop-last | `test_paired_speech_source` |
| Each pin bound at Compile, and each refusal by its words | `test_graph_compiler_paired` |
| A resumed run serves the straight run's rows and every field's values | `test_oracle_data` (replay) |

See [The parity oracle](../parity-oracle.md) for how the Python fixtures
are made and [Tests and checks](../testing.md) for running them.
