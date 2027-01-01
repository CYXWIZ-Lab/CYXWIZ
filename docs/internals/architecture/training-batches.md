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
images, audio, sparse rows, token sequences and sounds beside their texts all arrive as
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

A pin may lead to both (`src/core/input_as_answer.h`). Among named pins it stays an
input, and its loss reads the same part of the batch. In a batch of Data and Labels
the loss's `target_part` is `Data`: `TrainingPassBatches` hands the loss the batch's
own tensor, after Normalize and the one change of layout the model needs, so nothing
is read or copied twice. When every loss reads it, the target's origin is
`TargetOrigin::Input`, no label column is asked for and the batch has no labels.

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

A Picture pin's reader (`src/core/picture_reader.h`) is the Engine's own: the
Engine puts it in the registry at start (`TypesOfData::SetReader`), so a program
without OpenCV refuses the pin at Compile. It finds the different files of the
column once, however their names are written, numbers them in the order of their
names, reads them through the prepared set that a folder of pictures uses
(`PreparedImageSet`), and keeps a 32-bit number a row. Tables and pins that name
the same files so share one set on the disk, and on a graphics card one copy. `PreparedImageRows`
(`src/core/prepared_image_rows.h`) makes the rows of a batch of it, for the folder's
batcher and for the pin alike, so both give the same values for the same rows.
The steps behind the pin are its `PictureSteps` (`LoaderPins`). The fixed ones
are in the prepared set, and the random ones are drawn from the epoch's seed by a
stream of each pin's own. Where the Picture pins of a graph have different random
steps, each step draws from a stream of its own instead (`ReadStepByStep`), so that
a step both have does the same to a row in both.

A Sound pin's reader (`src/core/sound_reader.h`) is the Engine's own as well. It
finds the different files of its column once and decodes each of them once
(`SoundsOfColumn`, over `AudioManifest`), whatever number of rows, columns or
checks ask for them. Its feature node and the steps before it are the pin's
`SoundSteps` (`LoaderPins`). The prepared set (`PreparedAudioSet`) and the reader
of it (`PreparedAudioReader`) are those of a set of recordings, so both give the
same values for the same files. The values are made and scaled on the device
(`WriteOnDevice`).

A Number list that counts something in a sound (`counted_in` of its column) is read
by `src/core/counted_list_reader.h`. It names the Sound pin in `Reads()`, so that
pin is prepared first, and fits each row's numbers to the steps of its sound. The
parts `pitch` and `voiced` of a Pitch node have no pin: the sound's reader makes
their readers (`PartReader::MakePart`).

A type can also check the cells of its columns (`TypeOfData::check`,
`src/core/column_checks.h`): what the Data Input shows after Apply
(`CheckColumns`) comes from there, for a plugin's type too.

`BatchField::items` holds which pictures a batch's rows have, for a loss that
compares rows by item.

Compile reads the rows once to know the sizes (`PinFormatsOf`), and the run
checks the same things again before its first batch: an Embedding with fewer rows
than there are ids, a target wider than the model's output, two pins read step by
step beside each other whose rows do not agree.

Compile runs on the screen's thread, so it opens no file that a cell names and
waits for no one who does. It takes what is known of the files
(`KnownSoundsOfColumn`): the check after Apply or an earlier run has read them, and
the rows that a Row Filter left are known from the table they came from. When
nobody has read them yet, the reader says so (`PartReader::Known`), Compile adds an
Info issue on the Data Input, and the shapes are those of 10 seconds of sound until
the run reads the files on its worker. The run then refuses what Compile would have refused, and
writes the rate and the lengths it found into its own record (`IBatcher::TellRun`).

## The fields of a table of recordings

A table that names recordings, what is said in them, who speaks and how long each
character lasts has nothing of its own: its order, filling up, resume and prefetch
are those of any other pins. The fields of its four types of data are:

| Field | Values | Lengths |
| --- | --- | --- |
| Text | `Int64 [rows, longest text]`: character ids from the vocabulary fitted on the Train rows, `0` (`[PAD]`) after each row's text, `1` (`[UNK]`) for a character the vocabulary lacks | characters per row |
| Category | `Int64 [rows]`: the value's number among the Train rows' values | none |
| Sound | `Float32 [rows, longest frames, bins]`: the recording's features, scaled when Normalize is on, `0` after each row's frames | frames per row |
| Number list, counted in the sound | `Int32 [rows, longest text]`: Mel frames per character, fitted to the recording's frames, `0` after each row's text | the text's lengths |

The fields have the pins' names; code finds one by its type (`FieldOfType`), never by
its name. An unwired pin has no field in the batch.

Compile binds each wired pin on the Data Loader the run batches by, the first one
the Data Input reaches (`TrainingConfiguration::field_node_id`):
`CompileFieldBinding` in `graph_compiler.cpp` says for each whether it is an input
of the model or a loss's target. A
configuration with fields always builds a `GraphExecutableModel`
(`RunsOnGraphRuntime`), and its plan has no data pin. `ResolveRun` takes the table's
recipe for it (`src/core/training_recipe.h`), whose one batcher serves the Train,
Validation and Test parts by phase.

What is learned from the Train rows is a fitted step under its pin's name: the
characters of a text (`kTextCharacters`), the values of a category
(`kCategoryValues`). The per-bin statistics of a sound carry the name of the
Normalize node, as they do for clips. The executor keeps them in
`TrainingConfiguration::fitted_steps` and in every checkpoint's preparation; a
resume and Run Test give them back with `may_fit` false. A wired Category pin
refuses Validation or Test rows whose value no Train row has.

With `AudioPreprocessingConfig::pitch` set the batch has two more fields on
the sound's frames, `pitch` and `voiced`. The recordings' pitch in Hz is a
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

Layers over height and width run on `[height, width, channels, rows]`, and a batch
holds `[rows, height, width, channels]`. `MarkPictureNodes`
(`src/core/spatial_sequential_head.h`) marks the plan's nodes that run on
pictures and the edges where rows become pictures. The model turns a pin once in
a forward, for all who read it. The step that ends the pictures (Flatten, a
global pool) turns them back, and so does a loss that compares them with a pin of
pictures. A `dim` of Concatenate and Split always counts
the axes of `[rows, height, width, channels]`: 3 is the channels.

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
serve the three parts by phase: images, audio, named pins and token sequences. Validation and Test are read once, in file order, in batches of
`validation_batch_size` rows (`HeldOutOrder`). `LoaderRowOrder` reads the
settings from a `TrainingConfiguration`.

A table's batchers serve one part each. The builders in
`training_batcher_setup.cpp` and `sparse_training_batcher_setup.cpp` hand each
one its settings through `SetLoader`, after its split and its role transform:
the class a row counts as is the one the run learns. `table_row_facts.h` reads
the classes and the weights out of a table's columns; the weights of named pins
come from it too, their classes from the pin that holds them.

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
| A table whose cells name pictures gives the batches of the folder's batcher bit for bit: random steps, parts, resume; the same files in another order or by other names; files of every kind, missing or damaged; two runs at once | `test_picture_reader` |
| A table whose cells name sounds gives the batches of a set of those sounds bit for bit; two Sound pins, numbers counted in a sound, pitch, names without extension, files that are missing | `test_sound_reader` |
| The batches of six speech sets, as recorded before their sounds were read by a pin | `test_sound_batches_recorded` |
| What each type finds in the cells of its columns | `test_column_check` |
| Picture steps behind a pin, layers over height and width beside other pins, gradients against finite differences, no file asked for at Compile | `test_picture_pins` |
| A pin that is the model's input and its answer: compile, train, resume, test, a model that hands a picture on has no error, two pins of one column | `test_input_as_answer` |
| A graph's pins are what trains, resumes and is tested; a list of Data and Labels trains the same weights as none | `test_pins_training` |
| A one-input audio batch has no fields | `test_audio_training` |
| Audio skips by place and draws by epoch and row | `test_audio_clip_policy` |
| Sounds beside their texts, speakers and durations against their rows on their own | `test_sounds_beside_texts` |
| Every speech batch against Python reading the same file, with and without drop-last | `test_paired_speech_source` |
| Each pin bound at Compile, and each refusal by its words | `test_graph_compiler_paired` |
| A resumed run serves the straight run's rows and every field's values | `test_oracle_data` (replay) |

See [The parity oracle](../parity-oracle.md) for how the Python fixtures
are made and [Tests and checks](../testing.md) for running them.
