---
title: Training batches and the batcher contract
description: What a training batch carries (one input, or named fields with their own lengths), how a batcher orders, ends and resumes an epoch, and where each rule is tested.
type: explanation
area: internals
audience: contributor
status: experimental
since: 1.0.8
owner: internals
last_reviewed: 2026-12-16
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

## The paired speech fields

`SpeechBatcher` (`src/core/speech_batcher.h`) is the batcher with fields.
Each batch holds, in this order:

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
- **`SkipBatches(n)`** passes over the next `n` batches when a run resumes
  inside an epoch. The default reads and discards them, so their draws are
  used up exactly as in the uninterrupted epoch. A batcher whose draws are
  keyed only by the epoch and the row (the audio batchers) moves its cursor
  instead and reads nothing.

## Uploads

A batcher uploads each batch tensor through `HostBatchTensor`
(`src/core/batch_uploads.h`), named after the batcher, so the training trace
counts every host-to-device upload by batcher and purpose. The parity
oracle's copy budget reads those counts.

## The prefetch queue

`PrefetchBatcher` fills a queue of batches from a source batcher on a
worker thread. It moves each batch whole, so `fields`, `row_ids`,
`lengths` and `last` arrive as the source made them.

## Where it is tested

| Rule | Test |
| --- | --- |
| Fields survive the prefetch queue; `FindField` finds by name | `test_prefetch_batcher_forwarding` |
| A one-input audio batch has no fields | `test_audio_training` |
| Audio skips by place and draws by epoch and row | `test_audio_clip_policy` |
| Each speech field against its rows on their own | `test_speech_batcher` |
| Every speech batch against Python reading the same file, with and without drop-last | `test_paired_speech_source` |
| Each pin bound at Compile, and each refusal by its words | `test_graph_compiler_paired` |
| A resumed run serves the straight run's rows and every field's values | `test_oracle_data` (replay) |

See [The parity oracle](../parity-oracle.md) for how the Python fixtures
are made and [Tests and checks](../testing.md) for running them.
