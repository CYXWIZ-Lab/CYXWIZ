# CyxWiz examples

This directory contains public sample inputs and integration examples. Examples demonstrate a narrow API or workflow; they are not production configuration, checkpoints, or benchmark claims.

## Layout

- `c_api_example.c` — basic C API lifecycle and tensor operations.
- `cyx/` and `cyx_tests/` — scripting examples and focused script checks.
- `cyxcloud/` — store and fetch files in CyxCloud with the `cyxcloud` CLI and over HTTP (mock data).
- `cyxgraph/` — saved graph examples and contract fixtures. Try the [handwritten digit classifier](cyxgraph/digits_sequence/README.md) to inspect LSTM and attention captures.
- `cyxgraph/branching/` — [graphs that branch](cyxgraph/branching/README.md): residual, Split, two losses, and a text CNN with kernels 3, 4 and 5 side by side.
- `cyxgraph/sql_inputs/` — [add an input to an SQL step](cyxgraph/sql_inputs/README.md): join two made-up tables, then a third by dropping a link on the step's free pin.
- `cyxgraph/speech/` — a [tiny text to speech model](cyxgraph/speech/README.md): train it on made-up recordings, then make it speak. [One real voice](cyxgraph/speech/REAL_VOICE.md) is the full-size model, trained on LJSpeech (a script downloads it).
- `cyxgraph/noise_removal/` — a [small noise removal model](cyxgraph/noise_removal/README.md): train it on spoken digits under made-up noises, then clean a recording it never heard.
- `cyxgraph/speaker_verification/` — [tell people apart by voice](cyxgraph/speaker_verification/README.md): train on Mini LibriSpeech (a script downloads it), then compare two recordings.
- `cyxgraph/matching_pairs/` — [which recording says which text](cyxgraph/matching_pairs/README.md): two encoders learn it on made-up recordings, with a Softmax (CLIP) and a Sigmoid (SigLIP) loss.
- `cyxgraph/pictures_and_texts/` — [which picture a caption describes](cyxgraph/pictures_and_texts/README.md): one table names a picture file and a caption in each row, and a picture encoder and a text encoder learn which belong together.
- `cyxgraph/odd_readings/` — [odd readings without a label](cyxgraph/odd_readings/README.md): a model learns to give back the normal readings of a pump, and the rows it cannot give back are the odd ones.
- `cyxgraph/downloaded_dataset/` — a [graph that reads a downloaded file](cyxgraph/downloaded_dataset/README.md): the project ships without its data, and the Data Input fetches one public file from Hugging Face when you press Download again.
- `cyxgraph/time_to_event/` — [time to an event](cyxgraph/time_to_event/README.md): a network, a Cox model, boosted trees and a blend on made-up rows, and a model exported to score new rows without the Engine.
- `data/` — small redistributable input samples used by examples and the Engine build.
- `python/` and `python_tests/` — Python API examples and parity checks.
- `server-node/` — a server node settings file, a small graph for a first remote training job, and a script that asks the model once the node serves it.
- `plugins/` — plugin host examples.

Build CyxWiz first using the [installation guide](../INSTALL.md). Examples that use optional Python, ONNX, GPU, or plugin features require those capabilities to be enabled and verified in the build.

Run an example from the repository root unless its own README says otherwise. Do not infer production readiness, performance, or complete device placement from an example completing successfully.
