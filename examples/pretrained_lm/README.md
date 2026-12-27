# A published language model in the Engine

**Guide:** [Import a published language model](../../docs/user-guide/training/import-a-published-language-model.md).

SmolLM2-135M-Instruct is a small chat model: 134,515,008 parameters, a 269 MB
download, Apache 2.0 licence. This example imports it, chats with it and gives
the replies to compare with, so you know that your import is right.

## The files

Download these from the model's page into a folder named
`smollm2-135m-instruct`, outside this repository:

`config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`,
`tokenizer_config.json`

## Import it

1. Choose **File > Open Model File...** and pick `model.safetensors`.
2. Compare the window with this table.
3. Click **Import**.

| Row | Value |
| --- | --- |
| Family | llama |
| Parameters | 134,515,008 |
| Blocks | 30, 576 wide, 9 heads (3 key/value) |
| Vocabulary | 49,152 tokens |
| Chat format | ChatML, with its own system prompt |
| Weights | 272 tensors, BF16, 256.60 MB |

When it is done, **Weights** says *272 of 272 tensors used* and **Quick check**
says *"The capital of France is" continues with " Paris"*.

## Chat with it

Click **Chat with it**. The model's files ask for no sampling, so the panel
starts with **Greedy** decoding, and the same question always gets the same
reply:

| You write | The reply starts with |
| --- | --- |
| `What is a graph?` | A graph is a mathematical object that represents the relationship between two or more sets of data. |

The first 32 tokens are the ones PyTorch gives for the same files, on the CPU
and on CUDA. The model is small: it writes well, and it is often wrong about
facts.

## Without a download

`cyxwiz-engine/tests/computation_truth/fixtures/published_lm_chat` holds a tiny
model with the same five files. Its weights are random, so its replies are
nonsense, but every step of the import works with it. Copy the folder first:
without an open project, the package is written beside the model.

## Fine-tune it

Click **Open its graph** instead. The network is in the Studio, and its **Data
Loader** starts from the published weights.
[How fine-tuning works](../../docs/user-guide/training/fine-tuning.md) says how
much of it to train and how much memory that takes: about 2.2 GB for all of it.

## Another model

The import reads `config.json`, not the name.
[Models the Engine can build](../../docs/user-guide/training/import-a-published-language-model.md#models-the-engine-can-build)
lists what a model needs.
