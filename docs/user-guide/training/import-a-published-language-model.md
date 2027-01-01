---
title: Import a published language model
description: Turn a downloaded language model into one .cyxmodel with its tokenizer and chat settings, then chat with it or fine-tune it.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-30
related:
  - fine-tuning.md
  - use-a-published-tokenizer.md
  - start-from-pretrained-weights.md
  - ../evaluation/language-model-generation.md
---

A published language model is a folder of files: the weights, the settings of
its network and its tokenizer. **File > Open Model File...** makes one
`.cyxmodel` package of them. The network is built from the model's own
settings, so you place no nodes by hand.

## Before you start

Download these files from the model's page into one folder:

| File | What it holds | Needed |
| --- | --- | --- |
| `model.safetensors` | The weights | Yes |
| `config.json` | The size and kind of the network | Yes |
| `tokenizer.json` | The vocabulary and its rules | Yes |
| `tokenizer_config.json` | The start, end and padding tokens, and the chat format | For a chat model |
| `chat_template.jinja` | The chat format, when the model has it in its own file | When the page lists it |
| `generation_config.json` | How the model picks its words | Recommended |

## Import it

1. Choose **File > Open Model File...** (**Ctrl+I**) and pick the
   `.safetensors` file.
2. Read what the window found: the family, the parameters, the blocks, the
   vocabulary, the chat format and the weights.
3. In **Save as**, keep the path or type another. The package goes into your
   project's `exports` folder, or beside the model when no project is open.
4. Choose **Context (tokens)**, the longest text the model reads at once. A
   longer context takes more memory in a long chat. **Chat** and **Train** below
   say whether the selected device has enough for either: a chat takes the
   weights and its context, training at least the weights, their gradients and
   the optimizer's values, with the batch on top. They only warn. You can import
   a model for another PC. When the text runtime writes the text, on the CPU, it
   also holds its own copy of the weights and its own room for the text, which
   **Chat** does not count: see
   [What writes the text](../evaluation/language-model-generation.md#what-writes-the-text).
5. Click **Import**. The Engine stays usable while it runs.

When it is done, the window shows the package and a **Quick check**: how the
model continues a short sentence. **Text runtime** says whether the part of the
Engine that writes text faster on the processor *can run this model*. When it
*cannot run this model*, the window says why, and the model's own layers write
its text: you can chat with it and fine-tune it all the same. One reason is
different: when the model gives scores for fewer tokens than its tokenizer has,
the package is saved, but the **LM Generation** panel does not open it. The
device, the memory and the text runtime's own files are looked at later, when
you
[open the model](../evaluation/language-model-generation.md#what-writes-the-text).
Then choose:

- **Chat with it**: the [LM Generation](../evaluation/language-model-generation.md)
  panel opens on the package, with the model's own chat format and decoding.
- **Open its graph**: the network opens in the Studio, for example to freeze
  blocks and [fine-tune](fine-tuning.md). Its **Data Loader** already starts
  from the published weights, so keep the downloaded folder.

The example `examples/pretrained_lm` does this with a small chat model and
gives the replies to compare with.

An import is all or nothing. When one tensor has no place in the network, or
one layer gets no weights, nothing is saved and the window says which.

## Models the Engine can build

The Engine decides by the settings in `config.json`, not by the model's name.
It comes with a layout for Llama style decoders, the types `llama` and
`qwen2`. The network must have:

- weights in one `.safetensors` file;
- plain rotary positions, without `rope_scaling`;
- no sliding window.

When a setting is something the Engine cannot build, the window names the
setting, and **Import** stays off.

## Add another family

A [model layout](start-from-pretrained-weights.md#models-with-other-names) can
also describe the network, so a new family needs a file and no new version of
the Engine. Add these parts to the layout:

```json
{
  "reads": ["my_decoder"],
  "requires": {"rope_scaling": [null]},
  "graph": [
    {"node": "Embedding", "name": "model.embed_tokens", "settings": {
      "num_embeddings": {"config": "vocab_size"},
      "embedding_dim": {"config": "hidden_size"}
    }},
    {"repeat": {"config": "num_hidden_layers"}, "nodes": [
      {"node": "Transformer Decoder", "name": "model.layers.{block}", "settings": {
        "num_heads": {"config": "num_attention_heads"},
        "rope_base": {"config": ["rope_theta", "rope_parameters.rope_theta"], "default": "10000"},
        "ffn_activation": {"config": "hidden_act", "values": {"silu": "silu"}}
      }}
    ]}
  ]
}
```

This is a part of a graph; a whole one also has the data nodes, the output
layer, a loss and an optimizer.

- `reads` lists the `model_type` values the layout is for.
- `requires` lists settings that must have one of these values, or be absent.
  Use it for what the graph cannot express.
- `graph` lists the nodes by their names in the **Nodes** panel. A node follows
  the one before it, or the ones in `from`.
- `{"config": ...}` takes the setting from `config.json`: the first of the
  names that is there. `values` translates it, and `default` is used when it is
  absent.
- `repeat` makes a node once for each block; `{block}` is its number.

Two groups of settings are added to those of `config.json`:

| Name | What it holds |
| --- | --- |
| `generation.*` | The values of `generation_config.json`, such as `generation.temperature` |
| `import.tokenizer`, `import.weights` | The paths of the tokenizer and the weights |
| `import.context_length` | The context you chose |
| `import.chat_format`, `import.system_prompt`, `import.stop_texts` | What the model's chat template says |

## When it goes wrong

| What you see | What to do |
| --- | --- |
| *Weights only (safetensors)* | There is no `config.json` with a `model_type` beside the weights. Download it into the same folder and pick the file again |
| *tokenizer.json is missing.* | Download it into the same folder. The window looks again by itself |
| *The weights are in several files, and this is one of them.* | Save the model as one `.safetensors` file with its own library first |
| *This model is too large for a package.* | Choose a smaller model of the same family, up to about 2.1 billion parameters |
| *No model layout builds a model of the type ...* | Add a layout for the family |
| The chat format is *none, it continues a text* | The model is not a chat model, or its format is not one the Engine knows. Set the template in the **LM Generation** panel |
| The replies are poor | Small models make mistakes. Compare with the model's own page before you blame the import |

## Limits

- The package holds a 16-bit download in 16 bits, with no value changed. Once
  loaded the weights are in Float32 and take twice as much. A package holds at
  most 2,147,483,647 parameters.
- The package opens in CyxWiz 1.0.8 and later. Earlier versions do not have the
  layers these models are built from, so they refuse it. A package lists
  [what it needs](../../concepts/model-formats.md#what-a-package-needs): a
  version from 1.0.8 on that lacks one of those parts names it.
- **Cancel** takes effect between two steps.
- Quantized weights are not read.

## Related

- [How fine-tuning works](fine-tuning.md)
- [Use a published model's tokenizer](use-a-published-tokenizer.md)
- [Start from pretrained weights](start-from-pretrained-weights.md)
- [Chat with or continue text from a language model](../evaluation/language-model-generation.md)
- [Model file formats](../../concepts/model-formats.md)
