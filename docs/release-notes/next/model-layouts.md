kind: added
area: training
page: user-guide/training/start-from-pretrained-weights.md

**Model layouts.** How a published model names its weights is a small file now, not part of the program. The Engine comes with a layout for Llama style decoders (Mistral, Qwen2 and SmolLM2 share it), and you can add others in the `model_layouts` folder of your settings folder, including models that keep the query, key and value weights in one entry or store them the other way round.
