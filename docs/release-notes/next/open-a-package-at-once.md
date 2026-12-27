kind: improved
area: deployment
page: concepts/model-formats.md

**Model packages open faster.** Showing what a `.cyxmodel` holds, opening its graph and reading its tokenizer no longer read its weights. The weights are still checked for damage when the model is loaded and after an export.
