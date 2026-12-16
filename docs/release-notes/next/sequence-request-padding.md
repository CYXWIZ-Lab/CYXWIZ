kind: fixed
area: engine
page: user-guide/deployment/export-a-model.md

The embedded inference server checks visible token IDs as well as the
attention mask for models that read sequence lengths. It reports the row
when padding would silently cut off a later token.
