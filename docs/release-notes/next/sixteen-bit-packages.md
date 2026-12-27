kind: improved
area: deployment
page: concepts/model-formats.md

**Imported models take half the disk space.** A `.cyxmodel` whose weights all fit 16 bits exactly, as a published language model's do, is stored in 16 bits. No value changes. Older versions cannot open these packages; a model you trained is stored as before.
