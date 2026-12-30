kind: fixed
area: deployment
page: user-guide/deployment/serve-a-model.md

**Model Serving answers for image models.** A model that begins with a convolution now gets pictures as it got them in training. Send them nested as height, width and channels, as one row for each picture, or as a flat list with its `shape`, which counts now. Numbers in a wrong shape are refused with what the model takes. The page now describes `/v1/predict`, `/v1/embeddings` and `/v1/pair-score` with their fields.
