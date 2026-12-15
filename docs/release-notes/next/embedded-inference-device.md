kind: fixed
area: inference

Embedded inference keeps the model and its metadata fixed until the server
stops. Prediction, embedding, pair scoring and text generation requests now
activate the model's ArrayFire device before preparing tensors. If that
device is unavailable, the request returns HTTP 503 with
`model_device_unavailable`. Stop the server and reload the package on an
available device.
