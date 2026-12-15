kind: fixed
area: engine

The asynchronous command worker now passes its output buffers to the console
without duplicating them during storage and retrieval. Each result is still
delivered once. The transcript and error display work as before.
