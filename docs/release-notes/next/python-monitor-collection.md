kind: fixed
area: engine

Free Unused Memory reads the Python collector's streamed object count.
Successful collections, including zero objects, no longer appear as failures
because the completed script has an empty output buffer.
