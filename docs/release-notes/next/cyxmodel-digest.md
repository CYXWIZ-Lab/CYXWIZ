kind: fixed
area: engine

The Engine now computes each binary archive checksum directly from the
asset name and data without copying the entire asset into a temporary
string. Existing CYXW v3 files use the same checksum and need no conversion.
