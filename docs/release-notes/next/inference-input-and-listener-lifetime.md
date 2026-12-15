kind: fixed
area: inference

Numeric inference input now validates nonempty rows, numeric Float32 values, and an explicit shape's element count before constructing a tensor. Invalid input produces an actionable error. The legacy endpoint keeps its existing flattened shape when no shape is supplied.

Both embedded HTTP servers wait for listener readiness and release failed listener threads. A failed bind can be retried, and stopping or destroying the server joins any remaining listener. Legacy server status callbacks run on the calling thread.
