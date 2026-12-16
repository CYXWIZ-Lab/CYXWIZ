kind: fixed
area: engine
page: user-guide/deployment/export-a-model.md

Sequence predictions now count lengths by input row and decode tags
using the observed output layout. The embedded server keeps raw scores
in model order and no longer transposes whole score tensors.
