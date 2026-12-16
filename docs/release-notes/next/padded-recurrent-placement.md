kind: changed
area: engine
page: concepts/expected-compute-path.md

The compile report and run record now explain why recurrent layers
reading padded rows use ArrayFire on the selected GPU. The Engine
determines which layers read lengths once per placement plan.
