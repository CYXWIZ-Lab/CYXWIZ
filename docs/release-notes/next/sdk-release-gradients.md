kind: added
area: extending
page: reference/graph-spec/node-contract.md

`cyxwiz::Module` has a new virtual function, `ReleaseGradients()`: the module lets go of the gradients of its last `Backward`, and its next `Backward` makes them anew. The Engine calls it on a model that trains in parts on several machines, where a batch travels in pieces: each layer's gradients are added to one sum right after the layer's backward pass and then released, so that the model's gradients are never held twice. Every built-in module does it. The default does nothing, which is correct and only takes more memory; a module of your own that keeps its gradients implements it in one line (`grad_a_ = Tensor();`), and a Python module that stores them with `set_gradient` needs nothing. `SequentialModel::BackwardGivingGradients` runs such a backward pass. The new function changes the layout of a type that a plugin shares with the Engine, so every C++ plugin must be rebuilt against this SDK.
