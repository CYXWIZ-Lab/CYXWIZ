kind: changed
area: training
page: usage/node_dialogs.md

Compiling a graph now checks the loss against the last activation before it, as PyTorch expects each loss's input. A Sigmoid before **BCE with Logits** is left out of the trained model, as a Softmax before Cross Entropy already was: before, it trained a double sigmoid and called every row class 1, so such graphs now give other (correct) results. Raw scores into **BCE Loss**, anything but Softmax then Tensor Log into **NLL Loss**, and a Softmax over one output are refused with the fix; a Sigmoid before Cross Entropy and raw scores into Soft Dice, Tversky or Jaccard are warned. The compile report names the left-out Softmax or Sigmoid on its node (before, only the log said it). Only the last activation is left out: a Softmax inside the model now stays (before, every Softmax was dropped when the loss was Cross Entropy). NLL Loss now needs at least two outputs and the Output node's class count, as Cross Entropy does.
