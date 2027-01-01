kind: changed
area: evaluation
page: user-guide/evaluation/language-model-generation.md

**Replies on the CPU are faster.** A language model opened from a package or a training checkpoint on the CPU is now run by a text runtime made only for writing text, in the **LM Generation** panel and on the embedded inference server. With a 135-million-parameter model on a 6-core processor, a 938-token prompt is read at about 740 tokens a second (108 before) and a reply is written at about 30 tokens a second (8 before). The runtime keeps its own copy of the weights. **Details** and the server's card say what writes the text, how much memory the runtime holds, and, when the model's own layers write it, why and what to do. Importing a published language model says whether the text runtime can run it.
