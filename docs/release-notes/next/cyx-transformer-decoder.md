kind: added
area: graph-editor
page: tutorials/cyx-transformer-decoder-enwik8.md

New node **Cyx Transformer Decoder** (Attention): one Transformer Decoder block run **Repeat** times in a row (1-64) with one set of weights, shown as an ×N badge on the canvas. **Step Signal** tells the passes apart (none, a learned step embedding, or the input added again before each pass). Repeat 1 computes exactly what a Transformer Decoder computes. It trains, generates text with a key/value cache per pass, saves to `.cyxmodel`, exports to PyTorch, and is in `pycyxwiz` as `TransformerDecoderLayer(..., repeat=, step_signal=)`. A new lesson and the example `examples/cyxgraph/cyx_transformer_enwik8/` train one on enwik8.
