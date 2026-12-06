"""Writes cyx_transformer_enwik8.cyxgraph: a character-level enwik8 model built
around the Cyx Transformer Decoder.

  Data Input (data/enwik8.zip as a Text file: the first --chars characters
  cut into rows of about 2,000) -> Tokenizer (characters, causal windows)
  -> Data Split 90/5/5 -> Data Loader -> Embedding
  -> Transformer Decoder -> Cyx Transformer Decoder (Repeat 4, step embedding)
  -> Transformer Decoder
  -> LayerNorm -> per-position logits -> Causal LM output -> cross entropy -> AdamW

3 distinct blocks run as 6 block passes. Every block: pre-norm RMSNorm,
SwiGLU, RoPE, QK-norm, no biases. --layout cyx-stack puts --cyx-nodes Cyx
nodes in a row instead (Repeat --repeat each).

The committed graph is this script's output with its defaults; run it again
to change a setting.

  py -3.12 -I make_graph.py [--epochs 2] [--width 192] [--repeat 4] [--layout entry-exit|cyx-stack]

The baselines beside it, ordinary Transformer Decoder nodes with everything
else the same:

  py -3.12 -I make_graph.py --layout plain --blocks 6 --out plain_decoder_6.cyxgraph
  py -3.12 -I make_graph.py --layout plain --blocks 3 --out plain_decoder_3.cyxgraph
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--corpus", type=Path, default=HERE / "data" / "enwik8.zip",
                    help="enwik8.zip as downloaded, or the unzipped enwik8")
parser.add_argument("--chars", type=int, default=5_000_000, help="characters used from the start of enwik8; 0 = all")
parser.add_argument("--doc-chars", type=int, default=2000, help="characters per row (document)")
parser.add_argument("--out", type=Path, default=HERE / "cyx_transformer_enwik8.cyxgraph")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--context", type=int, default=128)
parser.add_argument("--width", type=int, default=192)
parser.add_argument("--heads", type=int, default=4)
parser.add_argument("--layout", choices=["entry-exit", "cyx-stack", "plain"], default="entry-exit",
                    help="plain: --blocks ordinary Transformer Decoder nodes, the baseline to compare with")
parser.add_argument("--cyx-nodes", type=int, default=3, help="Cyx nodes in the cyx-stack layout")
parser.add_argument("--blocks", type=int, default=6, help="Transformer Decoder nodes in the plain layout")
parser.add_argument("--repeat", type=int, default=None,
                    help="passes per Cyx node (default: 4 for entry-exit, 2 for cyx-stack; both are 6 block passes)")
parser.add_argument("--step-signal", choices=["step_embedding", "input_injection", "none"], default="step_embedding")
parser.add_argument("--vocab", type=int, default=256, help="vocabulary cap: 4 special tokens + the most frequent characters")
args = parser.parse_args()
if args.repeat is None:
    args.repeat = 4 if args.layout == "entry-exit" else 2
# Each layout keeps its checkpoints apart, so a baseline never overwrites the Cyx model.
run_name = f"plain_decoder_{args.blocks}" if args.layout == "plain" else "cyx_transformer_enwik8"

# A path inside the repository is written relative to it, as the other
# examples do; the Engine finds it from the graph's folder.
corpus = args.corpus.resolve()
corpus_path = corpus.relative_to(REPO).as_posix() if corpus.is_relative_to(REPO) else corpus.as_posix()

# NodeType numbers as saved in .cyxgraph files (graph_model.h).
DATA_INPUT, TOKENIZER, SPLIT, LOADER = 157, 135, 106, 104
EMBEDDING, DECODER, CYX_DECODER, LAYER_NORM, PER_POSITION = 21, 27, 386, 11, 20
OUTPUT, CROSS_ENTROPY, ADAMW = 71, 73, 82

ffn = int(math.ceil(8 * args.width / 3 / 8) * 8)  # SwiGLU width: about 8/3 of the model width
block = {
    "d_model": str(args.width), "num_heads": str(args.heads), "dim_feedforward": str(ffn),
    "dropout": "0.1", "ffn_dropout": "0.0", "norm_first": "true", "architecture_preset": "custom",
    "norm_type": "rms_norm", "norm_eps": "0.00001", "ffn_type": "gated", "ffn_activation": "silu",
    "ffn_bias": "false", "position_encoding": "rope", "rope_base": "10000", "attention_bias": "false",
    "qk_norm": "true",
}
looped = dict(block, repeat=str(args.repeat), step_signal=args.step_signal)

nodes = [
    # A Text file (TOFIX248): the Engine reads the ZIP's one file and cuts it
    # into document_id, split, text rows, each ending at a line end.
    (1, DATA_INPUT, 0, "enwik8 corpus", {
        "configured": "true", "dataset_name": "enwik8", "file_category": "text",
        "file_path": corpus_path, "file_type": "txt", "source_type": "file",
        "archive_member": "enwik8" if corpus.suffix.lower() == ".zip" else "",
        "text_max_chars": str(args.chars), "text_piece_chars": str(args.doc_chars),
        "text_split_label": "train", "text_invalid_utf8": "stop",
        "text_column": "text", "text_label_column": "", "text_layout": "0", "token_column": "token_ids",
        "sentence_id_column": "document_id"}),
    (2, TOKENIZER, 22, "Characters (causal windows)", {
        "tokenizer_type": "2", "text_col": "text", "output_mode": "causal_windows",
        "document_id_col": "document_id", "split_col": "split", "label_col": "",
        "max_length": str(args.context), "lowercase": "false", "min_word_freq": "1",
        "max_vocab_size": str(args.vocab), "vocab_build_if_missing": "false", "vocab_file": ""}),
    (3, SPLIT, 21, "Split 90/5/5", {
        "seed": "42", "shuffle": "true", "stratified": "false",
        "train_ratio": "0.9", "val_ratio": "0.05", "test_ratio": "0.05"}),
    (4, LOADER, 21, "Causal LM loader", {
        "batch_size": str(args.batch), "epochs": str(args.epochs), "shuffle": "true", "seed": "42",
        "drop_last": "false", "num_workers": "0", "grad_accum_steps": "1", "log_interval": "50",
        "validation_freq": "1", "early_stopping_patience": "5", "save_best_checkpoint": "true",
        "checkpoint_dir": f"checkpoints/{run_name}", "create_causal_lm_targets": "true",
        "max_sequence_length": str(args.context), "sentence_id_column": "document_id",
        # Generation previews: the untrained model, then after every epoch.
        # Prompt + new characters stay inside the context.
        "generation_preview_enabled": "true", "generation_preview_mode": "continuation",
        "generation_preview_max_new_tokens": str(min(100, args.context - 28)),
        "generation_preview_decoding": "sampling", "generation_preview_temperature": "0.8",
        "generation_preview_top_k": "40", "generation_preview_top_p": "1", "generation_preview_seed": "7",
        "generation_preview_every": "1", "generation_preview_every_unit": "epochs",
        "generation_preview_baseline": "true", "generation_preview_after_last": "true",
        "generation_preview_weights": "current",
        "generation_preview_prompt_set": json.dumps(
            [{"text": "  <page>\n    <title>"}, {"text": "The history of the"}, {"text": "[[Category:"}])}),
    (5, EMBEDDING, 6, f"Character embedding {args.vocab}x{args.width}", {
        "num_embeddings": str(args.vocab), "embedding_dim": str(args.width), "padding_idx": "0"}),
]
# The model blocks. Each Cyx node has its own weights and its own step embedding.
if args.layout == "entry-exit":
    blocks = [(DECODER, "Entry block", dict(block)),
              (CYX_DECODER, f"Cyx loop x{args.repeat} ({args.step_signal})", looped),
              (DECODER, "Exit block", dict(block))]
elif args.layout == "plain":
    blocks = [(DECODER, f"Block {k}", dict(block)) for k in range(1, args.blocks + 1)]
else:
    blocks = [(CYX_DECODER, f"Cyx {k} x{args.repeat} ({args.step_signal})", dict(looped))
              for k in range(1, args.cyx_nodes + 1)]
nodes += [(6 + k, t, 10, n, p) for k, (t, n, p) in enumerate(blocks)]
first_head = 6 + len(blocks)
loss_id = first_head + 3
nodes += [
    (first_head, LAYER_NORM, 7, "Final norm", {"normalized_shape": "", "eps": "1e-5", "elementwise_affine": "true"}),
    (first_head + 1, PER_POSITION, 11, f"Character logits {args.vocab}", {"units": str(args.vocab), "use_bias": "true"}),
    (first_head + 2, OUTPUT, 15, "Causal LM output", {
        "model_task": "causal_lm", "num_classes": str(args.vocab), "vocab_size": str(args.vocab),
        "target_mode": "shifted_next_token", "ignore_index": "-100"}),
    (loss_id, CROSS_ENTROPY, 15, "Next-character cross entropy", {
        "ignore_index": "-100", "label_smoothing": "0.0", "reduction": "mean"}),
    (loss_id + 1, ADAMW, 15, "AdamW", {
        "learning_rate": "0.001", "beta1": "0.9", "beta2": "0.95", "epsilon": "1e-8", "weight_decay": "0.1",
        "lr_schedule": "warmup_cosine", "warmup_ratio": "0.03", "min_lr_ratio": "0.1",
        "grad_clip_norm": "1.0", "weight_decay_exclude": "norms_biases_embeddings"}),
]
chain = [(i, i + 1) for i in range(1, loss_id + 1)]
links = [{"id": i, "from_node": a, "from_pin": 0, "from_pin_index": 0, "link_type": 0,
          "to_node": b, "to_pin": 0, "to_pin_index": 0} for i, (a, b) in enumerate(chain, 1)]
# The loader's targets (output 1) into the loss's target input (input 1).
links.append({"id": len(links) + 1, "from_node": 4, "from_pin": 0, "from_pin_index": 1, "link_type": 0,
              "to_node": loss_id, "to_pin": 0, "to_pin_index": 1})

graph = {
    "version": "2.1", "framework": 0, "execution_mode": 0,
    "workflow_description": (
        f"Character-level enwik8 with {args.blocks} ordinary Transformer Decoder blocks (the baseline)"
        if args.layout == "plain" else
        "Character-level enwik8 with the Cyx Transformer Decoder (one block looped, one set of weights)"),
    "data_boundary_version": 2, "classical_tree_table_contract_version": 2,
    "data_validator_contract_version": 2, "evaluation_table_contract_version": 2,
    "groups": [], "annotations": [],
    # Three rows: data (Data Input .. Data Loader), model (Embedding .. Final
    # norm), head (logits .. optimizer).
    "nodes": [{"id": i, "type": t, "category": c, "name": n, "description": "", "parameters": p,
               "pos_x": -600.0 + 260.0 * ((i - 1) if i <= 4 else (i - 5) if i <= first_head else (i - first_head - 1)),
               "pos_y": -200.0 if i <= 4 else 0.0 if i <= first_head else 200.0}
              for i, t, c, n, p in nodes],
    "links": links,
}
args.out.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
print(f"wrote {args.out} ({len(nodes)} nodes, feed-forward {ffn}, data {corpus_path})")
