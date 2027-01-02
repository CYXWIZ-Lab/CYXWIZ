---
title: "Decision 0007: Text is written by a runtime behind one interface"
description: Why the code that picks a language model's next token asks an interface for the scores, and how a built model is described as a plan of simple operations.
type: explanation
area: internals
audience: contributor
status: stable
since: 1.0.8
owner: internals
last_reviewed: 2027-01-02
related:
  - README.md
  - ../code-layout.md
  - ../testing.md
---

**Status:** accepted (2026-12-30).

## Context

A language model's reply is written one token at a time. The chat, the local
inference server, the training preview and the import check each ran the
model's layers themselves to get the scores of the next token. Whatever
computes those scores was therefore known in four places, and a faster way to
compute them would have had to be built into each.

The layers are also built for training: they keep what a backward pass needs
and they run on the library the Engine trains with. Writing text needs none of
that, only the scores.

## Decision

1. **One interface.** `TextRuntime` (`core/text_runtime/text_runtime.h`):
   tokens go in at a position, the scores of the token that follows come out;
   it holds the text it has read, says which tokens that is, and can be
   cleared. The runtime's own record of that text is the only one: a caller
   asks it where to go on. The interface includes standard headers only.
   `core/language_model_generation` is the only code that reads a text with it,
   and every reply goes through it; `core/language_model_chat` asks a runtime
   whether it keeps the positions it has read, and nothing else.
2. **The model's own layers are one runtime.** `LayerRuntime` wraps a model's
   `Forward` and its layers' cache. Every model has it, so every model can
   write text.
3. **A model is described by a plan.** `MakeTextPlan`
   (`core/text_runtime/text_plan.h`) turns a built model into a short list of
   simple operations on numbered values: token table, position rows, sine
   positions, one fixed row, norm, linear map, activation, add, multiply,
   attention. The header says what each operation computes. The plan is made
   from the built layers and their settings as built, not from the graph a
   second time, so what the model computes is the only truth. It names weights
   by the model's parameter names and holds none. The plan and the weights are
   all that code which is not the model's own layers needs to compute the
   model's scores. Two things run a plan: the reference in the tests, and the
   text runtime module (item 6).
4. **Never a guess.** A layer or a setting the plan cannot say gives no plan,
   with the layer's name and the reason. That includes a class made from a
   layer the plan knows: it can compute something else. `CheckTextPlan` checks
   everything the code that runs a plan relies on (value numbers, widths,
   weight names and shapes, attention numbers) before a plan is run.
5. **No model is named.** A difference between models is a setting of a layer
   and a number in the plan. No code asks which model or family it has.
6. **A module of its own runs a plan.** `cyxwiz-text-runtime/` builds files
   that compute a plan's scores on the processor and keep the keys and values
   of the text they have read. They use ggml, pinned to one release, built
   inside each file and not exported; no other part of the project includes a
   ggml header. A file shows only a C interface
   (`cyxwiz-text-runtime/include/cyxwiz_text_runtime.h`) with an ABI number.
   The plan crosses that interface as its text (`TextPlan::Text()`), which
   holds every number in full, so no structure is shared between two
   compilers; the module checks the text again and does not trust its caller.
   A change of that text is a new plan version.
7. **One file for each processor level.** ggml holds one processor level in a
   static build, so there is a file for each (`x64`, `haswell`, `skylakex`).
   Each says whether this processor can run it, and its rank; the usable file
   of the highest rank is the one to take.
8. **Chosen once, when a model is opened.** `ChooseTextRuntime`
   (`core/text_runtime/text_runtime_choice.h`) gives a `ModuleRuntime`, or the
   reason in a user's words why the model's layers write its text: the model is
   on a graphics card, no file beside the program can be used, the model has no
   plan or knows fewer tokens than its tokenizer, its memory does not fit, a
   weight is refused. One line in the log says which it is and why. A file of
   another ABI number or plan version is never used. An error while text is written is the user's to see; the runtime is not
   changed in the middle of a reply.
9. **The runtime lives beside the model it was made from.** The chat's loaded
   model and the inference server's each hold one. It has its own copy of the
   weights, so on the processor a model is held twice. The copy comes from one
   of two sources (`text_weights.h`): the package file, each weight checked by
   its SHA-256, or the built model's parameters, one layer at a time. Nothing
   tells a runtime that the weights it copied have changed, so text is still
   written by the layers where they can: in the training preview, and in a chat
   with the session's own model. An import writes one token with the layers
   too: that check is of the weights they were given, and a second copy of them
   for one token would be waste.
10. **A file for graphics cards, built and tested by itself.**
   `cyxwiz-text-runtime-vulkan` computes the same plans through ggml's Vulkan
   part, on NVIDIA, Intel and AMD graphics. It is made from the same code as
   the processor files; the two kinds differ in one place
   (`cyxwiz-text-runtime/src/hardware.h`): where the numbers lie and what
   computes them. The graph of a plan is the same, with a few rules the card
   side asks of it. A model in 32-bit floats is computed in 32-bit floats on
   every card, so its scores are held to the same limit as on the processor.
   The file lists its cards with their hardware identity, so that a program
   can find the card it already uses. The Engine does not load this file:
   for a model on a graphics card `ChooseTextRuntime` gives the layers.

## Consequences

- A new block setting changes the plan's maker and its test, not the callers.
- A new layer that should write text needs a branch in the maker, or it is
  refused by name and the model keeps its own layers as its runtime.
- The layers got plain `const` getters for the settings they were built with.
  They add no virtual function and no member, so the layout the plugin SDK
  shares is unchanged.
- The plan's meaning is written in the header and, as plain loops in double
  precision, in `cyxwiz-engine/tests/text_plan_reference.h`.
  `test_language_model_generation` runs the loops against the layers for every
  block setting and activation, on texts of 1 to 64 tokens: the scores must
  agree within 1e-4. Longer texts are not compared: the layers work out
  position angles in single precision, which drifts from the loops as
  positions grow.
- The module is compared with the model in two places. Its own tests
  (`cyxwiz-text-runtime/tests/`, without the Engine, also under the address
  checker) read fixed cases that the Engine's tests write from the layers and
  the reference. `test_text_runtime_module` loads every module file and
  compares it with the layers for the same list of block settings and
  activations: scores within 1e-4, the same best token, the same text read
  whole, one token at a time and after an earlier position is given anew, and
  positions up to 2,047 against the reference.
- `test_module_runtime` holds the Engine's replies with the module against the
  layers' for every generation setting, the same list of block settings and an
  example graph, and tries each reason the module is not used.
- `scripts/checks/check_text_runtime_boundary.py` keeps the interface on
  standard headers, keeps ggml and llama.cpp headers out of the Engine's
  and the backend's sources, and keeps the Engine's, the backend's and
  ArrayFire's headers out of the module.
