---
title: "Decision 0007: Text is written by a runtime behind one interface"
description: Why the code that picks a language model's next token asks an interface for the scores, and how a built model is described as a plan of simple operations.
type: explanation
area: internals
audience: contributor
status: stable
since: 1.0.8
owner: internals
last_reviewed: 2026-12-30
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
   it holds the positions it has read, and can be cleared. The interface
   includes standard headers only. `core/language_model_generation` is its only
   caller, and every reply goes through it.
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
   model's scores. Today the only such code is the reference in the tests; text
   is written by the model's own layers.
4. **Never a guess.** A layer or a setting the plan cannot say gives no plan,
   with the layer's name and the reason. That includes a class made from a
   layer the plan knows: it can compute something else. `CheckTextPlan` checks
   everything the code that runs a plan relies on (value numbers, widths,
   weight names and shapes, attention numbers) before a plan is run.
5. **No model is named.** A difference between models is a setting of a layer
   and a number in the plan. No code asks which model or family it has.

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
- `scripts/checks/check_text_runtime_boundary.py` keeps the interface on
  standard headers, and keeps ggml and llama.cpp headers out of the Engine's
  and the backend's sources.
