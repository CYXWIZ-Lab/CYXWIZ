---
name: lean-software-guardrails
description: Apply lean software engineering guardrails based on Niklaus Wirth's "A Plea for Lean Software." Use when planning, implementing, reviewing, refactoring, or debugging software where complexity, feature creep, bloated dependencies, weak decomposition, oversized files, module boundaries, extensibility, performance, maintainability, engineering discipline, or modern C++ design and safety practices matter.
---

# Lean Software Guardrails

## Core Stance

Keep software small, understandable, and extensible. Treat every feature,
dependency, abstraction, layer, background service, generated artifact, and
configuration knob as a cost until it proves essential.

Software growth often tracks available hardware rather than user value.
Counter that tendency with disciplined design, simple primitives, coherent
modules, strong interfaces, and iterative refinement.

Read [wirth-lean-software.md](references/wirth-lean-software.md) when work
involves architecture, code review, major refactoring, framework choice, or
adding functionality.

Read
[modularity-and-modern-cpp.md](references/modularity-and-modern-cpp.md) before
changing C++ code or deciding whether to extend, split, or refactor a large
file. Apply its structural gate before implementation, not only during review.

## Operating Workflow

1. Identify the essential user or system capability.
2. Inspect the affected structure, dependencies, ownership, and existing file
   responsibilities before choosing where code belongs.
3. Separate essentials from conveniences, compatibility burdens, visual
   embellishments, and nice-to-have features.
4. Prefer the smallest design that solves the essential capability clearly.
5. Keep extension points narrow and typed. Extend by composing modules, not by
   broadening the core.
6. Move optional behavior outside the core when it can be loaded, configured,
   or composed only when needed.
7. Challenge abstractions that cannot be explained through concrete data,
   operations, and module boundaries.
8. Refuse incidental growth in an already oversized or incohesive file. Add a
   cohesive module with a narrow interface, or first make the smallest safe
   extraction that creates the needed boundary.
9. Review for avoidable complexity before optimizing for speed, novelty, or
   completeness.
10. Validate with tests, examples, and readable code paths that prove the
   simpler design is sufficient.

## Structural Change Gate

Before adding a new responsibility to an existing file:

1. State the file's current responsibility in one sentence.
2. Decide whether the new behavior shares its invariant, lifecycle, and
   reasons to change.
3. Inspect size, dependency fan-in/fan-out, change frequency, and testability.
4. Choose one outcome: extend the cohesive file, extract a cohesive component,
   refactor a confused boundary first, or reject unnecessary behavior.

Treat file size as a warning signal, not a design goal. Do not split code into
arbitrary fragments merely to reduce line counts. Conversely, do not append
new behavior to a large file just because adding code there is convenient.

## Guardrail Checklist

Before making or approving a change, ask:

- Does this add functionality users need now, or serve only a possible future?
- Does this make the common path simpler or harder to understand?
- Can this behavior be a module, adapter, command, plugin, or optional
  integration instead of core logic?
- Can types, schemas, or tests enforce the boundary?
- Does a new abstraction remove real duplication or merely rename complexity?
- Does this add a second responsibility or another reason for the file to
  change?
- Can the changed behavior be tested through a narrow interface without
  constructing unrelated state?
- Is the implementation larger because it compensates for unclear design?
- Can one capable engineer understand the changed area without tribal
  knowledge?
- Did time pressure create an addition that should be a small redesign?

## Coding Guidance

Prefer:

- small modules with explicit imports, exports, ownership, and invariants;
- one clear responsibility and one primary reason to change per source unit;
- strong typing or clear runtime validation at module boundaries;
- RAII, explicit ownership, const-correctness, and value semantics in C++;
- self-contained headers and minimal public interfaces;
- straightforward data structures before framework-heavy machinery;
- iterative refinement: design, implement, inspect, simplify, then polish;
- tests that prove behavior without overconstraining implementation;
- publication-quality names, examples, and error paths.

Avoid:

- monoliths where every optional feature is permanently loaded;
- catch-all files, generic `utils` dumping grounds, and circular dependencies;
- raw owning pointers, manual resource cleanup, and hidden lifetime contracts;
- feature accumulation as a proxy for product quality;
- compatibility layers that preserve old concepts while duplicating them;
- broad hooks that expose internals or weaken invariants;
- dependencies that save a few lines but add a large conceptual surface;
- premature generality, hidden global state, and just-in-case configuration.

## Review Output

Lead with concrete risks:

- `Complexity`: unnecessary features, abstractions, dependencies, or states.
- `Core bloat`: logic that should be optional or modular.
- `Large-file growth`: a new responsibility added to an oversized or
  incohesive source unit.
- `C++ safety`: unclear ownership, lifetime, error, conversion, concurrency, or
  portability behavior.
- `Weak boundary`: unclear ownership, typing, validation, or API contracts.
- `Missed simplification`: a smaller design that preserves the goal.
- `Validation gap`: missing tests or examples for the intended behavior.

Then propose the smallest practical correction that preserves the user-visible
goal.
