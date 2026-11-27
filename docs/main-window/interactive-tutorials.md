---
title: Interactive tutorials
description: The guided tours in the Help menu, the Interactive Tutorials window and the step card that walks you through the Engine.
type: reference
area: general
audience: user
status: stable
since: 1.0.7
owner: main-window
last_reviewed: 2026-11-27
related:
  - menus.md
  - index.md
  - ../tutorials/index.md
redirect_from: []
---

The interactive tutorials are short guided tours inside the Engine. Each one
shows a card with one step at a time and highlights the window that step is
about. They point you around the main window; for full lessons built on
example projects, see the [tutorials](../tutorials/index.md).

## The tutorials

| Tutorial | Category | Steps | What it covers |
| --- | --- | --- | --- |
| **Getting Started** | Getting Started | 10 | The menu bar, Asset Browser, CyxWiz Studio, Properties, Console, Script Editor, Viewport and Training Dashboard |
| **Your First Model** | Getting Started | 6 | Adding a Data Input and two Dense layers and connecting them |
| **Training Basics** | Training | 6 | Data, an optimizer, a loss, and starting training (two of its steps name the wrong menu and key; see [Known issues](../known-issues.md#the-training-basics-tutorial-names-the-wrong-menu-and-key)) |

## Start a tutorial

1. Open **Help > Interactive Tutorials**.
2. Pick **Getting Started**, **Your First Model** or **Training Basics**.
   A tick beside a name means you have completed it.

The step card appears. To pick from a list instead, choose
**Help > Interactive Tutorials > Browse All Tutorials...**.

## Interactive Tutorials window

**Browse All Tutorials...** opens the **Interactive Tutorials** window,
headed *Available Tutorials*. The tutorials are grouped under their category,
in sections you can fold. Each row shows:

- a tick for a completed tutorial, or an empty dot;
- the tutorial's name and its number of steps, for example *(10 steps)*;
- **Start**, which closes the window and starts the tutorial. Hover
  **Start** for the tutorial's description.

## The step card

While a tutorial runs, a card floats over the main window:

| Part | What it shows |
| --- | --- |
| **Step n of m** | Where you are in the tutorial |
| Title and text | What this step is about |
| Hint | A line with an info icon: what to try at this step |
| **Previous** | Goes back one step. Not on the first step. |
| **Next** | Goes to the next step |
| **Complete** | Replaces **Next** on the last step. Ends the tutorial and marks it completed. |
| **Skip** | Ends the tutorial without marking it completed |

When a step is about a window, that window gets a pulsing outline in the
theme's accent colour, and the card sits above or below it. The rest of the
Engine stays visible and usable. A step with no window, or whose window is
closed, shows the card in the middle of the screen with no outline; open the
window from **View > Panels** to see it outlined.

A progress bar at the bottom of the screen shows one dot per step: done
steps in the success colour, the current one in the accent colour, the rest
grey.

The steps do not watch what you do. Try the hint, then press **Next** when
you are ready.

## Progress

Completing a tutorial with **Complete** marks it completed, in the menu and
in the window. The Engine keeps the list in `tutorial_progress.json` in the
folder that holds the Engine program, and reads it at the next start. You can
run a completed tutorial again at any time.
