---
title: Interactive tutorials
description: The guided tours in the Help menu, the Interactive Tutorials window and the step card that walks you through the Engine.
type: reference
area: general
audience: user
status: stable
since: 1.0.7
owner: main-window
last_reviewed: 2026-12-03
related:
  - menus.md
  - index.md
  - ../tutorials/index.md
redirect_from:
  - ../usage/tutorials.md
---

The interactive tutorials are short guided tours inside the Engine. Each one
shows a card with one step at a time, beside the window that step is about.
They point you around the main window; for full lessons built on example
projects, see the [tutorials](../tutorials/index.md).

## The tutorials

| Tutorial | Category | Steps | What it covers |
| --- | --- | --- | --- |
| **Getting Started** | Getting Started | 10 | The menu bar, the Asset Browser, CyxWiz Studio, Properties, the Console, the Script Editor, the Viewport and the Training Dashboard |
| **Your First Model** | Getting Started | 6 | A Data Input, two Dense layers and an Output node, connected |
| **Training Basics** | Training | 6 | Loading a dataset, an optimizer, a loss, and starting training |

## Start a tutorial

1. Open **Help > Interactive Tutorials**.
2. Pick **Getting Started**, **Your First Model** or **Training Basics**. A
   tick beside a name means you have done it.

The step card appears. To pick from a list instead, choose
**Help > Interactive Tutorials > Browse All Tutorials...**.

## The Interactive Tutorials window

**Browse All Tutorials...** opens the **Interactive Tutorials** window. The
tutorials are listed under their category. Each row shows:

- a tick for a tutorial you have done, or an empty dot;
- its name and its status: *6 steps*, *In progress, step 3 of 6*, or
  *Done*;
- a button: **Start**, **Resume** (a tutorial closed before its end, from
  the step it was closed on, in this session) or **Start again**;
- its description.

**Reset progress...** asks first, then marks every tutorial as not done and
not started. The Engine and your projects are not changed. It is off, with
the reason on hover, while no tutorial is done or started.

## The step card

While a tutorial runs, a card shows:

| Part | What it shows |
| --- | --- |
| **Step n of m** | Where you are, and the tutorial's name |
| Title and text | What this step is about |
| Hint | A line with an info icon: what to do now |
| **Previous** (or the left arrow) | Goes back one step. Off on the first step. |
| **Next** (or the right arrow) | Goes to the next step |
| **Complete** | Replaces **Next** on the last step. Ends the tutorial and marks it done. |
| Close (**x**, or Esc) | Stops the tutorial. **Resume** in the list goes back to that step. |

The arrows and Esc work while the card has the focus. It takes the focus at
each step; click it again after working in another window.

When a step is about a window, that window is outlined in the theme's
accent colour and the card sits beside it. When that window is closed, the
card says so: open it from **View > Panels** to see it outlined. Dots at
the bottom of the screen show the steps done, the one you are on and the
rest.

The steps do not watch what you do: you move on by pressing **Next**.

## Progress

The tutorials you have done are kept in `tutorial_progress.json` in your
settings folder (`%APPDATA%\CyxWiz` on Windows, `~/.cyxwiz/` elsewhere; a
development build keeps it in its build folder; see
[Where the Engine keeps your files](../reference/user-files.md)), and read
at the next start. You can run a done tutorial again at any time.
