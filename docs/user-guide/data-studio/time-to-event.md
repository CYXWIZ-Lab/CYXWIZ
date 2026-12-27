---
title: Compare time to event in Explore
description: Draw Kaplan-Meier curves by group, read the median time to event and the number at risk, and test the groups with the log-rank test in Explore > Time to event.
type: how-to
area: data-studio
audience: user
status: experimental
since: 1.0.8
owner: data-studio
last_reviewed: 2026-12-19
related:
  - explore.md
  - statistics.md
  - ../training/time-to-event.md
  - ../training/classic-cox-model.md
---

Use this before you build a model on a table with a time column and an event
column (1 = the event happened, 0 = censored): how long rows go until the
event, whether groups differ, and how many rows are still followed at each
time. This is time to event, also called survival analysis. The view is
Data Studio's **Explore > Time to event** tab.

## Before you start

- A loaded table with a **time** column (a number above 0) and an **event**
  column holding only 0 and 1. Map other codes to 0 and 1 first with a
  **Map Values** or **SQL** step.
- To follow along, load `examples/cyxgraph/time_to_event/time_to_event.csv`
  (1,500 made-up rows; run `make_data.py` there first).

## Steps

1. In **Data Studio**, pick the table in the list and open **Explore > Time
   to event**.
2. Check **Time column** and **Event column**. When the table comes from a
   Data Input with a time-to-event target, they start on its **Label column**
   and **Event column**; otherwise on the first number column and the first
   column of 0 and 1.
3. Optional: set **Compare groups by** to a column (`group`). A column with up
   to 12 values gives one curve per value. A number column with more values is
   cut into groups of about equal rows; **Number groups** sets how many (2 to
   10). **(none)** draws one curve of every row.
4. Optional: type up to three times in **S(t) at**. The group table gives each
   group's share without the event at those times. Left at 0, they are a
   quarter, a half and three quarters of the longest time, rounded.
5. Read the results:
   - **LOG-RANK TEST**: the chi-square on groups - 1 degrees of freedom, its
     p-value and one sentence: *The groups differ (p < 0.05).* or *No clear
     difference between the groups (p >= 0.05).*
   - The line under it: rows used, events, and rows left out because the time,
     the event or the group is missing.
   - **Kaplan-Meier: share of rows without the event yet**: one step line per
     group. A short upright tick marks a time with censored rows (turn them off
     with **Tick censored rows**). Hover over the plot for each group's share
     and number at risk at that time.
   - **Number at risk**: rows still followed at each axis time, per group.
   - The group table: **Rows**, **Events**, **Censored**, **Median time to
     event** and **S(t)** at the chosen times.

## What the figures mean

**Kaplan-Meier curve**: at each time with an event, the share still without
the event is multiplied by (1 - events / rows at risk). Censored rows leave the
rows at risk without lowering the curve.

**Median time to event**: the first time at which the curve is at 0.5 or
below. *not reached* means more than half the group never had the event while
followed.

**Log-rank test**: compares each group's events with the events expected if
all groups shared one curve, at every event time. A small p-value says the
curves differ; it does not say by how much. The figures match lifelines'
`KaplanMeierFitter` and `multivariate_logrank_test`.

## Preferences

**Preferences > Studio > Explore time to event** sets the defaults:
**Number groups** for a number column cut into groups (4), and **Tick censored
rows** (on).

## If something goes wrong

**holds values other than 0 and 1**: the event column has other codes. Map
them to 0 and 1 first.

**not a number above 0**: some times are 0 or negative. Filter or fix those
rows first.

**compare by a column with at most 12 values**: the group column is text with
more than 12 values. Pick another column, or group it first with a step.

**No row had the event.** (instead of a test): every row is censored, so the
curves stay at 1 and there is nothing to compare.

## Related

- [Explore a dataset](explore.md)
- [Test hypotheses and fit regressions](statistics.md)
- [Train a time-to-event model](../training/time-to-event.md)
- [Fit a classic Cox model](../training/classic-cox-model.md)
- [Combine predictions](../training/combine-predictions.md)
