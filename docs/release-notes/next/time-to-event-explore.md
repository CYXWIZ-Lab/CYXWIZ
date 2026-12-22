kind: added
area: data-studio
page: user-guide/data-studio/time-to-event.md

**Explore > Time to event.** Data Studio's new **Time to event** tab draws Kaplan-Meier curves of a time column and an event column, one per group of a chosen column (a number column with many values is cut into groups of about equal rows), with censored rows ticked and each group's share and number at risk on hover. It gives the log-rank chi-square and p-value between the groups, the number at risk at each axis time, and each group's rows, events, censored rows, median time to event and share without the event at chosen times. The figures match lifelines. **Preferences > Studio > Explore time to event** sets the number of groups and the censor ticks.
