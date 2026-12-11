kind: fixed
area: training
page: main-window/properties.md

Properties and the Feature Importance panel read a label's classes the way training does. A Data Input's **Dataset classes** counts the label's different values (labels 1 to 3 are 3 classes, -1 / +1 are 2; it counted the largest number plus 1, and called -1 / +1 no classes), and an Output with more classes than the label is no longer marked **Conflicting** (it trains; only fewer is refused). The count is read once per loaded table instead of every second. Feature importance scores a text target in the trained order (1, 2, 10; it used 1, 10, 2) and, for the trained run's label, through that run's own numbering, so a renumbered target (1 to 3 trained as 0 to 2) is scored against the right outputs. A row whose target is empty, or a class the trained run does not know, is left out of the analysis instead of being scored as some class.
