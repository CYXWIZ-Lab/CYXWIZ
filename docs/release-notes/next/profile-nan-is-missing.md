kind: fixed
area: data-studio
page: user-guide/data-studio/profile.md

**Data Studio profiles a column that holds `NaN`, and counts `NaN` as missing.** One `NaN` in a number column used to fail the whole profile ("STDDEV_SAMP is out of range!"), and with it Explore > Correlation and Distribution. `NaN` now counts as a missing value, as it already does in training, and stays out of the mean, the quartiles, the histogram, the outliers and the correlations.

- Profile, Explore > Missing, the Table Viewer's Stats and the dashboards count it. Profile and Missing also say how many of a column's missing values are `NaN`. A dashboard's KPIs and the target's figure in its summary leave `NaN` out, and a filter on missing values keeps the `NaN` rows.
- **Drop these rows in Prepare** drops the `NaN` rows too. A step you added earlier is not changed: remove it and add it again.
- A table profiled approximately no longer shows more distinct values than it has values. Its distinct counts are estimates, so they never make a column an ID by "unique per row"; the SQL Workbench's Column profile marks them "(about)".
