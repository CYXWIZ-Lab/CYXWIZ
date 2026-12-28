kind: fixed
area: training
page: user-guide/training/combine-predictions.md

**Combine Predictions gives equal rank sums the same value.** Different ranks can add up to the same blend (2 x 3 + 4 = 2 x 4 + 2), and the last bit of the sums then put one row before the other, so a C-index of the blend could change with the order of the columns (by about 0.0001 on 300 rows, and by up to 0.006 on a fold of 30). The rank average is now rounded to 12 decimals, so such rows are ties. The mean of the columns is not rounded.
