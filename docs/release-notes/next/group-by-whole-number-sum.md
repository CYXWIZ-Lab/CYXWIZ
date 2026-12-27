kind: fixed
area: data
page: reference/nodes/manipulation/groupby.md

**A Group By's SUM of whole numbers is a number.** The sum of a whole-number column came back as text, so a scaler or a model after the Group By refused it ("must be numeric"). It is a whole number now. A sum too large for a 64-bit whole number stops the run with an error; sum a decimal column instead.
