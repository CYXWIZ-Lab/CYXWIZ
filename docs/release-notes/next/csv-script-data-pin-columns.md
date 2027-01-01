kind: fixed
area: graph-editor
page: concepts/model-formats.md

A Python script that reads a graph's CSV file itself now takes the columns that the Data pin of the Data Loader names. It took every column but the label: a graph whose Data pin names two of eight columns gave a script that trained on all eight.
