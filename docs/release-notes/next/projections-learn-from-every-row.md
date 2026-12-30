kind: fixed
area: data
page: concepts/steps-learn-from-train-rows.md

**Compile says that t-SNE and UMAP before a Data Split learn from every row.** Both place every row they are given, the Validation and Test rows too, so a model that reads their columns scores better than new data would. Compile warned about this for the clustering steps and the classic models (*CW-C-0206*) and said nothing for these two. The numbers do not change.
