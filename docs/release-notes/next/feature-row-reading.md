kind: changed
area: data-studio
page: user-guide/data-studio/clustering.md

Clustering nodes and the t-SNE and UMAP steps now read features in blocks. Each column advances independently so that small chunks avoid repeated conversions in other columns. You can cancel between blocks.
