kind: changed
area: data-studio
page: user-guide/data-studio/clustering.md

Clustering nodes and the t-SNE and UMAP steps now read features in blocks. They reuse existing double values and limit the temporary memory used to convert other numeric columns. You can also cancel between blocks.
