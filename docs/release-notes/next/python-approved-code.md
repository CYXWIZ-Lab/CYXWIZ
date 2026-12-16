kind: fixed
area: engine

Only the Python code you approved runs. A bundle's `node.py` is checked against
the approved code at the moment it is loaded; before, a file changed in the
seconds before a run started could run without a new approval. Bundles in a
folder whose path has letters outside the PC's own code page load too.
