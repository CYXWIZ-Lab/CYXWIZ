kind: fixed
area: scripting
page: internals/build-from-source.md

On Linux, scripts and Python nodes can import compiled modules (`csv`, NumPy, `pycyxwiz`) in an Engine built from source with vcpkg's Python. Before, the import stopped with "undefined symbol". The released Linux packages were not affected.
