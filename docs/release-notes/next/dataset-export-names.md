kind: fixed
area: remote
page: distributed-training/data-shipping.md

Remote dataset exports now use a digest of each original dataset name for
their cache filenames. Datasets whose names differ only in punctuation or
letter case no longer overwrite each other's exports, preserving their bytes
and checksums when transfers repeat or resume.
