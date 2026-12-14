kind: fixed
area: engine

Prepared training-data caches preserve signed filesystem timestamp ticks and
their precision instead of truncating them to whole seconds. Equal-size source
edits with different timestamps now invalidate the prepared result, including
negative file-clock timestamps on platforms that support them. Cache schema 6
rebuilds older entries automatically. Replacements preserving the exact size and
timestamp remain equivalent; clear Prepared datasets after those replacements.
