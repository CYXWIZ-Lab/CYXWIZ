kind: fixed
area: install

The Windows installer now replaces its transaction receipt in one step after
the new record has been written and closed. If publication fails, the previous
receipt stays available for diagnostics and the installer reports a warning.
Runtime recovery continues to use the active runtime and product markers.
