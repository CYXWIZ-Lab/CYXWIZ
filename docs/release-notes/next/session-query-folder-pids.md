kind: fixed
area: engine

Invalid or out-of-range process-ID names in temporary query-session folders
no longer interrupt query-service startup. Cleanup validates the complete ID
against the platform's process-ID range and preserves files belonging to live
sessions.
