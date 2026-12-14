kind: fixed
area: engine

Background work that survives a timed-out task-manager shutdown can no longer
deliver late explicit UI callbacks into a restarted manager. The generation
check also covers nested synchronous tasks and callbacks already waiting in
the UI's delivery batch when a restart occurs.

Normal callbacks in the new generation and existing owner-lifetime checks
continue to work. This change does not propagate task context into separately
created threads.
