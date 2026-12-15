# Remote job updates on the main thread

JobManager now delivers P2P progress, completion, and error updates through the
Engine's main-thread callback queue. Stream workers copy their event payloads;
they no longer read or modify the live job list or call its progress panel.

Queued and late updates are discarded after cancellation, removal, disconnect,
manager destruction, or replacement of a stream attempt. Cancelling or deleting
a job also retires its local callbacks when the Central Server is unavailable;
the remote request still reports the existing connection failure.

This change preserves completion/error status semantics. The separate P2P panel
callback-registration ownership and stream-thread shutdown issues remain open;
this change does not make those paths safe or introduce progress coalescing.
