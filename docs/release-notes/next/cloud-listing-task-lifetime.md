kind: fixed
area: data

Deleting a cloud dataset refreshes the listing on the existing worker, avoiding a worker joining itself. Data Input keeps listing task state alive until its mutex has been unlocked. In-flight listings retain their cloud client when the Cloud Browser closes.
