kind: fixed
area: engine
page: user-guide/data-studio/profile.md

Image channel measurement now honours cancellation during the final batch.
Batches with no unreadable images also avoid an extra host copy before the
ArrayFire upload.
