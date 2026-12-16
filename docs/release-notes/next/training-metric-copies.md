kind: changed
area: training
page: user-guide/evaluation/test-a-trained-model.md

Regression training and evaluation now use the existing target scales directly when uploading them for each batch. RL training also avoids copying each report a second time when sending it to the dashboard. The trained policy retains its own history. Resuming a pass on a Float32-only device also preserves large host counts that would lose precision on upload.
