kind: fixed
area: main-window
page: main-window/asset-browser.md

The Asset Browser now detects edits made just after a refresh and ignores results from older scans. It avoids repeated refreshes during project Python setup. Searching a large tree does less work each frame, and bulk selection skips files that the search hides.
