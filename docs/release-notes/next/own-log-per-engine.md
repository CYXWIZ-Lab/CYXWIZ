kind: fixed
area: general
page: reference/user-files.md

Two Engines running at the same time no longer share one log and one layout file. The first keeps `engine_log.txt` and saves the layout (`imgui.ini`); a second writes `engine_log-2.txt`, rotated the same way (`engine_log-2.1.txt` to `engine_log-2.4.txt`), opens with the saved layout and does not save its own over it. **Open log file** in the Console and **Help > Open Logs Folder** go to the Engine's own log. Before, the second Engine's start rotated the first one's log away while it was still writing, and whichever closed last overwrote the other's layout.
