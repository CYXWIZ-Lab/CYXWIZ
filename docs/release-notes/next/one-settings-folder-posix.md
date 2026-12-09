kind: changed
area: general
page: reference/user-files.md

On macOS and Linux every setting now lives in `~/.cyxwiz`. The sign-in moves there from `~/.config/cyxwiz/engine` (Linux) or `~/Library/Application Support/CyxWiz/Engine` (macOS), and the recent projects list from `~/.config/cyxwiz`, once, at the first start of this version; the log says what moved. The sign-in is readable only by your user: its folder is `0700` and `session.json` `0600`, also each time it is saved. If both places hold a sign-in, the one in `~/.cyxwiz` is kept and the older copy is deleted; an older file that is a link is not followed and stays as it is. Nothing changes on Windows.
