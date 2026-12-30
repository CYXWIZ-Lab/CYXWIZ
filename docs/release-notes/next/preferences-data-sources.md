kind: added
area: main-window
page: main-window/preferences.md

**Preferences > Data sources keeps your own Kaggle and Hugging Face tokens.** Paste a token and select **Save**: Windows keeps it in Credential Manager, macOS in the Keychain, and on Linux the Engine keeps it for the session only. A token is never written to a project, a graph or a log file, and the page shows its last four characters only. **Test** asks the provider whether it accepts the saved token. **Ask before downloading more than** (2 GB by default) sets the size from which a dataset download asks first.
