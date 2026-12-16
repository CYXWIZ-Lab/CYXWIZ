# Preserve saved weights when a download fails

The Engine now replaces a raw weights file only after receiving a complete
stream and successfully closing the new file. Missing or inconsistent chunks,
remote errors and local write failures leave the previous file in place.
Restart interrupted downloads from the beginning. The current node cannot
reliably resume a weight download at a nonzero byte offset.
