---
title: Your account
description: Sign in to CyxWiz from the Engine, see your account settings, change the server and sign out.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-11-27
related:
  - menus.md
  - preferences.md
  - ../server-and-cloud/server-address.md
  - ../about/privacy.md
redirect_from: []
---

The account chip at the top-right corner of the menu bar signs you in to
the CyxWiz server side. You need to be signed in only for **Deploy >
Connect to Server...** and **Deploy > Deploy to Server Node...**; building
and training graphs on your computer works signed out.

The chip itself is described in [Menus](menus.md#the-right-end-of-the-menu-bar).

## Sign in

Open the sign-in dialog with the chip's **Sign in...**, or with **Login**
in the **Login Required** message a Deploy command shows when you are
signed out. The dialog has no title bar; it says **CyxWiz** and **Sign in
to your account**.

| Control | What it does |
| --- | --- |
| **Email or Phone** | Your account's email address. A value without `@` is refused with "Please enter a valid email address": phone numbers are not accepted in this version. The paste button beside it pastes from the clipboard |
| **Password** | Your password, hidden. The eye button shows or hides it; the paste button pastes from the clipboard. **Enter** signs in |
| **Sign In** | Signs in. It reads **Signing in...** while the Engine waits for the server, and does nothing while a field is empty |
| **Create account** | Opens the CyxWiz registration page in your browser |
| **Close** | Closes the dialog |

**Forgot password?** is shown but does nothing in this version.

On success the dialog closes and the chip shows your initials and name. On
failure the reason shows in red under the password, for example "Network
error: Could not connect to server" or the server's own message.

The Engine sends your email and password once to the sign-in address of
the server set in **Preferences > Servers** (`/auth/login`). The password
is not saved. With an address that starts with `http://` they cross the
network unencrypted; use an `https://` address for any server that is not
on your own computer. See [The server address](../server-and-cloud/server-address.md).

## Staying signed in

The server answers with a sign-in token. The Engine keeps it, with your id,
email, user name, name and role, in `session.json` in its settings folder
(`%APPDATA%\CyxWiz\Engine` on Windows, `~/.cyxwiz/Engine` on Linux and
macOS, readable only by your user there), so the next start signs you in
again. An Engine that finds the file where an older Engine kept it
(`~/.config/cyxwiz/engine` on Linux, `~/Library/Application Support/CyxWiz/Engine`
on macOS) moves it once at start.

- Every 5 minutes the Engine checks the token's expiry on your computer and
  asks the server for a new one when less than 2 hours remain.
- A token that has run out signs you out, with "Sign-in expired; please
  sign in again" in the log.

What is sent, and when, is listed in
[What CyxWiz sends over the network](../about/privacy.md).

## Account settings

Signed in, **Account Settings...** in the chip's menu opens the same dialog
as **Account Settings**:

- a card with a circle holding your initials, your name (or user name),
  your email and your role (for example **User**);
- **SERVER**: **Signed in at** and the server address in use, with
  **Change in Preferences**, which closes the dialog and opens
  **Preferences > Servers**;
- **Sign Out**: signs you out at once, deletes `session.json` and turns
  the dialog back into the sign-in view;
- **Close**.

## Sign out

**Sign out** in the chip's menu, or **Sign Out** in **Account Settings**,
signs you out without asking. The token and `session.json` are deleted;
your projects are not touched.

## Related

- [Menus](menus.md)
- [Preferences](preferences.md)
- [The server address](../server-and-cloud/server-address.md)
- [What CyxWiz sends over the network](../about/privacy.md)
