---
title: Sign in to a server node
description: The server node GUI's sign-in card, its messages, changing the CyxWiz server, and what happens after you sign in.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-11-25
related:
  - run-a-server-node.md
  - settings.md
  - ../server-address.md
redirect_from:
  - cyxwiz-server-node/docs/usage/sign-in.md
---

On a machine without a desktop, sign in with
[`cyxwiz-node sign-in`](commands.md): it asks for the same email and password
and answers with the messages below.

The server node GUI opens on a sign-in card. Signing in links the machine to
your CyxWiz account so it can be lent to the network; working offline keeps
it local.

## The card

- **Signing in to `host:port` · Change**: the CyxWiz service this node signs
  in with. It comes from the node config: `network.cyxwiz_server` (the
  [server address](../server-address.md)) when set, else
  `network.auth_api_url` (default `http://127.0.0.1:3002/api`). **Change**
  opens the **CyxWiz server** dialog (below).
- **Email** and **Password**. The email is remembered between runs; the
  password never is, and it is wiped from memory as soon as the request is
  sent. Enter submits from either field; the eye button shows the password.
- **Sign in** stays off until both fields have text. While the request runs
  the fields lock and the button reads "Signing in…".
- **Create an account** opens the registration page of the current service's
  website.
- **Work offline** asks you to confirm what it means: local training only,
  nothing is lent, no one can reserve the machine, and it does not appear in
  the node list. Sign in later from **Account** to go online.
- The line under the card names the daemon version and whether the daemon is
  connected.

The cursor starts in the empty field: email on a first run, password when
the email was remembered.

## Messages

One message shows at a time, above the fields. It clears when you edit a
field or press Esc. The service's raw reply never shows; the node's log has
it.

| Message | What happened | What to do |
| --- | --- | --- |
| Can't reach the CyxWiz service at `host:port` | No connection, or a timeout | Try again, or **Change** the server |
| That password doesn't match this email | The service refused the password | Try again, or reset it on the website; a "Caps Lock is on" hint shows when it is |
| No account with that email | The service knows no such user | Check the spelling, or create an account (link in the message) |
| Your sign-in expired | The saved session was no longer accepted, at start or while running | Sign in again; running jobs are not affected |
| The CyxWiz service had a problem | The service failed (HTTP 5xx) | Try again in a moment |
| This account is suspended / Too many sign-in attempts | The service said so | Contact support, or wait a minute |

## Change the CyxWiz server

One address decides where the node signs in and which central server it
reports to. The **CyxWiz server** dialog shows the address, four examples you
can click (**This PC** `http://localhost:8000`, **Another PC**, **No front
door**, **CyxWiz**), what kind of address it is, and a row each for central
and sign-in saying whether it answers (asked about half a second after you
stop typing). An address that cannot be used is refused with the reason.

**Use this server** saves it as `network.cyxwiz_server` in the config file
the node loaded, so the daemon reports to, and renews the sign-in at, the
same server after it restarts. **Settings > Network** edits the same address.

## After you sign in

A card shows the steps: **Signed in** (your email; the session is renewed in
the background), **Registering this machine** (listing its devices with your
account), **Choose what to lend**. Once the machine is registered the card
closes after a few seconds and, when the registration happened in this
session, the **Allocation** page opens so you can pick devices, memory and
cores and press **Apply** to go live.

If registering fails, the card says why ("The CyxWiz service didn't accept
it: …" or "couldn't be reached") with **Try again** and **Continue to the
dashboard**. You stay signed in; the node tries again every minute while it
runs.

## How long a sign-in lasts

The GUI hands your sign-in to the daemon each time you sign in, and again
when you press **Apply**. The daemon keeps its own copy, also over a restart.
Sign-ins last 24 hours. The daemon renews its copy at the sign-in service
when half of that has passed, so a node can run for months, and a machine
that is off for less than 12 hours still finds a sign-in that counts.

If renewal fails after the sign-in has expired, the node is offline: its log
says so once, and the GUI asks you to sign in. Sign in again and the node is
back online at once. You do not need to restart it or press **Apply** again.
A machine that was off until its sign-in ran out behaves the same: it says
"Signed out" after the start, and goes online when you sign in.

A node that works for one account stays with it when somebody else signs in
to the GUI. A node that waits for a sign-in, or that the central server
refused, leaves its old account when another one signs in, and is not lent
until that person presses **Apply**. The central server keeps the machine with
the account that registered it first: **Apply** under another account ends with
"This node is registered to another account". Sign in with the first account
and press **Apply** to bring the node back.

## Sign out

**Account > Sign Out** signs out both the GUI and the node: the node leaves the
network, and forgets the sign-in. What you chose to lend stays chosen, and
counts again when you sign in and press **Apply**. Sign out while the node
runs: a node that is stopped keeps its sign-in, and goes online with it at the
next start.

A job that trains on the machine goes on when you sign out, but the node can
no longer tell the central server how it ended. Let it finish first, if you
can.

## Where it is kept

- The session (sign-in, node registration, remembered email):
  `%APPDATA%\CyxWiz\server-node\auth.json` on Windows.
- The node's own sign-in: `node.json` in the same folder. See
  [Where else the node keeps things](settings.md#where-else-the-node-keeps-things).
- The sign-in service address: `network.cyxwiz_server`, else
  `network.auth_api_url`, in the node config. See
  [Server node settings](settings.md).
